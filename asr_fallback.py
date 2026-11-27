"""Local whole-recording recognition using an installed faster-whisper runtime.

FallbackEngine can be imported by a standard-library-only Python application.
It reuses a private worker process and local CT2 model between recordings. Set
VOICE_INBOX_WHISPER_PYTHON / VOICE_INBOX_WHISPER_MODEL for another installation.
"""

import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import wave


def _has_weights(path):
    return all((path / name).is_file() for name in ("config.json", "model.bin", "tokenizer.json"))


def _local_model(size):
    name = "faster-whisper-" + size
    for parent in Path(__file__).resolve().parents[:3]:
        model = parent / ".voice-asr-runtime" / "models" / name
        if _has_weights(model):
            return model
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", cache / "hub"))
    snapshots = hub / ("models--Systran--" + name) / "snapshots"
    if snapshots.is_dir():
        return next((p for p in sorted(snapshots.iterdir()) if _has_weights(p)), None)
    return None


def _small_model():
    return _local_model("small")


def _find_model(configured):
    configured = configured or os.environ.get("VOICE_INBOX_WHISPER_MODEL")
    if configured:
        path = Path(configured).expanduser().resolve()
        return path if _has_weights(path) else None
    for size in ("large-v3", "large-v2", "small"):
        model = _local_model(size)
        if model:
            return model
    return None


def _runtime():
    override = os.environ.get("VOICE_INBOX_WHISPER_PYTHON")
    if override:
        path = Path(override).expanduser().resolve()
        return path if path.is_file() else None
    if importlib.util.find_spec("faster_whisper") is not None:
        return Path(sys.executable)
    return None


def _model_name(path):
    if path.parent.name == "snapshots":
        return path.parent.parent.name.split("--")[-1]
    return path.name


def fallback_status(model_dir=None):
    """File-presence probe only, without allocating GPU memory or starting a worker."""
    model, runtime = _find_model(model_dir), _runtime()
    error = ""
    if not runtime:
        error = "未找到已安装 faster-whisper 的 Python 环境"
    elif not model:
        error = "未找到本地 Whisper 权重与分词器"
    return {"available": not error, "model_dir": str(model) if model else "",
            "runtime": str(runtime) if runtime else "", "name": _model_name(model) if model else "",
            "error": error}


def _hotword_text(words):
    if not words:
        return ""
    if isinstance(words, str):
        return words.strip()[:512]
    if not isinstance(words, (list, tuple)):
        raise ValueError("热词须为文本或词语列表")
    return "、".join(dict.fromkeys(w.strip() for w in words if isinstance(w, str) and w.strip()))[:512]


def _extract_replies(stream, replies):
    try:
        for line in stream:
            replies.put(line)
    finally:
        replies.put(None)


class FallbackEngine:
    """Lazy persistent worker; transcribe calls on one instance are serialized."""

    def __init__(self, model_dir=None, hotwords=()):
        self.model_dir = model_dir
        self.hotwords = _hotword_text(hotwords)
        self.runtime_info = {}
        self._job = threading.Lock()
        self._state = threading.Lock()
        self._process = None
        self._replies = None
        self._closed = False

    def _worker(self):
        with self._state:
            if self._closed:
                raise RuntimeError("Whisper 引擎已关闭")
            if self._process and self._process.poll() is None:
                return self._process, self._replies
            config = fallback_status(self.model_dir)
            if not config["available"]:
                raise RuntimeError(config["error"])
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                       PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
            model = config["model_dir"]
            cpu_model = model if self.model_dir or os.environ.get("VOICE_INBOX_WHISPER_MODEL") else str(_small_model() or model)
            command = [config["runtime"], "-B", "-u", str(Path(__file__).resolve()),
                       "--worker", model, cpu_model]
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                encoding="utf-8", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._replies = queue.Queue()
            threading.Thread(target=_extract_replies, args=(self._process.stdout, self._replies),
                             name="whisper-replies", daemon=True).start()
            return self._process, self._replies

    def transcribe(self, wav_path, hotwords=None):
        """Return recognized text. A silent recording yields an empty string."""
        path = Path(wav_path).expanduser().resolve(strict=True)
        with wave.open(str(path), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        if duration == 0:
            return ""
        terms = self.hotwords if hotwords is None else _hotword_text(hotwords)
        with self._job:
            process, replies = self._worker()
            request = json.dumps({"wav_path": str(path), "hotwords": terms}, ensure_ascii=True)
            try:
                process.stdin.write(request + "\n")
                process.stdin.flush()
                line = replies.get(timeout=max(180.0, duration * 5 + 90))
                if line is None:
                    raise RuntimeError("本地 Whisper 进程已退出")
                answer = json.loads(line)
            except (BrokenPipeError, OSError, ValueError, queue.Empty) as exc:
                self._release(process)
                raise RuntimeError("与本地 Whisper 进程通信失败或识别超时") from exc
            if "error" in answer:
                raise RuntimeError(answer["error"])
            self.runtime_info = answer["info"]
            return answer["text"]

    def _release(self, process):
        with self._state:
            if process is self._process:
                self._process = None
            if process.poll() is None:
                process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()

    def close(self):
        with self._state:
            self._closed = True
            process = self._process
        if process is not None:
            self._release(process)


def _worker_main(model_dir, cpu_dir):
    model = None
    selection = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            from faster_whisper import WhisperModel
            import ctranslate2

            if selection is None:
                try:
                    gpu = ctranslate2.get_cuda_device_count() > 0
                except RuntimeError:
                    gpu = False
                selection = (model_dir, "cuda", "float16") if gpu else (cpu_dir, "cpu", "int8")
            while True:
                directory, device, precision = selection
                try:
                    if model is None:
                        model = WhisperModel(directory, device=device, compute_type=precision,
                                             cpu_threads=4, local_files_only=True)
                    segments, _ = model.transcribe(
                        request["wav_path"], language="zh", beam_size=3, vad_filter=True,
                        hotwords=request.get("hotwords") or None, condition_on_previous_text=False)
                    text = "".join(segment.text for segment in segments).strip()
                    break
                except RuntimeError as exc:
                    reason = str(exc).lower()
                    if device != "cuda" or not any(word in reason for word in
                            ("cuda", "cudnn", "cublas", "driver", "gpu", "out of memory", "float16")):
                        raise
                    model = None
                    selection = (cpu_dir, "cpu", "int8")
            info = {"name": _model_name(Path(directory)), "model_dir": directory,
                    "device": device, "compute_type": precision}
            reply = {"text": text, "info": info}
        except Exception as exc:
            reply = {"error": f"本地 Whisper 识别失败：{exc}"}
        print(json.dumps(reply, ensure_ascii=True), flush=True)


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--worker":
    _worker_main(sys.argv[2], sys.argv[3])
