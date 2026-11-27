"""Offline Qwen3-ASR transcription. Keep CUDA and third-party packages in one worker."""

import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import wave
from collections import deque


_MODEL = "Qwen3-ASR-1.7B"
_PREFIX = "VOICE_INBOX_QWEN "


def _runtime_dir():
    source = Path(__file__).resolve()
    choices = [parent / ".voice-asr-runtime" for parent in source.parents[:3]]
    return next((path for path in choices if path.is_dir()), choices[1])


def locate_model(model_dir=None):
    """Check the snapshot and its index without importing torch or reading model tensors."""
    override = os.environ.get("VOICE_INBOX_FINAL_MODEL")
    local = _runtime_dir() / "models"
    if override:
        choices = [Path(override).expanduser()]
    else:
        choices = [Path(model_dir).expanduser()] if model_dir else []
        choices.extend((local / "final", local / _MODEL))
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", cache / "hub"))
        snapshots = hub / ("models--Qwen--" + _MODEL) / "snapshots"
        if snapshots.is_dir():
            choices.extend(sorted(snapshots.iterdir()))
    for base in choices:
        for path in (base, base / _MODEL):
            if not all((path / name).is_file() for name in ("config.json", "preprocessor_config.json",
                                                           "tokenizer_config.json", "vocab.json", "merges.txt")):
                continue
            if (path / "model.safetensors").is_file():
                return path.resolve()
            index = path / "model.safetensors.index.json"
            if index.is_file():
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if shards and all((path / shard).is_file() for shard in shards):
                    return path.resolve()
    raise FileNotFoundError(f"未找到完整的本地 {_MODEL} 权重，可设置 VOICE_INBOX_FINAL_MODEL")


def _worker_runtime():
    runtime = _runtime_dir()
    override = os.environ.get("VOICE_INBOX_FINAL_PYTHON")
    if override:
        python = Path(override).expanduser()
        if not python.is_file():
            raise FileNotFoundError(f"终稿 Python 路径不存在：{python}")
        return str(python), False, None
    wsl_python = os.environ.get("VOICE_INBOX_QWEN_WSL_PYTHON")
    if wsl_python and os.name == "nt":
        return wsl_python, True, None
    marker = runtime / "final-python.txt"
    if marker.is_file():
        python = Path(marker.read_text(encoding="utf-8-sig").strip())
        if python.is_file():
            return str(python), False, runtime / "final-packages"
    if importlib.util.find_spec("qwen_asr") is not None:
        return sys.executable, False, None
    raise FileNotFoundError("未找到安装 qwen-asr 的 Python，可设置 VOICE_INBOX_FINAL_PYTHON")


def final_status(model_dir=None):
    """Report files and interpreter only. A successful transcription establishes readiness."""
    model = None
    try:
        model = locate_model(model_dir)
        python, _, _ = _worker_runtime()
        return {"available": True, "model_dir": str(model), "runtime": python, "name": model.name, "error": ""}
    except (OSError, ValueError, KeyError) as exc:
        return {"available": False, "model_dir": str(model or ""), "runtime": "", "name": "", "error": str(exc)}


def _worker_path(path, wsl):
    path = Path(path).resolve()
    if not wsl:
        return str(path)
    if len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError("WSL 识别需要 Windows 本地盘符路径")
    return f"/mnt/{path.drive[0].lower()}/" + "/".join(path.parts[1:])


def _read_replies(process, replies):
    last_lines = deque(maxlen=3)
    try:
        for line in process.stdout:
            line = line.strip().replace("\0", "")
            if line.startswith(_PREFIX):
                replies.put(json.loads(line[len(_PREFIX):]))
            elif line:
                last_lines.append(line[-400:])
    except (ValueError, OSError) as exc:
        last_lines.append(str(exc))
    finally:
        replies.put({"closed": " ".join(last_lines) or "未收到识别进程响应"})
        process.stdout.close()


class FinalEngine:
    def __init__(self, model_dir=None, hotwords=None):
        self.model_dir = locate_model(model_dir)
        self._python, self._wsl, self._packages = _worker_runtime()
        self._hotwords = hotwords or ()
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._closed = False
        self._process = None

    def _reply(self, timeout):
        try:
            reply = self._replies.get(timeout=timeout)
        except queue.Empty as exc:
            self._stop()
            raise TimeoutError("Qwen 本地识别进程超时") from exc
        if "closed" in reply or "error" in reply:
            if "closed" in reply:
                self._stop()
            raise RuntimeError(reply.get("closed") or reply["error"])
        return reply

    def _start(self):
        script = _worker_path(__file__, self._wsl)
        args = [self._python, "-X", "utf8", "-B", "-u", script, "--worker",
                _worker_path(self.model_dir, self._wsl)]
        if self._packages:
            args.append(str(self._packages))
        if self._wsl:
            args = ["wsl.exe", "--exec", *args]
        with self._state:
            if self._closed:
                raise RuntimeError("Qwen 终稿已关闭")
            process = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._process = process
            self._replies = queue.Queue()
        threading.Thread(target=_read_replies, args=(process, self._replies),
                         name="qwen-replies", daemon=True).start()
        try:
            self._reply(180)
        except Exception:
            self._stop()
            raise
        return process

    def _exchange(self, request, timeout):
        message = json.dumps(request, ensure_ascii=True)
        with self._lock:
            with self._state:
                if self._closed:
                    raise RuntimeError("Qwen 终稿已关闭")
                process = self._process
            if process is None or process.poll() is not None:
                self._stop()
                process = self._start()
            try:
                process.stdin.write(message + "\n")
                process.stdin.flush()
            except (OSError, ValueError):
                self._stop()
                raise
            return self._reply(timeout)

    def warmup(self):
        """Prime the audio frontend and GPU with an in-memory second of silence."""
        self._exchange({"warmup": True}, 120)

    def transcribe(self, wav_path, hotwords=None, context=""):
        path = Path(wav_path).resolve(strict=True)
        with wave.open(str(path), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            # Unsigned eight-bit PCM encodes silence at 128; wider WAV PCM is signed.
            zero = 128 if wav.getsampwidth() == 1 else 0
            if all(chunk.count(zero) == len(chunk) for chunk in iter(lambda: wav.readframes(8192), b"")):
                return ""
        words = self._hotwords if hotwords is None else hotwords
        if isinstance(words, str):
            words = words.splitlines()
        terms = "、".join(dict.fromkeys(word.strip() for word in words if word.strip()))
        prompt = "\n".join(s for s in ((context or "").strip(), f"可能出现的词语：{terms}" if terms else "") if s)
        request = {"path": _worker_path(path, self._wsl), "context": prompt}
        return self._exchange(request, max(120, duration * 4))["text"]

    def _stop(self):
        with self._state:
            process, self._process = self._process, None
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def close(self):
        with self._state:
            self._closed = True
        self._stop()


def _quiet_background(samples, rate, np):
    """Detect quiet, stationary broadband noise or low hum without an absolute speech cutoff."""
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    size = max(16, round(rate * 0.04))
    count = len(mono) // size
    if count < 4:
        return False
    frames = mono[:count * size].reshape(-1, size)
    powers = np.einsum("ij,ij->i", frames, frames) / size
    # If any frame has appreciable energy, let ASR decide. Even soft speech usually
    # varies in level across syllables; preserve those dynamics regardless of gain.
    if powers.max() > 1e-3:
        return False
    active = powers[powers > powers.max() * 0.01]
    if not len(active):
        return True
    low, high = np.percentile(active, [10, 90])
    if high > low * 2:
        return False
    usable = np.flatnonzero(powers >= low)
    selected = usable[np.linspace(0, len(usable) - 1, num=min(len(usable), 24), dtype=int)]
    spectrum = (abs(np.fft.rfft(frames[selected] * np.hanning(size))) ** 2).mean(axis=0)
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    if spectrum[frequencies < 100].sum() >= spectrum.sum() * 0.95:
        return True
    band = spectrum[(frequencies >= 100) & (frequencies <= 7000)] + 1e-20
    return len(band) > 0 and np.exp(np.log(band).mean()) / band.mean() > 0.6


def _run_worker(model_dir, packages=None):
    if packages:
        sys.path.insert(0, packages)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
    if packages:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(packages).parent / "numba-cache")
    from qwen_asr import Qwen3ASRModel
    import numpy as np
    import soundfile as sf
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen 终稿需要可用的本地 CUDA GPU")
    model = Qwen3ASRModel.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0",
                                          local_files_only=True, max_inference_batch_size=1,
                                          max_new_tokens=4096)
    print(_PREFIX + '{"ready":true}', flush=True)
    warmed = False
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get("warmup"):
                if not warmed:
                    limit = model.max_new_tokens
                    try:
                        model.max_new_tokens = 2
                        model.transcribe(audio=(np.zeros(48000, dtype=np.float32), 48000), language="Chinese")
                    finally:
                        model.max_new_tokens = limit
                    warmed = True
                reply = {"ready": True}
            else:
                path = Path(req["path"]).resolve(strict=True)
                samples, rate = sf.read(str(path), dtype="float32")
                if _quiet_background(samples, rate, np):
                    reply = {"text": ""}
                else:
                    result = model.transcribe(audio=(samples, rate), context=req["context"], language="Chinese",
                                              return_time_stamps=False)
                    warmed = True
                    reply = {"text": result[0].text.strip()}
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(_PREFIX + json.dumps(reply, ensure_ascii=True), flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    _run_worker(*sys.argv[2:])
