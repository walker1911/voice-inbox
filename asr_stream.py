"""Live local dictation. A persistent worker isolates native decoder dependencies."""

import base64
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import weakref


def _join(first, second):
    if first and second and first[-1].isascii() and first[-1].isalnum() and second[0].isascii() and second[0].isalnum():
        return first + " " + second
    return first + second


def _compact(text):
    return re.sub(r"(?<=[\u3400-\u9fff]) +| +(?=[\u3400-\u9fff])", "", text).strip()


class StreamEngine:
    def __init__(self, model_dir, hotwords=()):
        self.model_dir = Path(model_dir).resolve()
        manifest = self.model_dir / "engine.json"
        spec = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        self.backend = spec.get("backend", "zipformer")
        self.supports_hotwords = self.backend == "zipformer"
        self.hotwords = list(hotwords or [])
        self._lock = threading.Lock()
        py = os.environ.get("VOICE_INBOX_STREAM_PYTHON") or spec.get("python") or sys.executable
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        packages = self.model_dir.parent.parent / "python-packages"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(packages), env.get("PYTHONPATH"))))
        self._process = subprocess.Popen(
            [str(py), "-B", "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._cleanup = weakref.finalize(self, self._process.terminate)
        try:
            self._request("init", backend=self.backend, model=str(self.model_dir), hotwords=self.hotwords)
        except BaseException:
            self.close()
            raise

    def _request(self, action, **kwargs):
        with self._lock:
            proc = self._process
            if proc.poll() is not None:
                raise RuntimeError(f"ASR worker exited with code {proc.returncode}")
            proc.stdin.write(json.dumps({"action": action, **kwargs}, ensure_ascii=True) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("The local ASR worker closed its output")
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["value"]

    def open(self, sample_rate, channels):
        if sample_rate not in (16000, 44100, 48000) or channels not in (1, 2):
            raise ValueError("Expected mono/stereo PCM16 at 16000, 44100 or 48000 Hz")
        return _ClientStream(self, self._request("open", rate=sample_rate, channels=channels))

    def close(self):
        with self._lock:
            proc = self._process
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stdout:
                proc.stdout.close()
            self._cleanup.detach()


class _ClientStream:
    def __init__(self, engine, key):
        self._engine, self._key = engine, key
        self._done = False
        self._result = ""

    def accept(self, pcm16_bytes):
        if self._done:
            raise ValueError("Stream is closed")
        if pcm16_bytes:
            data = base64.b64encode(pcm16_bytes).decode("ascii")
            self._result = self._engine._request("feed", key=self._key, data=data)
        return self._result

    def finish(self):
        if not self._done:
            self._result = self._engine._request("finish", key=self._key)
            self._done = True
        return self._result


class _Zipformer:
    def __init__(self, folder, hotwords):
        import sherpa_onnx
        def model(stem):
            paths = sorted(folder.glob(stem + "*.onnx"))
            preferred = [p for p in paths if "int8" in p.name] or paths
            if len(preferred) != 1:
                raise ValueError(f"Expected one {stem} ONNX file in {folder}")
            return str(preferred[0])
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(folder / "tokens.txt"), encoder=model("encoder"),
            decoder=model("decoder"), joiner=model("joiner"), num_threads=3,
            sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search",
            modeling_unit="cjkchar+bpe", bpe_vocab=str(folder / "bpe.vocab"),
            enable_endpoint_detection=True, hotwords_score=1.5,
        )
        self.words = "/".join(w.strip().upper() for w in hotwords if w.strip() and "/" not in w)

    def open(self, rate, channels):
        return _ZipSession(self, rate, channels)


class _Pcm:
    def __init__(self, rate, channels):
        self.rate = rate
        self.channels = channels
        self.tail = b""

    def pcm(self, data):
        import numpy as np
        if self.tail:
            data = self.tail + data
        end = len(data) // (2 * self.channels) * (2 * self.channels)
        self.tail = data[end:]
        x = np.frombuffer(data, dtype="<i2", count=end // 2).astype(np.float32)
        if self.channels == 2:
            x = x.reshape(-1, 2).mean(axis=1)
        return x / 32768.0


class _ZipSession(_Pcm):
    def __init__(self, engine, rate, channels):
        super().__init__(rate, channels)
        self.rec = engine.rec
        self.stream = self.rec.create_stream(engine.words) if engine.words else self.rec.create_stream()
        self.locked = ""

    def _decode(self):
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
            if self.rec.is_endpoint(self.stream):
                self.locked = _join(self.locked, _compact(self.rec.get_result(self.stream)))
                self.rec.reset(self.stream)
        return _join(self.locked, _compact(self.rec.get_result(self.stream)))

    def feed(self, data):
        samples = self.pcm(data)
        if len(samples):
            self.stream.accept_waveform(self.rate, samples)
        return self._decode()

    def finish(self):
        import numpy as np
        self.stream.accept_waveform(self.rate, np.zeros(round(0.6 * self.rate), dtype=np.float32))
        self.stream.input_finished()
        return self._decode()


class _Windowed:
    """On machines with only an offline Paraformer checkpoint, revise bounded windows."""
    def __init__(self, folder):
        from funasr_onnx import Paraformer
        self.rec = Paraformer(str(folder), batch_size=1, quantize=True, intra_op_num_threads=3)

    def open(self, rate, channels):
        return _WindowSession(self.rec, rate, channels)


class _Paraformer:
    """Load only the inference components of FunASR 1.1.5 in this worker."""
    def __init__(self, folder):
        import importlib.util
        from types import ModuleType
        import torch
        import yaml

        # The distribution's top-level import eagerly imports all trainers and
        # download backends. The local checkpoint only needs these registries.
        spec = importlib.util.find_spec("funasr")
        if not spec or not spec.submodule_search_locations:
            raise ImportError("FunASR 1.1.5 is required for the streaming model")
        package = ModuleType("funasr")
        package.__path__ = list(spec.submodule_search_locations)
        package.__file__ = spec.origin
        package.__spec__ = spec
        sys.modules["funasr"] = package
        from funasr.models.scama.encoder import SANMEncoderChunkOpt
        from funasr.models.paraformer.decoder import ParaformerSANMDecoder
        from funasr.models.paraformer_streaming.model import ParaformerStreaming
        from funasr.frontends.wav_frontend import WavFrontendOnline

        torch.set_num_threads(3)
        cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        self.frontend = WavFrontendOnline(cmvn_file=str(folder / "am.mvn"), **cfg["frontend_conf"])
        self.tokens = cfg["token_list"]
        self.model = ParaformerStreaming(
            input_size=self.frontend.output_size(), vocab_size=len(self.tokens),
            encoder=SANMEncoderChunkOpt.__name__, encoder_conf=cfg["encoder_conf"],
            decoder=ParaformerSANMDecoder.__name__, decoder_conf=cfg["decoder_conf"],
            predictor="CifPredictorV2", predictor_conf=cfg["predictor_conf"], **cfg["model_conf"],
        )
        weights = torch.load(str(folder / "model.pb"), map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval()
        self.options = {k: cfg[k] for k in ("encoder_conf", "decoder_conf", "model_conf", "frontend_conf")}

    def open(self, rate, channels):
        return _ParaSession(self, rate, channels)


class _ParaSession(_Pcm):
    stride = 9600  # The checkpoint uses 600 ms blocks at 16 kHz.

    def __init__(self, engine, rate, channels):
        import numpy as np
        import soxr
        super().__init__(rate, channels)
        self.engine = engine
        self.cache = {}
        self.buffer = np.empty(0, dtype=np.float32)
        self.resampler = soxr.ResampleStream(rate, 16000, 1) if rate != 16000 else None
        self.quiet = 0
        self.pending_tokens = []
        self.text = ""

    def ids2tokens(self, ids):
        tokens = [self.engine.tokens[i] for i in ids]
        self.pending_tokens.extend(tokens)
        return tokens

    def _decode(self, samples, final):
        import numpy as np
        import torch
        from funasr.utils.postprocess_utils import sentence_postprocess

        voiced = bool(len(samples) and np.max(np.abs(samples)) > 0.002)
        if not self.cache and not voiced:
            return
        if not self.cache and len(samples) < 960:
            return
        self.quiet = 0 if voiced else self.quiet + len(samples)
        final = final or self.quiet >= 2 * self.stride
        with torch.inference_mode():
            self.engine.model.inference(
                [torch.from_numpy(samples)], key=["speech"], tokenizer=self,
                frontend=self.engine.frontend, cache=self.cache, is_final=final,
                device="cpu", chunk_size=[0, 10, 5], encoder_chunk_look_back=4,
                decoder_chunk_look_back=1, **self.engine.options,
            )
        # English subword pieces can span two updates. Commit only complete words.
        end = len(self.pending_tokens)
        if not final:
            while end and self.pending_tokens[end - 1].endswith("@@"):
                end -= 1
        elif end and self.pending_tokens[-1].endswith("@@"):
            self.pending_tokens[-1] = self.pending_tokens[-1][:-2]
        if end:
            rendered, _ = sentence_postprocess(self.pending_tokens[:end])
            self.text = _join(self.text, _compact(rendered))
            del self.pending_tokens[:end]
        if final:
            self.cache.clear()
            self.quiet = 0

    def _consume(self, samples, final=False):
        import numpy as np
        if self.resampler is not None:
            samples = self.resampler.resample_chunk(samples, last=final)
        if self.buffer.size:
            samples = np.concatenate((self.buffer, samples))
        stop = len(samples) // self.stride * self.stride
        for offset in range(0, stop, self.stride):
            self._decode(samples[offset:offset + self.stride], False)
        self.buffer = samples[stop:].copy()
        if final:
            self._decode(self.buffer, True)
        return self.text

    def feed(self, data):
        return self._consume(self.pcm(data))

    def finish(self):
        return self._consume(self.pcm(b""), True)


class _WindowSession(_Pcm):
    def __init__(self, rec, rate, channels):
        super().__init__(rate, channels)
        self.rec = rec
        self.buffer = bytearray()
        self.since_decode = 0
        self.locked = ""
        self.partial = ""

    def _decode(self, finalize=False):
        import numpy as np
        from scipy.signal import resample_poly
        x = np.frombuffer(self.buffer, dtype="<f4")
        if not len(x):
            return
        if self.rate != 16000:
            gcd = math.gcd(self.rate, 16000)
            x = resample_poly(x, 16000 // gcd, self.rate // gcd)
        self.since_decode = 0
        if len(x) < 1000:
            return
        frames = x[:len(x) // 320 * 320].reshape(-1, 320)
        if not np.any(np.mean(frames * frames, axis=1) > 0.004 ** 2):
            self.partial = ""
            if not finalize and len(self.buffer) > self.rate * 4:
                self.buffer = self.buffer[-self.rate:]
            return
        result = self.rec(x)
        pred = result[0].get("preds", "") if result else ""
        if isinstance(pred, (list, tuple)):
            pred = pred[0] if pred else ""
        self.partial = _compact(pred)
        if finalize:
            self.locked = _join(self.locked, self.partial)
            self.partial = ""
            self.buffer = bytearray()
            return
        # Commit after a pause. A long, continuous phrase gets a bounded
        # window by cutting at a completed token boundary in its stable prefix.
        if len(x) >= 16000 and float(np.max(np.abs(x[-10400:]))) < 0.013:
            self.locked = _join(self.locked, self.partial)
            self.partial = ""
            self.buffer = bytearray()
        elif len(x) >= 16 * 16000:
            stamps = result[0].get("timestamp", []) if result else []
            words = pred.split()
            count = sum(end < 12500 for _, end in stamps)
            if count and len(stamps) == len(words):
                self.locked = _join(self.locked, _compact(" ".join(words[:count])))
                self.partial = _compact(" ".join(words[count:]))
                offset = round(stamps[count - 1][1] * self.rate / 1000) * 4
                self.buffer = self.buffer[offset:]
            else:
                self.locked = _join(self.locked, self.partial)
                self.partial = ""
                self.buffer = bytearray()

    def feed(self, data):
        x = self.pcm(data)
        stride = max(self.rate // 2, 1)
        for offset in range(0, len(x), stride):
            block = x[offset:offset + stride]
            self.buffer.extend(block.astype("<f4", copy=False).tobytes())
            self.since_decode += len(block)
            if self.since_decode >= self.rate * 0.65:
                self._decode()
        return _join(self.locked, self.partial)

    def finish(self):
        self._decode(finalize=True)
        return _join(self.locked, self.partial)


def _worker():
    wire = sys.stdout
    sys.stdout = sys.stderr
    sessions = {}
    engine = None
    next_key = 0
    for line in sys.stdin:
        try:
            req = json.loads(line)
            action = req["action"]
            if action == "init":
                model = Path(req["model"])
                if req["backend"] == "zipformer":
                    engine = _Zipformer(model, req["hotwords"])
                elif req["backend"] == "paraformer-windowed":
                    engine = _Windowed(model)
                elif req["backend"] == "paraformer-streaming":
                    engine = _Paraformer(model / "native")
                else:
                    raise ValueError("Unsupported streaming backend")
                value = True
            elif action == "open":
                next_key += 1
                sessions[next_key] = engine.open(req["rate"], req["channels"])
                value = next_key
            elif action == "finish":
                value = sessions.pop(req["key"]).finish()
            elif action == "feed":
                value = sessions[req["key"]].feed(base64.b64decode(req["data"], validate=True))
            else:
                raise ValueError("Unknown worker action")
            reply = {"value": value}
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply, ensure_ascii=True), file=wire, flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
