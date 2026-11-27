"""Non-blocking handoff from the WAV recorder to local speech recognizers."""

import inspect
import json
import logging
import os
import re
import threading
import time
import uuid
import wave
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


_LOG = logging.getLogger(__name__)
_MAX_JOBS = 32
_MAX_EVENTS = 128
_MAX_AUDIO_BYTES = 2 * 1024 * 1024
_ENGINE_NAMES = ("qwen", "whisper", "stream")
_MAX_RETRY_DELAY = 60


def _model_path(kind):
    override = os.environ.get("VOICE_INBOX_" + kind.upper() + "_MODEL")
    if override:
        return Path(override).expanduser()
    code = Path(__file__).resolve().parent
    bases = (code.parent / ".voice-asr-runtime", code / ".voice-asr-runtime",
             code.parent.parent / ".voice-asr-runtime", code, code.parent)
    choices = [base / "models" / kind for base in bases]
    default = next((path for path in choices[:3] if path.parent.parent.is_dir()), choices[0])
    return next((path for path in choices if path.is_dir()), default)


def _hotwords(value):
    if isinstance(value, str):
        value = re.split(r"[\n\r,，;；、]+", value)
    if not isinstance(value, (list, tuple)) or any(not isinstance(word, str) for word in value):
        raise ValueError("热词应为文字列表，可用换行分隔")
    words = list(dict.fromkeys(word.strip() for word in value if word.strip()))
    if len(words) > 256 or any(len(word) > 100 for word in words):
        raise ValueError("最多支持 256 个热词，每个热词最多 100 个字符")
    return tuple(words)


def _context(value):
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError("口述背景应为不超过 500 个字符的文字")
    return value.strip()


@dataclass(eq=False)
class _Job:
    clip_id: str
    hotwords: tuple
    engine: str
    context: str
    rate: int = 0
    channels: int = 0
    path: object = None
    force_probe: bool = False
    phase: str = "listening"
    draft: str = ""
    audio: deque = field(default_factory=deque)
    audio_bytes: int = 0
    deferred: bool = False


@dataclass
class _Model:
    key: tuple
    engine: object
    users: int = 0
    retired: bool = False


class AsrService:
    def __init__(self, on_transcript, data_dir):
        self._callback = on_transcript
        try:
            inspect.signature(on_transcript).bind("", "", "", False, "")
            self._report_engine = True
        except (TypeError, ValueError):
            self._report_engine = False
        self._cv = threading.Condition()
        self._config_lock = threading.Lock()
        self._config_path = Path(data_dir) / "asr-settings.json"
        self._paths = {"stream": _model_path("stream"), "qwen": _model_path("final"),
                       "whisper": os.environ.get("VOICE_INBOX_WHISPER_MODEL") or None}
        self._words = ()
        self._final_enabled = True
        self._choice = "auto"
        self._context = ""
        self._load_config()
        self._live = None
        self._current = {}
        self._jobs = OrderedDict()
        self._final_active = False
        self._events = OrderedDict()
        self._closed = False
        self._engines = {}
        self._instances = {}
        self._failures = {}
        self._engine_locks = {name: threading.Lock() for name in _ENGINE_NAMES}
        self._health = {name: {"state": "unknown", "detail": ""} for name in _ENGINE_NAMES}
        self._last_engine = ""
        self._workers = [threading.Thread(target=target, name="voice-asr-" + name, daemon=True)
                         for name, target in (("live", self._live_loop), ("final", self._final_loop),
                                              ("events", self._event_loop), ("models", self._probe_models))]
        for worker in self._workers:
            worker.start()

    def _load_config(self):
        try:
            config = json.loads(self._config_path.read_text(encoding="utf-8"))
            words = _hotwords(config.get("hotwords", []))
            choice = config.get("final_engine", "auto")
            enabled = config.get("final_enabled", True)
            context = _context(config.get("context", ""))
            if choice not in ("auto", *_ENGINE_NAMES) or not isinstance(enabled, bool):
                raise ValueError("无效识别设置")
            self._choice, self._final_enabled, self._words, self._context = choice, enabled, words, context
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError):
            _LOG.warning("无法读取语音识别设置，已使用默认设置")

    def _probe_models(self):
        # These probes inspect files only. Actual inference changes detected to ready.
        for name in _ENGINE_NAMES:
            path = self._paths[name]
            info = {}
            try:
                if name == "stream":
                    spec = path / "engine.json"
                    backend = json.loads(spec.read_text(encoding="utf-8")).get("backend", "zipformer") if spec.is_file() else "zipformer"
                    if backend == "paraformer-streaming":
                        found = all((path / "native" / item).is_file()
                                    for item in ("model.pb", "am.mvn", "config.yaml"))
                    elif backend == "paraformer-windowed":
                        found = (path / "model_quant.onnx").is_file()
                    else:
                        found = all(any(path.glob(stem + "*.onnx")) for stem in ("encoder", "decoder", "joiner"))
                    if not found:
                        raise FileNotFoundError("未找到实时模型权重")
                    info = {"backend": backend, "model_dir": str(path), "supports_hotwords": backend == "zipformer"}
                elif name == "qwen":
                    from asr_final import final_status
                    found = final_status(path)
                    if not found["available"]:
                        raise FileNotFoundError(found["error"])
                    info = {key: found[key] for key in ("name", "model_dir", "runtime")}
                else:
                    from asr_fallback import fallback_status
                    found = fallback_status(path)
                    if not found["available"]:
                        raise FileNotFoundError(found["error"])
                    info = {key: found[key] for key in ("name", "model_dir", "runtime")}
                state, detail = "detected", ""
            except Exception as exc:
                state, detail = "unavailable", str(exc)[:350]
            with self._cv:
                if self._closed:
                    return
                health = self._health[name]
                if health["state"] == "unknown":
                    health.update(state=state, detail=detail)
                for key, value in info.items():
                    health.setdefault(key, value)
        with self._cv:
            has_stream = self._health["stream"]["state"] != "unavailable"
            warmup = self._new_job("")
        if has_stream:
            try:
                with self._model("stream", warmup):
                    with self._cv:
                        self._health["stream"]["preloaded"] = True
            except Exception as exc:
                with self._engine_locks["stream"]:
                    self._failed("stream", exc)
        self._warm_final_when_idle()

    def _warm_final_when_idle(self):
        def idle():
            return (self._final_enabled and self._choice in ("auto", "qwen")
                    and not self._live and not self._jobs and not self._final_active)

        with self._cv:
            while not self._closed:
                state = self._health["qwen"]["state"]
                if state in ("unavailable", "ready"):
                    return
                self._cv.wait_for(lambda: self._closed or idle())
                if self._closed or self._health["qwen"]["state"] in ("unavailable", "ready"):
                    return
                if not self._cv.wait_for(lambda: self._closed or not idle(), timeout=1.5):
                    break
            if self._closed:
                return
            job = self._new_job("")
        try:
            with self._model("qwen", job) as engine:
                warmup = getattr(engine, "warmup", None)
                if warmup:
                    with self._engine_locks["qwen"]:
                        warmup()
                        self._ready("qwen", engine)
                        with self._cv:
                            self._health["qwen"]["preloaded"] = True
        except Exception as exc:
            with self._engine_locks["qwen"]:
                self._failed("qwen", exc)

    def configure(self, hotwords=None, final_enabled=None, final_engine=None, context=None):
        with self._config_lock:
            words = self._words if hotwords is None else _hotwords(hotwords)
            choice = self._choice if final_engine is None else final_engine
            enabled = self._final_enabled if final_enabled is None else final_enabled
            background = self._context if context is None else _context(context)
            if choice not in ("auto", *_ENGINE_NAMES):
                raise ValueError("整段识别引擎应为 auto、qwen、whisper 或 stream")
            if not isinstance(enabled, bool):
                raise ValueError("final_enabled 应为布尔值")
            config = {"hotwords": list(words), "final_enabled": enabled, "final_engine": choice,
                      "context": background}
            path = self._config_path
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
            try:
                with temp.open("w", encoding="utf-8") as handle:
                    json.dump(config, handle, ensure_ascii=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            with self._cv:
                self._words, self._choice, self._final_enabled, self._context = words, choice, enabled, background
                self._cv.notify_all()
        return self.settings()

    def settings(self):
        with self._cv:
            return {"hotwords": list(self._words), "final_enabled": self._final_enabled,
                    "final_engine": self._choice, "context": self._context, "last_final_engine": self._last_engine,
                    "stream_model_dir": str(self._paths["stream"]), "final_model_dir": str(self._paths["qwen"]),
                    "whisper_model_dir": str(self._paths["whisper"] or ""),
                    "engines": {key: dict(value) for key, value in self._health.items()}}

    def _new_job(self, clip_id):
        return _Job(str(clip_id), self._words, self._choice if self._final_enabled else "stream", self._context)

    def _notify(self, job, status, text="", engine=""):
        # Called under the condition. Only the newest event for a clip is needed;
        # phase changes carry the last draft so a slow UI never loses its text.
        if self._closed or self._current.get(job.clip_id) is not job:
            return
        job.phase = status
        self._events[job.clip_id] = (job, status, text, engine)
        self._cv.notify_all()

    def begin(self, clip_id, rate, channels):
        with self._cv:
            clip_id = str(clip_id)
            if self._closed or (clip_id not in self._current and len(self._current) >= _MAX_EVENTS):
                return False
            if self._live and self._live.clip_id != clip_id:
                old = self._live
                old.audio.clear()
                old.audio_bytes = 0
                old.deferred = True
                self._notify(old, "deferred", old.draft)
            job = self._new_job(clip_id)
            job.rate, job.channels = rate, channels
            self._live = self._current[job.clip_id] = job
            self._notify(job, "listening")
            return True

    def samples(self, clip_id, data):
        with self._cv:
            job = self._live
            if job is None or job.clip_id != str(clip_id) or job.deferred or not data:
                return False
            if job.audio_bytes + len(data) > _MAX_AUDIO_BYTES:
                job.deferred = True
                job.audio.clear()
                job.audio_bytes = 0
                self._notify(job, "deferred", job.draft)
                return False
            # Coalesce tiny datagrams. Device packet sizes don't set the time
            # limit of the buffer, and its number of objects is bounded as well.
            if job.audio and len(job.audio[-1]) + len(data) <= 8192:
                job.audio[-1].extend(data)
            else:
                job.audio.append(bytearray(data))
            job.audio_bytes += len(data)
            if job.audio_bytes >= max(1, job.rate // 12) * job.channels * 2:
                self._cv.notify_all()
            return True

    def end(self, clip_id, wav_path):
        with self._cv:
            job = self._current.get(str(clip_id))
            if self._closed or job is None or not job.rate or job.phase not in ("listening", "partial", "deferred"):
                return False
            if self._live is job:
                self._live = None
            job.audio.clear()
            job.audio_bytes = 0
            self._cv.notify_all()
            if not wav_path:
                self._current.pop(job.clip_id, None)
                self._events.pop(job.clip_id, None)
                return False
            if len(self._jobs) >= _MAX_JOBS:
                self._notify(job, "error", "整段识别队列已满。录音已保存，可以稍后重试。")
                return False
            job.path = wav_path
            self._jobs[job.clip_id] = job
            self._notify(job, "queued", job.draft)
            return True

    def retry(self, clip_id, wav_path):
        with self._cv:
            clip_id = str(clip_id)
            if (self._closed or not wav_path or (self._live and self._live.clip_id == clip_id)
                    or (clip_id not in self._current and len(self._current) >= _MAX_EVENTS)
                    or (len(self._jobs) >= _MAX_JOBS and clip_id not in self._jobs)):
                return False
            job = self._new_job(clip_id)
            job.path, job.force_probe = wav_path, True
            self._current[clip_id] = self._jobs[clip_id] = job
            self._notify(job, "queued")
            return True

    def _event_loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._events or self._closed)
                if self._closed:
                    return
                _, (job, status, text, engine) = self._events.popitem(last=False)
                if self._current.get(job.clip_id) is not job:
                    continue
            try:
                args = (job.clip_id, status, text, status == "done")
                if self._report_engine:
                    self._callback(*args, engine)
                else:
                    self._callback(*args)
            except Exception:
                _LOG.exception("更新语音识别状态失败")
            finally:
                with self._cv:
                    if status in ("done", "error") and self._current.get(job.clip_id) is job:
                        del self._current[job.clip_id]

    def _health_update(self, name, state, detail=""):
        with self._cv:
            self._health[name].update(state=state, detail=detail)

    def _get_model(self, name, job):
        # The per-engine lock serializes initial loading, including prewarming.
        key = job.hotwords if name == "stream" else ()
        failure = self._failures.get(name)
        if failure and not job.force_probe and time.monotonic() - failure[0] < _MAX_RETRY_DELAY:
            raise RuntimeError(failure[1])
        entry = self._engines.get(name)
        if entry and (entry.key == key or (name == "stream" and not getattr(entry.engine, "supports_hotwords", True))):
            return entry
        if name == "stream":
            from asr_stream import StreamEngine as Engine
        elif name == "qwen":
            from asr_final import FinalEngine as Engine
        else:
            from asr_fallback import FallbackEngine as Engine
        engine = Engine(self._paths[name], hotwords=list(job.hotwords))
        model = _Model(key, engine)
        with self._cv:
            if not self._closed:
                self._engines[name] = model
                self._instances[id(model)] = model
                if entry is not None:
                    entry.retired = True
            closed = self._closed
        if closed:
            self._close_engine(engine)
            raise RuntimeError("语音识别服务已关闭")
        if entry:
            self._release_model(entry, borrowed=False)
        return model

    @contextmanager
    def _model(self, name, job):
        with self._engine_locks[name]:
            with self._cv:
                if self._closed:
                    raise RuntimeError("语音识别服务已关闭")
            model = self._get_model(name, job)
            with self._cv:
                if self._closed:
                    raise RuntimeError("语音识别服务已关闭")
                model.users += 1
        try:
            yield model.engine
        finally:
            self._release_model(model, borrowed=True)

    def _release_model(self, model, borrowed):
        with self._cv:
            if borrowed:
                model.users -= 1
            if not model.retired or model.users or self._instances.pop(id(model), None) is None:
                return
        self._close_engine(model.engine)

    @staticmethod
    def _close_engine(engine):
        close = getattr(engine, "close", None)
        if close:
            try:
                close()
            except Exception:
                _LOG.debug("关闭语音识别引擎失败", exc_info=True)

    def _failed(self, name, exc):
        detail = (str(exc) or type(exc).__name__)[:350]
        # A cooldown includes failures in lazy initialization inside transcribe().
        prior = self._failures.get(name)
        if prior is None or time.monotonic() - prior[0] >= _MAX_RETRY_DELAY or prior[1] != detail:
            self._failures[name] = (time.monotonic(), detail)
        self._health_update(name, "unavailable", detail)

    def _ready(self, name, engine):
        self._failures.pop(name, None)
        with self._cv:
            health = self._health[name]
            health.update(state="ready", detail="")
            if name == "stream":
                if hasattr(engine, "backend"):
                    health.update(backend=engine.backend, supports_hotwords=engine.supports_hotwords)
            else:
                info = getattr(engine, "runtime_info", {})
                health.update({key: info[key] for key in ("name", "model_dir", "device", "compute_type") if key in info})

    def _live_loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or (self._live and self._live.audio and not self._live.deferred))
                if self._closed:
                    return
                job = self._live
            self._live_decode(job)

    def _live_decode(self, job):
        try:
            with self._model("stream", job) as engine:
                self._live_session(job, engine)
        except Exception as exc:
            with self._engine_locks["stream"]:
                self._failed("stream", exc)
            with self._cv:
                if self._live is job:
                    job.deferred = True
                    job.audio.clear()
                    job.audio_bytes = 0
                    self._notify(job, "deferred", job.draft)

    def _live_session(self, job, engine):
        lock = self._engine_locks["stream"]
        with lock:
            stream = engine.open(job.rate, job.channels)
        threshold = max(1, job.rate // 12) * job.channels * 2
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._live is not job or job.deferred or job.audio_bytes >= threshold)
                    if self._live is not job or job.deferred:
                        break
                    chunks = job.audio
                    job.audio, job.audio_bytes = deque(), 0
                    self._cv.notify_all()
                with lock:
                    text = stream.accept(b"".join(chunks))
                    self._ready("stream", engine)
                self._draft(job, text)
        finally:
            try:
                with lock:
                    text = stream.finish()
                self._draft(job, text)
            except Exception:
                _LOG.debug("实时识别结束时未返回草稿", exc_info=True)

    def _draft(self, job, text):
        with self._cv:
            if (self._current.get(job.clip_id) is job and job.phase not in ("done", "error")
                    and isinstance(text, str) and text.strip() and text.strip() != job.draft):
                job.draft = text.strip()
                phase = "partial" if job.phase in ("listening", "partial") else job.phase
                self._notify(job, phase, job.draft)

    def _final_loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._jobs or self._closed)
                if self._closed:
                    return
                _, job = self._jobs.popitem(last=False)
                if self._current.get(job.clip_id) is not job:
                    continue
                self._final_active = True
                self._notify(job, "processing", job.draft)
            try:
                outcome = self._transcribe(job)
                if outcome is None:
                    continue
                text, name = outcome
                with self._cv:
                    if self._current.get(job.clip_id) is job and not self._closed:
                        self._last_engine = name
                        self._notify(job, "done", text, name)
            except Exception as exc:
                with self._cv:
                    self._notify(job, "error", "转写失败：" + str(exc)[:1150])
            finally:
                with self._cv:
                    self._final_active = False
                    self._cv.notify_all()

    def _valid(self, job):
        with self._cv:
            return not self._closed and self._current.get(job.clip_id) is job

    def _transcribe(self, job):
        # Reject inaccessible/malformed input once, without marking models unavailable.
        path = Path(job.path)
        with wave.open(str(path), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("录音需要是 16 位 PCM WAV")
        errors = []
        for name in (_ENGINE_NAMES if job.engine == "auto" else (job.engine,)):
            if not self._valid(job):
                return None
            try:
                lock = self._engine_locks[name]
                with self._model(name, job) as engine:
                    if name == "stream":
                        text = self._whole_stream(engine, job, path)
                    else:
                        options = {"hotwords": list(job.hotwords)}
                        if name == "qwen" and job.context:
                            options["context"] = job.context
                        with lock:
                            text = engine.transcribe(path, **options)
                    if not isinstance(text, str):
                        raise ValueError("引擎未返回文字")
                    with lock:
                        self._ready(name, engine)
                return text.strip(), name
            except Exception as exc:
                if not self._valid(job):
                    return None
                with self._engine_locks[name]:
                    self._failed(name, exc)
                errors.append(name + "：" + (str(exc) or type(exc).__name__)[:350])
        raise RuntimeError("；".join(errors))

    def _whole_stream(self, engine, job, path):
        lock = self._engine_locks["stream"]
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            with lock:
                stream = engine.open(rate, wav.getnchannels())
            last = ""
            try:
                while self._valid(job):
                    pcm = wav.readframes(max(1, rate // 4))
                    if not pcm:
                        break
                    # Give live audio a turn between offline decoding blocks.
                    with self._cv:
                        if self._live and self._live.audio_bytes >= self._live.rate * self._live.channels // 6:
                            self._cv.wait(timeout=0.025)
                    with lock:
                        result = stream.accept(pcm)
                    if isinstance(result, str) and result.strip():
                        last = result
            finally:
                with lock:
                    result = stream.finish()
            return result if isinstance(result, str) and result.strip() else last

    def close(self):
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._live = None
            self._jobs.clear()
            self._events.clear()
            self._current.clear()
            engines = [model.engine for model in self._instances.values()]
            self._instances.clear()
            self._cv.notify_all()
        # Stop model servers now, including those in an active transcription.
        # A warmup still constructing its engine checks _closed before publishing.
        closing = [threading.Thread(target=self._close_engine, args=(engine,), daemon=True)
                   for engine in engines]
        for thread in closing:
            thread.start()
        limit = time.monotonic() + 15
        for thread in closing + self._workers:
            if thread is not threading.current_thread():
                thread.join(timeout=max(0, limit - time.monotonic()))
