"""Local streaming PCM16 WAV storage for Voice Inbox. No audio dependencies."""

import json
import logging
import os
import re
import struct
import sys
import threading
import uuid
from array import array
from datetime import datetime, timezone
from pathlib import Path


_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
_ID = re.compile(r"[0-9a-f]{32}")
_MAX_DATA = 0xFFFFFFFF - 36
_LOG = logging.getLogger(__name__)


def _iso(value=None):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value is None:
        value = datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _header(rate, channels, size):
    align = channels * 2
    return _HEADER.pack(
        b"RIFF", size + 36, b"WAVE", b"fmt ", 16, 1, channels, rate,
        rate * align, align, 16, b"data", size,
    )


def _atomic_json(path, data):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class _Lease:
    """A second desktop process must leave live recordings alone."""

    def __init__(self, path):
        self.path = path
        self.file = path.open("a+b")
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.file.close()
            raise

    def release(self):
        self.file.close()
        try:
            self.path.unlink(missing_ok=True)
        except PermissionError:
            pass  # Another process has just opened this same recovery lease.


class _Peaks:
    """Peak envelope with bounded memory, including for multi-hour input."""

    def __init__(self, rate, channels):
        self.width = max(1, rate // 100) * channels
        self.done = []
        self.used = 0
        self.peak = 0

    def feed(self, pcm):
        if sys.byteorder == "little":
            samples = memoryview(pcm).cast("h")
        else:
            converted = array("h")
            converted.frombytes(pcm)
            converted.byteswap()
            samples = memoryview(converted)
        offset = 0
        while offset < len(samples):
            stop = min(len(samples), offset + self.width - self.used)
            block = samples[offset:stop]
            self.peak = max(self.peak, -min(block), max(block))
            self.used += stop - offset
            offset = stop
            if self.used == self.width:
                self.done.append(self.peak)
                self.used = self.peak = 0
                if len(self.done) == 200:
                    self.done = [max(a, b) for a, b in zip(self.done[::2], self.done[1::2])]
                    self.width *= 2

    def values(self):
        peaks = self.done + ([self.peak] if self.used else [])
        return [round(peak / 32768, 4) for peak in peaks]


class VoiceStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._recover()

    def begin(self, sample_rate=48000, channels=1, source="iPhone", started_at=None, sent_at=None, clip_id=None):
        if sample_rate not in (16000, 44100, 48000) or channels not in (1, 2):
            raise ValueError("Expected PCM16 at 16000, 44100 or 48000 Hz, mono or stereo")
        clip_id = uuid.uuid4().hex if clip_id is None else clip_id
        if not isinstance(clip_id, str) or not _ID.fullmatch(clip_id):
            raise ValueError("Invalid recording ID")
        base = {
            "id": clip_id, "source": str(source), "started_at": _iso(started_at),
            "sample_rate": int(sample_rate), "channels": int(channels),
            "sent_at": _iso(sent_at) if sent_at is not None else None,
        }
        return _Recording(self, base)

    def get(self, recording_id):
        if not isinstance(recording_id, str) or not _ID.fullmatch(recording_id):
            return None
        path = self.directory / f"{recording_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def audio_path(self, recording_id):
        if not isinstance(recording_id, str) or not _ID.fullmatch(recording_id):
            return None
        path = self.directory / f"{recording_id}.wav"
        return path if path.is_file() else None

    def update_transcription(self, recording_id, changes):
        row = self.get(recording_id)
        if row is None:
            raise FileNotFoundError(recording_id)
        row.update(changes)
        _atomic_json(self.directory / f"{recording_id}.json", row)

    def list_recordings(self):
        records = []
        for path in self.directory.glob("*.json"):
            try:
                record = self.get(path.stem)
                if record is not None:
                    records.append(record)
            except (ValueError, OSError) as exc:
                _LOG.warning("Cannot read recording metadata %s: %s", path.name, exc)
        return sorted(records, key=lambda record: record["started_at"], reverse=True)

    def _recover(self):
        for pending in self.directory.glob("*.pending.json"):
            recording_id = pending.name.split(".", 1)[0]
            if not _ID.fullmatch(recording_id):
                continue
            try:
                lease = _Lease(self.directory / f"{recording_id}.lock")
            except OSError:
                continue
            try:
                if not pending.exists():
                    continue
                base = json.loads(pending.read_text(encoding="utf-8"))
                if recording_id != base.get("id"):
                    raise ValueError("Pending recording ID does not match its filename")
                final = self.directory / f"{recording_id}.wav"
                part = self.directory / f"{recording_id}.wav.part"
                if (self.directory / f"{recording_id}.json").is_file() and final.is_file():
                    pending.unlink()
                    continue
                path = final if final.is_file() else part
                if not path.exists():
                    pending.unlink()
                    continue
                stat = path.stat()
                align = 2 * base["channels"]
                size = max(0, stat.st_size - _HEADER.size) // align * align
                if not size:
                    path.unlink()
                    pending.unlink()
                    continue
                peaks = _Peaks(base["sample_rate"], base["channels"])
                with path.open("r+b") as handle:
                    handle.truncate(_HEADER.size + size)
                    handle.write(_header(base["sample_rate"], base["channels"], size))
                    while block := handle.read(128 * 1024):
                        peaks.feed(block)
                    handle.flush()
                    os.fsync(handle.fileno())
                if path != final:
                    os.replace(path, final)
                end = _iso(datetime.fromtimestamp(stat.st_mtime, timezone.utc))
                meta = _metadata(base, size, peaks, "interrupted", end)
                _atomic_json(self.directory / f"{recording_id}.json", meta)
                pending.unlink()
            except (KeyError, ValueError, OSError, struct.error) as exc:
                _LOG.warning("Could not recover recording %s: %s", recording_id, exc)
            finally:
                lease.release()


def _metadata(base, size, peaks, status, end):
    frames = size // (2 * base["channels"])
    return {
        **base, "finished_at": end, "duration_ms": round(frames * 1000 / base["sample_rate"]),
        "frames": frames, "status": status, "waveform": peaks.values(),
        "filename": f"{base['id']}.wav",
    }


class _Recording:
    def __init__(self, store, base):
        self.id = base["id"]
        self._base = base
        self._directory = store.directory
        self._part = self._directory / f"{self.id}.wav.part"
        self._pending = self._directory / f"{self.id}.pending.json"
        self._lease = _Lease(self._directory / f"{self.id}.lock")
        self._mutex = threading.Lock()
        self._peaks = _Peaks(base["sample_rate"], base["channels"])
        self._size = 0
        self._tail = b""
        self._closed = False
        self._result = None
        self._file = None
        try:
            if (self._pending.exists() or self._part.exists() or
                    (self._directory / f"{self.id}.json").exists() or
                    (self._directory / f"{self.id}.wav").exists()):
                raise FileExistsError(f"Recording {self.id} already exists")
            _atomic_json(self._pending, base)
            self._file = self._part.open("xb", buffering=0)
            self._file.write(_header(base["sample_rate"], base["channels"], 0))
        except BaseException:
            if self._file is not None:
                self._file.close()
            self._lease.release()
            raise

    def write(self, pcm_bytes):
        """Append little-endian interleaved int16 samples; tolerate split frames."""
        with self._mutex:
            if self._closed:
                raise ValueError("Recording is closed")
            pcm = memoryview(pcm_bytes).cast("B")
            if self._tail:
                pcm = memoryview(self._tail + bytes(pcm))
            align = 2 * self._base["channels"]
            length = len(pcm) // align * align
            if self._size + length > _MAX_DATA:
                raise ValueError("WAV RIFF limit reached")
            self._tail = bytes(pcm[length:])
            if length:
                block = pcm[:length]
                count = self._file.write(block)
                if count != length:
                    raise OSError("Incomplete PCM disk write")
                self._size += length
                self._peaks.feed(block)

    def snapshot(self):
        with self._mutex:
            if self._closed:
                return self._result
            return _metadata(self._base, self._size, self._peaks, "recording", None)

    def finish(self, interrupted=False, transcription=None):
        """Commit once. Empty recordings are discarded. Success returns metadata."""
        with self._mutex:
            if self._closed:
                return self._result
            self._closed = True
            try:
                if not self._size:
                    self._file.close()
                    self._part.unlink()
                    self._pending.unlink()
                    return None
                self._file.seek(0)
                self._file.write(_header(self._base["sample_rate"], self._base["channels"], self._size))
                self._file.flush()
                os.fsync(self._file.fileno())
                self._file.close()
                os.replace(self._part, self._directory / f"{self.id}.wav")
                status = "interrupted" if interrupted else "complete"
                meta = _metadata(self._base, self._size, self._peaks, status, _iso())
                if transcription:
                    meta.update(transcription)
                _atomic_json(self._directory / f"{self.id}.json", meta)
                self._result = meta
                self._pending.unlink()
                return meta
            finally:
                self._file.close()
                self._lease.release()
