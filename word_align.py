"""Match transcript offsets to locally recognized acoustic boundaries, in seconds."""

from difflib import SequenceMatcher
from functools import lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unicodedata
import wave


_jobs = threading.Lock()


def _han(ch):
    n = ord(ch)
    return 0x3400 <= n <= 0x4DBF or 0x4E00 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x323AF


def _tokens(text):
    """Cover every code point, keeping Western words and their apostrophes intact."""
    i = 0
    while i < len(text):
        start = i
        ch = text[i]
        i += 1
        if ch.isalnum() and not _han(ch):
            while i < len(text) and not _han(text[i]):
                ch = text[i]
                if ch.isalnum() or unicodedata.category(ch).startswith("M"):
                    i += 1
                elif ch in "'’" and i + 1 < len(text) and text[i + 1].isalnum() and not _han(text[i + 1]):
                    i += 1
                else:
                    break
        elif ch.isspace():
            while i < len(text) and text[i].isspace():
                i += 1
        yield {"text": text[start:i], "start_char": start, "end_char": i, "start": None, "end": None,
               "source": None, "heard_text": None, "context_start": None, "context_end": None}


def _key(text):
    if not any(ch.isalnum() for ch in text):
        return ""
    return unicodedata.normalize("NFKC", text).replace("’", "'").casefold()


@lru_cache(maxsize=1)
def _pinyin():
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        # A venv can reuse the pure-Python dictionary from its base interpreter
        # without adding unrelated base packages to the inference environment.
        source = Path(sys.base_prefix) / "Lib" / "site-packages" / "pypinyin" / "__init__.py"
        if not source.is_file():
            return None
        spec = importlib.util.spec_from_file_location("pypinyin", source)
        package = importlib.util.module_from_spec(spec)
        sys.modules["pypinyin"] = package
        spec.loader.exec_module(package)
        lazy_pinyin = package.lazy_pinyin
    return lazy_pinyin


def _match(rows, evidence):
    """Never transfer boundaries by token position across substitutions or insertions."""
    targets = [(i, _key(row["text"])) for i, row in enumerate(rows) if _key(row["text"])]
    heard = [_key(item[0]) for item in evidence]
    wanted = [key for _, key in targets]
    matcher = SequenceMatcher(None, wanted, heard, autojunk=False)
    def assign(target, source, kind):
        row = rows[targets[target][0]]
        row["start"], row["end"] = evidence[source][1:3]
        row["source"], row["heard_text"] = kind, evidence[source][0]

    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            target, source = block.a + offset, block.b + offset
            # A lone common syllable shared by otherwise unrelated sentences is
            # insufficient evidence for this occurrence.
            if block.size == 1 and len(wanted) > 1 and len(heard) > 1 and _han(wanted[target][0]):
                continue
            assign(target, source, "exact")
    for op, a, b, c, d in matcher.get_opcodes():
        if op != "replace" or b - a != d - c or not (1 <= b - a <= 8):
            continue
        if not (a and c and b < len(wanted) and d < len(heard)):
            continue
        if wanted[a-1] != heard[c-1] or wanted[b] != heard[d]:
            continue
        if any(rows[targets[j][0]]["source"] != "exact" for j in (a - 1, b)):
            continue
        if not all(len(token) == 1 and _han(token) for token in wanted[a:b] + heard[c:d]):
            continue
        romanize = _pinyin()
        if romanize and romanize("".join(wanted[a:b])) == romanize("".join(heard[c:d])):
            for i in range(b - a):
                assign(a + i, c + i, "homophone")


def _contexts(rows, duration):
    """Give ambiguous words a distinctly labelled preview of their audible neighbours."""
    spoken = [row for row in rows if _key(row["text"])]
    next_row = None
    following = [None] * len(spoken)
    for i in range(len(spoken) - 1, -1, -1):
        following[i] = next_row
        if spoken[i]["start"] is not None:
            next_row = i
    previous = None
    for i, row in enumerate(spoken):
        if row["start"] is not None:
            previous = i
            continue
        near = [j for j in (previous, following[i]) if j is not None and abs(j-i) <= 8]
        if near:
            a, b = spoken[near[0]]["start"], spoken[near[-1]]["end"]
            if previous is None and b <= 10:
                a = 0.
            elif following[i] is None and duration - a <= 10:
                b = duration
            if 0 < b - a <= 10:
                row["context_start"], row["context_end"] = a, b
    return rows


def _trim_to_voice(words, samples):
    """Use observed pauses to keep a word out of neighbouring speech and silence."""
    import numpy as np
    stride = 160
    frames = samples[:len(samples) // stride * stride].reshape(-1, stride)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    if not len(rms):
        return []
    level = max(2e-5, rms.max() * 0.002, min(rms.max() * 0.06, np.percentile(rms, 10) * 3))
    active = np.flatnonzero(rms > level)
    groups = np.split(active, np.flatnonzero(np.diff(active) > 25) + 1)
    islands = [(max(0., g[0] * .01 - .01), min(len(samples) / 16000, (g[-1] + 2) * .01))
               for g in groups if len(g) >= 4]
    if not islands:
        return []
    buckets = [[] for _ in islands]
    last = 0
    for word, a, b in words:
        options = []
        for i in range(last, len(islands)):
            lo, hi = islands[i]
            overlap = min(b, hi) - max(a, lo)
            if overlap >= -.24:
                options.append((overlap, i))
        if not options:
            continue
        options.sort(reverse=True)
        best, i = options[0]
        if best <= 0 and len(options) > 1 and best - options[1][0] < .04:
            continue
        buckets[i].append((word, a, b))
        last = i
    result = []
    for (lo, hi), bucket in zip(islands, buckets):
        for i, (word, a, b) in enumerate(bucket):
            if i == 0 and abs(a - lo) <= .45:
                a = lo
            if i == len(bucket) - 1 and abs(b - hi) <= .7:
                b = hi
            a, b = max(a, lo), min(b, hi)
            if a < b:
                result.append((word, a, b))
    return result


def _windows(path):
    """Read bounded overlapping windows. The original WAV clock owns all offsets."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(path) as wav:
        rate = wav.samplerate
        step, overlap = 24 * rate, round(1.2 * rate)
        for left in range(0, len(wav), step):
            right = min(left + step, len(wav))
            begin = max(0, left - overlap)
            stop = min(len(wav), right + overlap)
            wav.seek(begin)
            samples = wav.read(stop - begin, dtype="float32", always_2d=True).mean(axis=1)
            if len(samples) < rate * 0.09 or np.max(np.abs(samples)) < 1e-6:
                continue
            if rate != 16000:
                divisor = math.gcd(rate, 16000)
                samples = resample_poly(samples, 16000 // divisor, rate // divisor)
            yield samples, begin / rate, left / rate, right / rate


def _acoustic_words(path, folder, english=False, mixed=False):
    import numpy as np

    engine = None
    heard = []
    for samples, origin, left, right in _windows(path):
        if engine is None:
            if english:
                from faster_whisper import WhisperModel
                engine = WhisperModel(str(folder), device="cpu", compute_type="int8", cpu_threads=2,
                                      num_workers=1, local_files_only=True)
            else:
                from funasr_onnx import Paraformer
                engine = Paraformer(str(folder), batch_size=1, quantize=True, intra_op_num_threads=2)
        if english:
            segments, _ = engine.transcribe(
                samples, language=None if mixed else "en", beam_size=1, word_timestamps=True,
                condition_on_previous_text=False, vad_filter=True, temperature=0,
            )
            words = []
            for segment in segments:
                for w in segment.words or []:
                    parts = [t["text"] for t in _tokens(w.word.strip()) if _key(t["text"])]
                    if len(parts) == 1 and w.probability >= 0.25:
                        words.append((parts[0], w.start, w.end))
        else:
            from funasr_onnx.utils.postprocess_utils import sentence_postprocess
            output = engine.infer(*engine.extract_feat([samples]))
            if len(output) != 4:
                raise RuntimeError("Paraformer 模型没有声学时间戳输出")
            tokens = engine.decode(output[0], output[1])[0]
            if tokens and tokens[-1] == "</s>":
                tokens = tokens[:-1]
            # BiCIF has one onset peak per token and a final boundary peak.
            # Use the raw boundaries, before silence midpoint/tail heuristics.
            peaks = (np.flatnonzero(output[3][0].ravel() > 1.0 - 1e-4) - 1.5) * 0.02
            if not tokens or len(peaks) != len(tokens) + 1:
                continue
            spans = [[max(0., float(a)), max(0., float(b))] for a, b in zip(peaks, peaks[1:])]
            _, spans, tokens = sentence_postprocess(tokens, spans)
            if len(spans) != len(tokens):
                continue
            words = [(word, a, b) for word, (a, b) in zip(tokens, spans)]
        for word, a, b in _trim_to_voice(words, samples):
            if not (math.isfinite(a) and math.isfinite(b)):
                continue
            a, b = max(0., a), min(len(samples) / 16000, b)
            if a < b and left <= origin + (a + b) / 2 < right:
                heard.append((word, round(origin + a, 3), round(origin + b, 3)))
    return heard


def _worker(path, rows):
    from asr_fallback import _small_model
    from asr_final import _runtime_dir

    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    keys = [_key(row["text"]) for row in rows if _key(row["text"])]
    chinese = any(_han(key[0]) for key in keys)
    if chinese:
        folder = Path(os.environ.get("VOICE_INBOX_ALIGN_PARAFORMER") or _runtime_dir() / "models" / "stream")
        if not all((folder / f).is_file() for f in ("model_quant.onnx", "config.yaml", "tokens.json", "am.mvn")):
            raise RuntimeError("缺少带声学时间戳的本地 Paraformer ONNX 模型")
        _match(rows, _acoustic_words(path, folder))
    missing_latin = any(_key(row["text"]) and row["text"][0].isascii()
                        and row["text"][0].isalnum() and row["start"] is None for row in rows)
    if missing_latin or not chinese:
        configured = os.environ.get("VOICE_INBOX_ALIGN_WHISPER_MODEL")
        folder = Path(configured) if configured else _small_model()
        if not folder or not (folder / "model.bin").is_file():
            if chinese:
                return _contexts(rows, duration)
            raise RuntimeError("缺少本地 Whisper 英文词级时间戳模型")
        candidates = [dict(row, start=None, end=None) for row in rows]
        _match(candidates, _acoustic_words(path, folder, english=True, mixed=chinese))
        # Recover English words only between their verified Chinese neighbours.
        following = float("inf")
        limits = [following] * len(rows)
        for i in range(len(rows) - 1, -1, -1):
            limits[i] = following
            if rows[i]["start"] is not None:
                following = rows[i]["start"]
        preceding = 0.
        for i, (row, candidate) in enumerate(zip(rows, candidates)):
            if (row["start"] is None and _key(row["text"]) and not _han(row["text"][0])
                    and candidate["start"] is not None and preceding <= candidate["start"] < candidate["end"] <= limits[i]):
                row["start"], row["end"] = candidate["start"], candidate["end"]
                row["source"], row["heard_text"] = candidate["source"], candidate["heard_text"]
            if row["end"] is not None:
                preceding = row["end"]
    return _contexts(rows, duration)


def align(wav_path, text, *, cancel=None):
    """Return exact source spans and acoustic seconds, or None for unaligned spans."""
    from asr_fallback import _runtime

    if not isinstance(text, str):
        raise TypeError("text must be str")
    rows = list(_tokens(text))
    if not any(_key(row["text"]) for row in rows):
        return rows
    path = Path(wav_path).resolve(strict=True)
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    if duration == 0:
        return rows
    python = os.environ.get("VOICE_INBOX_ALIGN_PYTHON") or _runtime()
    if not python:
        raise RuntimeError("缺少本地时间对齐 Python 环境")
    command = [str(python), "-X", "utf8", "-B", str(Path(__file__).resolve()), "--worker"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    while not _jobs.acquire(timeout=0.25):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("时间对齐已取消")
    try:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("时间对齐已取消")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace", env=env, creationflags=flags) as proc:
            deadline = time.monotonic() + max(180, duration * 5 + 90)
            message = json.dumps([str(path), text], ensure_ascii=True)
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("时间对齐已取消")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("本地时间对齐超时")
                    try:
                        stdout, stderr = proc.communicate(message, timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        message = None
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
            if proc.returncode:
                raise RuntimeError((stderr.strip().splitlines() or ["时间对齐工作进程异常退出"])[-1][:500])
            return json.loads(stdout)
    finally:
        _jobs.release()


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    wire = sys.stdout
    sys.stdout = sys.stderr
    audio_path, transcript = json.load(sys.stdin)
    result = _worker(audio_path, list(_tokens(transcript)))
    print(json.dumps(result, ensure_ascii=True), file=wire)
