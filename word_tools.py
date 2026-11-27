"""Revision-scoped word segmentation, audio alignment and optional editorial suggestions."""

import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import unicodedata
import uuid
import wave
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path


_LOG = logging.getLogger(__name__)
_FORMAT = 1
_MAX_PENDING = 12
_MAX_CACHED = 24
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_ASCII_WORD = re.compile(r"(?:[0-9]{1,3}(?:[,，][0-9]{3})+(?:\.[0-9]+)?[%％]?|"
                         r"[0-9]+(?:\.[0-9]+)?[%％]|[A-Za-z0-9]+(?:[._+'’/-][A-Za-z0-9]+)*)")
_IMPORT_LOCK = threading.Lock()
_SEGMENT_LOCK = threading.Lock()
_TOKENIZER = None


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _terms(hotwords):
    if isinstance(hotwords, str):
        hotwords = re.split(r"[,，;；、\r\n]+", hotwords)
    return tuple(sorted({w.strip() for w in hotwords or () if isinstance(w, str) and w.strip()}))


def _config_key(terms, context):
    return _hash(json.dumps([terms, context], ensure_ascii=False, separators=(",", ":")))


def _han(c):
    code = ord(c)
    return (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or
            0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x323AF)


def _spoken(c):
    return c.isalnum()


def _mark(c):
    return unicodedata.category(c).startswith("M") or 0x1F3FB <= ord(c) <= 0x1F3FF


def _kind(text):
    if text.isspace():
        return "space"
    return "word" if any(_spoken(c) for c in text) else "punct"


def _optional_package(name):
    with _IMPORT_LOCK:
        try:
            return importlib.import_module(name)
        except ImportError:
            pass
        project = Path(__file__).resolve().parent
        explicit = os.environ.get("VOICE_INBOX_JIEBA_PATH") if name.startswith("jieba") else None
        roots = [Path(explicit).expanduser()] if explicit else []
        roots += [parent / ".voice-asr-runtime" / "python-packages" for parent in (project, *project.parents[:2])]
        for root in roots:
            folder = root if root.name == name else root / name
            init = folder / "__init__.py"
            if not init.is_file():
                continue
            spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(folder)])
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name, None)
                continue
            return module
    return None


class _Segmenter:
    def __init__(self):
        self.tokenizer = None
        self.name = "basic"
        for name in ("jieba", "jieba_fast"):
            try:
                module = _optional_package(name)
                if module:
                    tokenizer = module.Tokenizer()
                    tokenizer.initialize()
                    self.tokenizer, self.name = tokenizer, name
                    break
            except Exception:
                _LOG.debug("分词器启动失败", exc_info=True)

    def _plain(self, text, start, end):
        while start < end:
            c = text[start]
            stop = start + 1
            if _han(c):
                while stop < end and _han(text[stop]):
                    stop += 1
                chunk = text[start:stop]
                pieces = self.tokenizer.cut(chunk, HMM=True) if self.tokenizer else chunk
                cursor = start
                for word in pieces:
                    if not word or not text.startswith(word, cursor) or cursor + len(word) > stop:
                        raise ValueError("分词器返回了不匹配的原文位置")
                    yield cursor, cursor + len(word), False
                    cursor += len(word)
                if cursor != stop:
                    raise ValueError("分词器遗漏了部分原文")
            else:
                latin = _ASCII_WORD.match(text, start, end)
                if latin:
                    stop = latin.end()
                    while stop < end and _mark(text[stop]):
                        stop += 1
                elif c.isspace():
                    while stop < end and text[stop].isspace():
                        stop += 1
                elif _spoken(c):
                    while stop < end and (_spoken(text[stop]) or _mark(text[stop])) and not _han(text[stop]):
                        stop += 1
                else:
                    if (0x1F1E6 <= ord(c) <= 0x1F1FF and stop < end
                            and 0x1F1E6 <= ord(text[stop]) <= 0x1F1FF):
                        stop += 1
                    while stop < end:
                        if _mark(text[stop]):
                            stop += 1
                        elif text[stop] == "\u200d" and stop + 1 < end:
                            stop += 2
                        else:
                            break
                yield start, stop, False
            start = stop

    def cut(self, text, hotwords):
        # Reserve user terms before dictionary segmentation. Prefer the longest
        # overlapping term at each position and keep the original spelling.
        terms = []
        for word in sorted(hotwords, key=lambda w: (-len(w), w)):
            if _kind(word) != "word":
                continue
            left = r"(?<![A-Za-z0-9_])" if word[0].isascii() and word[0].isalnum() else ""
            right = r"(?![A-Za-z0-9_])" if word[-1].isascii() and word[-1].isalnum() else ""
            terms.append(left + re.escape(word) + right)
        matches = re.finditer("|".join(terms), text, re.IGNORECASE) if terms else ()
        words = []
        def append(a, b, custom):
            value = text[a:b]
            words.append({"text": value, "kind": _kind(value), "start_char": a, "end_char": b,
                          "hotword": custom, "start": None, "end": None, "timing_source": None,
                          "context_start": None, "context_end": None})
        cursor = 0
        for match in matches:
            for span in self._plain(text, cursor, match.start()):
                append(*span)
            append(match.start(), match.end(), True)
            cursor = match.end()
        for span in self._plain(text, cursor, len(text)):
            append(*span)
        return words


def segment(text, hotwords=()):
    """Return the original text as consecutive dictionary tokens and Unicode offsets."""
    global _TOKENIZER
    if not isinstance(text, str):
        raise ValueError("待分词的原文须为文字")
    with _SEGMENT_LOCK:
        if _TOKENIZER is None:
            _TOKENIZER = _Segmenter()
        tokenizer = _TOKENIZER
    return {"words": tokenizer.cut(text, _terms(hotwords)), "segmenter": tokenizer.name,
            "segmenter_error": "" if tokenizer.tokenizer else "未找到结巴分词，已按汉字、英文单词和专用词拆分"}


def _times(words, units, text, duration):
    # A timestamp atom may cover a whole English word. Never split its time or
    # extrapolate an interval for a word with unmatched spoken characters.
    by_char, context = {}, {}
    def valid(s, e):
        return (type(s) in (int, float) and type(e) in (int, float) and math.isfinite(s)
                and math.isfinite(e) and 0 <= s < min(e, duration) and e <= duration + 0.02)
    for atom in units:
        if not isinstance(atom, dict):
            continue
        a, b = atom.get("start_char"), atom.get("end_char")
        s, e = atom.get("start"), atom.get("end")
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text) or atom.get("text") != text[a:b]:
            continue
        cs, ce = atom.get("context_start"), atom.get("context_end")
        if valid(cs, ce):
            for pos in range(a, b):
                context[pos] = (cs, min(ce, duration))
        source = atom.get("source", "exact")
        if source not in ("exact", "homophone") or not valid(s, e):
            continue
        span = (a, b, float(s), min(float(e), duration), source, atom.get("heard_text") or text[a:b])
        for pos in range(a, b):
            if _spoken(text[pos]):
                by_char[pos] = span if pos not in by_char else None
    last_start, last_end = 0, 0
    for word in words:
        if word["kind"] != "word":
            continue
        a, b = word["start_char"], word["end_char"]
        positions = [pos for pos in range(a, b) if _spoken(text[pos])]
        parts = [by_char.get(pos) for pos in positions]
        if not parts or any(p is None or p[0] < a or p[1] > b for p in parts):
            anchors = [context[pos] for pos in positions if pos in context]
            if anchors:
                anchors.extend((p[2], p[3]) for p in parts if p)
                word.update(context_start=min(x[0] for x in anchors), context_end=max(x[1] for x in anchors))
            continue
        if any(p[2] > q[2] or p[3] > q[3] for p, q in zip(parts, parts[1:])):
            continue
        start, end = parts[0][2], parts[-1][3]
        if start < last_start or end < last_end or end <= start:
            continue
        homophone = any(p[4] == "homophone" for p in parts)
        word.update(start=start, end=end, timing_source="homophone" if homophone else "aligned")
        if homophone:
            word["timing_text"] = "".join(p[5] for i, p in enumerate(parts) if not i or p != parts[i - 1])
        last_start, last_end = start, end


def _validated_suggestions(raw, text):
    if not isinstance(raw, list):
        raise ValueError("纠错引擎未返回建议列表")
    suggestions = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        a, b = item.get("start"), item.get("end")
        old, new, why = item.get("original"), item.get("replacement"), item.get("reason")
        if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text)
                or old != text[a:b] or not isinstance(new, str) or new == old or (a, b, new) in seen):
            continue
        seen.add((a, b, new))
        suggestions.append({"start_char": a, "end_char": b, "original": old,
                            "replacement": new, "reason": why if isinstance(why, str) else ""})
    return sorted(suggestions, key=lambda item: (item["start_char"], item["end_char"]))


@dataclass(eq=False)
class _Task:
    clip_id: str
    revision: int
    text: str
    wav: object
    terms: tuple
    context: str
    correct: bool
    result: dict
    cancel: object = field(default_factory=threading.Event)


class WordTools:
    def __init__(self, data_dir, on_update=None):
        self.folder = Path(data_dir) / "word-analysis"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.on_update = on_update
        self._cv = threading.Condition()
        self._cache = OrderedDict()
        self._pending = OrderedDict()
        self._active = {}
        self._closed = False
        self._used_corrector = False
        self._worker = threading.Thread(target=self._loop, daemon=True, name="inbox-word-analysis")
        self._worker.start()

    def _file(self, clip_id, hint=False):
        if not isinstance(clip_id, str) or not _ID.fullmatch(clip_id):
            raise ValueError("录音编号无效")
        # Prefix also handles Windows reserved basenames for non-UUID callers.
        return self.folder / ("clip-" + clip_id + (".edit.json" if hint else ".json"))

    @staticmethod
    def _read_file(path):
        try:
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) and data.get("format") == _FORMAT else None
        except (OSError, UnicodeError, ValueError):
            return None

    def _read(self, clip_id):
        path = self._file(clip_id)
        with self._cv:
            hit = self._cache.get(clip_id)
            if hit is not None:
                self._cache.move_to_end(clip_id)
                return hit
            saved = self._read_file(path)
            if (not saved or saved.get("id") != clip_id or type(saved.get("revision")) is not int
                    or not {"text_sha256", "settings_sha256", "status", "words", "suggestions",
                            "alignment_status", "correction_status", "segmenter"} <= saved.keys()
                    or not isinstance(saved.get("text"), str) or _hash(saved["text"]) != saved["text_sha256"]):
                return None
            self._cache_result(clip_id, saved)
            return saved

    def _cache_result(self, clip_id, result):
        self._cache[clip_id] = result
        self._cache.move_to_end(clip_id)
        if len(self._cache) > _MAX_CACHED:
            self._cache.popitem(last=False)

    def get(self, clip_id, revision, text, hotwords=None, context=None):
        result = self._read(clip_id)
        if not result or result.get("revision") != revision or result.get("text_sha256") != _hash(text):
            return None
        if hotwords is not None or context is not None:
            if result.get("settings_sha256") != _config_key(_terms(hotwords), context or ""):
                return None
        return copy.deepcopy(result)

    def request(self, clip_id, revision, text, wav_path, hotwords=(), context="", correct=False, force=False):
        self._file(clip_id)
        if type(revision) is not int or revision < 0 or not isinstance(text, str):
            raise ValueError("转写版本或原文无效")
        terms, context = _terms(hotwords), context or ""
        if not isinstance(context, str):
            raise ValueError("口述背景无效")
        digest, settings = _hash(text), _config_key(terms, context)
        with self._cv:
            if self._closed:
                raise RuntimeError("词级分析服务已关闭")
            previous = self._read(clip_id)
            if previous and previous["revision"] > revision:
                raise ValueError("转写版本已更新")
            if previous and previous["revision"] == revision and previous["text_sha256"] != digest:
                raise ValueError("当前版本的正文已变化，请刷新后重试")
            same = (previous and previous["revision"] == revision and previous["text_sha256"] == digest
                    and previous["settings_sha256"] == settings)
            running = self._active.get(clip_id)
            if (same and running and running.revision == revision and running.text == text
                    and running.result["settings_sha256"] == settings):
                if correct and not running.correct:
                    running.correct = True
                    running.result = {**running.result, "correction_status": "queued"}
                    self._cache_result(clip_id, running.result)
                return copy.deepcopy(running.result)
            if same and not force and (not correct or previous["correction_status"] != "not_requested"):
                return copy.deepcopy(previous)
            if len(self._pending) >= _MAX_PENDING and clip_id not in self._pending:
                raise RuntimeError("词级分析队列已满，可稍后重试")
            if running:
                running.cancel.set()
            if same and not force:
                result = {**previous, "status": "queued", "correction_status": "queued"}
            else:
                result = {"format": _FORMAT, "id": clip_id, "revision": revision, "text": text,
                          "text_sha256": digest, "settings_sha256": settings, "status": "queued",
                          "words": [], "suggestions": [], "segmenter": "", "segmenter_error": "",
                          "alignment_status": "queued", "alignment_error": "",
                          "correction_status": "queued" if correct else "not_requested",
                          "correction_error": "", "error": ""}
            job = _Task(clip_id, revision, text, wav_path, terms, context, bool(correct), result)
            self._active[clip_id] = self._pending[clip_id] = job
            self._cache_result(clip_id, result)
            self._cv.notify()
        return copy.deepcopy(result)

    def _signal(self, job):
        if self.on_update:
            try:
                self.on_update(job.clip_id, job.revision)
            except Exception:
                _LOG.exception("通知词级分析结果失败")

    def _publish(self, job, **changes):
        with self._cv:
            if self._closed or self._active.get(job.clip_id) is not job:
                return False
            job.result = {**job.result, **changes}
            self._cache_result(job.clip_id, job.result)
        self._signal(job)
        return True

    def _loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    break
                _, job = self._pending.popitem(last=False)
            try:
                self._analyze(job)
            except Exception as exc:
                if self._publish(job, status="error", error=str(exc)[:500]):
                    try:
                        self._finish(job)
                    except OSError:
                        _LOG.exception("无法保存词级分析状态")
                        with self._cv:
                            if self._active.get(job.clip_id) is job:
                                self._active.pop(job.clip_id)
        if self._used_corrector:
            close = getattr(sys.modules.get("word_correct"), "close", None)
            if close:
                try:
                    close()
                except Exception:
                    _LOG.debug("无法释放词级纠错引擎", exc_info=True)

    def _analyze(self, job):
        if not self._publish(job, status="processing"):
            return
        if not job.result["segmenter"]:
            result = segment(job.text, job.terms)
            if not self._publish(job, **result, alignment_status="processing"):
                return
            words = [dict(w) for w in result["words"]]
            error = ""
            try:
                if any(w["kind"] == "word" for w in words):
                    from word_align import align
                    with wave.open(str(job.wav), "rb") as audio:
                        duration = audio.getnframes() / audio.getframerate()
                    options = {"cancel": job.cancel} if "cancel" in inspect.signature(align).parameters else {}
                    units = align(job.wav, job.text, **options)
                    _times(words, units, job.text, duration)
                self._inherit(job, words)
                spoken = [w for w in words if w["kind"] == "word"]
                matched = sum(w["start"] is not None for w in spoken)
                alignment = "ready" if matched == len(spoken) else "partial" if matched else "unmatched"
            except Exception as exc:
                alignment, error = "unavailable", str(exc)[:500]
                self._inherit(job, words)
            if not self._publish(job, words=words, alignment_status=alignment, alignment_error=error):
                return
        while not job.cancel.is_set():
            if job.correct and job.result["correction_status"] not in ("ready", "unavailable"):
                if not self._publish(job, correction_status="processing"):
                    return
                try:
                    from word_correct import suggest
                    self._used_corrector = True
                    options = {"hotwords": list(job.terms), "context": job.context}
                    if "cancel" in inspect.signature(suggest).parameters:
                        options["cancel"] = job.cancel
                    raw = suggest(job.text, job.result["words"], **options)
                    changes = {"suggestions": _validated_suggestions(raw, job.text), "correction_status": "ready"}
                except Exception as exc:
                    changes = {"suggestions": [], "correction_status": "unavailable", "correction_error": str(exc)[:500]}
                if not self._publish(job, **changes):
                    return
            if self._finish(job):
                return

    def _temp_json(self, path, data):
        tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            return tmp
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _finish(self, job):
        result = {**job.result, "status": "error" if job.result["status"] == "error" else "ready"}
        path = self._file(job.clip_id)
        tmp = self._temp_json(path, result)
        try:
            with self._cv:
                if self._closed or self._active.get(job.clip_id) is not job:
                    return True
                if job.correct and result["status"] != "error" and result["correction_status"] not in ("ready", "unavailable"):
                    return False
                os.replace(tmp, path)
                job.result = result
                self._cache_result(job.clip_id, result)
                self._active.pop(job.clip_id)
        finally:
            tmp.unlink(missing_ok=True)
        self._signal(job)
        return True

    def edit(self, clip_id, revision, text, start_char, end_char, replacement, expected=None):
        self._file(clip_id)
        if (not isinstance(text, str) or not isinstance(replacement, str) or type(revision) is not int
                or type(start_char) is not int or type(end_char) is not int
                or not 0 <= start_char < end_char <= len(text)):
            raise ValueError("修改的词语范围无效")
        old = text[start_char:end_char]
        if expected is not None and old != expected:
            raise ValueError("词语已更新，请刷新后修改")
        revised = text[:start_char] + replacement + text[end_char:]
        previous = self._read(clip_id)
        if (previous and previous.get("revision") == revision and previous.get("text_sha256") == _hash(text)
                and old != replacement and old and replacement and all(_han(c) for c in old + replacement)):
            match = next((w for w in previous["words"] if w["start_char"] == start_char and w["end_char"] == end_char
                          and w.get("timing_source") == "aligned" and w.get("start") is not None), None)
            if match:
                hint = {"format": _FORMAT, "revision": revision + 1, "text_sha256": _hash(revised),
                        "old": old, "new": replacement, "start_char": start_char,
                        "end_char": start_char + len(replacement), "start": match["start"], "end": match["end"]}
                path = self._file(clip_id, hint=True)
                try:
                    tmp = self._temp_json(path, hint)
                    try:
                        os.replace(tmp, path)
                    finally:
                        tmp.unlink(missing_ok=True)
                except OSError:
                    _LOG.debug("无法保存原词的时间提示", exc_info=True)
        return revised

    def _inherit(self, job, words):
        hint = self._read_file(self._file(job.clip_id, hint=True))
        if not hint or hint.get("revision") != job.revision or hint.get("text_sha256") != job.result["text_sha256"]:
            return
        if (not {"old", "new", "start_char", "end_char", "start", "end"} <= hint.keys()
                or not isinstance(hint["old"], str) or not isinstance(hint["new"], str)
                or any(type(hint[key]) not in (int, float) or not math.isfinite(hint[key]) for key in ("start", "end"))
                or not 0 <= hint["start"] < hint["end"]):
            return
        target = next((w for w in words if w["start"] is None and w["start_char"] == hint["start_char"]
                       and w["end_char"] == hint["end_char"] and w["text"] == hint["new"]), None)
        if target is None:
            return
        for word in words:
            if word["start"] is None:
                continue
            if ((word["end_char"] <= target["start_char"] and word["end"] > hint["start"] + 0.08)
                    or (word["start_char"] >= target["end_char"] and word["start"] < hint["end"] - 0.08)):
                return
        try:
            pinyin = _optional_package("pypinyin")
            if not pinyin:
                return
            # Use neighboring Han characters for common polyphonic words.
            a, b = target["start_char"], target["end_char"]
            left, right = a, b
            while left > max(0, a - 12) and _han(job.text[left - 1]):
                left -= 1
            while right < min(len(job.text), b + 12) and _han(job.text[right]):
                right += 1
            def tones(text):
                phrase = job.text[left:a] + text + job.text[b:right]
                syllables = pinyin.lazy_pinyin(phrase, style=pinyin.Style.TONE3, neutral_tone_with_five=True)
                return syllables[a-left:a-left+len(text)]
            if tones(hint["old"]) == tones(hint["new"]):
                target.update(start=hint["start"], end=hint["end"], timing_source="edited_span", timing_text=hint["old"])
        except Exception:
            _LOG.debug("无法核对同音词的原音频位置", exc_info=True)

    def invalidate(self, clip_id):
        path = self._file(clip_id)
        with self._cv:
            job = self._active.pop(clip_id, None)
            if job:
                job.cancel.set()
            self._pending.pop(clip_id, None)
            self._cache.pop(clip_id, None)
            path.unlink(missing_ok=True)

    def close(self):
        with self._cv:
            self._closed = True
            for job in self._active.values():
                job.cancel.set()
            self._pending.clear()
            self._active.clear()
            self._cv.notify_all()
        if self._worker is not threading.current_thread():
            self._worker.join(timeout=8)
