"""Local desktop voice inbox with optional, background speech recognition."""
import argparse
import ipaddress
import json
import logging
import os
import queue
import re
import socket
import sys
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from voice_asr import AsrService
from voice_store import VoiceStore
from voice_wire import PcmReceiver


BROWSER = "127.0.0.1"
AUDIO_ROUTE = re.compile(r"/audio/([a-f0-9]{32})")
BYTE_RANGE = re.compile(r"bytes=([0-9]*)-([0-9]*)")
CLIP_ID = re.compile(r"[a-f0-9]{32}")
MAX_BODY = 1024 * 1024
WEB_SCRIPTS = {"/asr-settings.js": "asr_settings.js", "/word-tools.js": "word_ui.js"}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def interface_addresses(host):
    if host != "0.0.0.0":
        return [host]
    addresses = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            # UDP connect selects an interface. No payload is transmitted.
            probe.connect(("192.0.2.1", 9))
            addresses.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        addresses += [x[4][0] for x in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    return list(dict.fromkeys(a for a in addresses if not ipaddress.ip_address(a).is_loopback))


def for_screen(row):
    state = {"complete": "saved", "interrupted": "interrupted", "recording": "recording"}[row["status"]]
    return {
        "id": row["id"], "started_at": row["started_at"], "sent_at": row.get("sent_at"),
        "finished_at": row.get("finished_at"), "duration": row["frames"] / row["sample_rate"],
        "sample_rate": row["sample_rate"], "channels": row["channels"], "bits": 16,
        "peaks": row["waveform"], "state": state, "transcript": row.get("transcript"),
        "original_transcript": row.get("original_transcript", row.get("machine_transcript") or row.get("transcript")),
        "machine_transcript": row.get("machine_transcript"), "asr_engine": row.get("asr_engine"),
        "partial_transcript": row.get("partial_transcript", ""),
        "asr_status": row.get("asr_status", "ready" if row.get("transcript") else "idle"),
        "asr_error": row.get("asr_error", ""),
        "transcript_edited": bool(row.get("transcript_edited", False)),
        "transcript_revision": row.get("transcript_revision", 0),
        "url": "/audio/" + row["id"] if state != "recording" else None,
    }


class Inbox:
    def __init__(self, data_dir, host, port):
        self.store = VoiceStore(data_dir)
        self.rows = [for_screen(x) for x in self.store.list_recordings()]
        self.index = {row["id"]: row for row in self.rows}
        for row in self.rows:
            if row["asr_status"] in ("listening", "preview", "deferred", "transcribing"):
                row.update(asr_status="error", asr_error="上次转写未完成，可重新识别。")
        self.instance = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.event_revision = 0
        self.history_revision = 0
        self.closed = False
        self.transcript_lock = threading.Lock()
        self.word_lock = threading.Lock()
        self.words = None
        self.auto_words_waiting = set()
        self.auto_words = queue.Queue(maxsize=12)
        self.word_stop = threading.Event()
        self.active = None
        self.active_text = {}
        self.asr_started = False
        self.live_delivery_failed = False
        self.status = "waiting"
        self.error = ""
        self.device = ""
        self.addresses = interface_addresses(host)
        self.asr = AsrService(self.on_transcript, self.store.directory)
        self.receiver = PcmReceiver(self.begin, self.samples, self.end, self.connection, host=host, port=port)
        self.word_thread = threading.Thread(target=self.run_auto_words, name="voice-word-queue", daemon=True)
        self.word_thread.start()

    def notify(self, history=False):
        # Caller holds self.lock. Keep high-frequency waveform writes off the event stream.
        self.event_revision += 1
        if history:
            self.history_revision += 1
        self.changed.notify_all()

    def begin(self, info):
        with self.lock:
            self.device = "iPhone · " + info.peer_ip
            self.active = self.store.begin(sample_rate=info.sample_rate, channels=info.channels,
                                           started_at=info.started_at, sent_at=info.sent_at, clip_id=info.clip_id)
            self.active_text = {"asr_status": "listening"}
            self.asr_started = False
            self.live_delivery_failed = False
            self.error = ""
            self.notify()
        try:
            self.asr_started = self.asr.begin(info.clip_id, info.sample_rate, info.channels) is not False
        except Exception:
            logging.exception("Could not start live transcription for %s", info.clip_id)
        if not self.asr_started:
            self.live_delivery_failed = True
            self.on_transcript(info.clip_id, "deferred", "", False)

    def samples(self, info, data):
        with self.lock:
            active = self.active
        if active is not None and active.id == info.clip_id:
            active.write(data)
            if not self.live_delivery_failed:
                try:
                    self.asr.samples(active.id, data)
                except Exception:
                    logging.exception("Live transcription deferred for %s", active.id)
                    self.live_delivery_failed = True
                    self.on_transcript(active.id, "deferred", "", False)

    def end(self, info, reason):
        with self.lock:
            if self.active is None or self.active.id != info.clip_id:
                return
            active, self.active = self.active, None
            fields, self.active_text = self.active_text, {}
            fields["asr_status"] = "transcribing"
            completed = active.finish(interrupted=reason not in ("muted", "format_changed"), transcription=fields)
            if completed:
                row = for_screen(completed)
                self.rows.insert(0, row)
                self.index[active.id] = row
                self.auto_words_waiting.add(active.id)
            self.notify(history=bool(completed))
        try:
            path = self.store.audio_path(active.id) if completed else None
            if self.asr_started:
                accepted = self.asr.end(active.id, path)
            else:
                accepted = self.asr.retry(active.id, path) if path else False
            if path and accepted is False:
                self.on_transcript(active.id, "error", "转写队列暂无法接收任务，录音已保存，可重新识别。", False)
        except Exception:
            logging.exception("Could not queue final transcription for %s", active.id)
            self.on_transcript(active.id, "error", "无法启动整段转写，可重新识别。", False)

    def connection(self, message):
        with self.lock:
            if message.startswith("error:"):
                self.error = message.partition(":")[2].strip()
            elif message in ("waiting", "connected"):
                self.status = message
                if message == "connected":
                    self.error = ""
                else:
                    self.device = ""
            self.notify()

    def on_transcript(self, clip_id, status, text, final, engine=None):
        if status == "done" and final:
            changes = {"asr_status": "ready", "asr_error": "", "partial_transcript": "",
                       "transcript": text, "machine_transcript": text}
            if engine:
                changes["asr_engine"] = engine
        elif status in ("error", "unavailable"):
            changes = {"asr_status": status, "asr_error": text}
        elif status == "partial":
            changes = {"asr_status": "preview", "partial_transcript": text}
        elif status == "deferred":
            changes = {"asr_status": "deferred"}
            if text:
                changes["partial_transcript"] = text
        elif status in ("queued", "processing", "listening"):
            changes = {"asr_status": "listening" if status == "listening" else "transcribing", "asr_error": ""}
            if text and status != "listening":
                changes["partial_transcript"] = text
        else:
            return
        with self.transcript_lock:
            with self.lock:
                if self.active is not None and self.active.id == clip_id:
                    self.active_text.update(changes)
                    self.notify()
                    return
                row = self.index.get(clip_id)
                if row is None:
                    return
                # Live callbacks already queued on the phone's release cannot re-open a sealed clip.
                if status in ("partial", "listening", "deferred"):
                    return
                if row["transcript_edited"]:
                    changes.pop("transcript", None)
                if final and status == "done":
                    original = row.get("original_transcript")
                    changes["original_transcript"] = text if original is None else original
                if "transcript" in changes and row["transcript"] != changes["transcript"]:
                    changes["transcript_revision"] = row["transcript_revision"] + 1
                auto_review = clip_id in self.auto_words_waiting and final and status == "done"
                if auto_review or status in ("error", "unavailable"):
                    self.auto_words_waiting.discard(clip_id)
                if all(row.get(k) == v for k, v in changes.items()):
                    return
            durable = final or status in ("error", "unavailable")
            try:
                self.publish_transcription(row, changes, durable)
                if auto_review and row["transcript"] and not row["transcript_edited"]:
                    try:
                        self.auto_words.put_nowait((clip_id, row["transcript_revision"]))
                    except queue.Full:
                        logging.warning("Word analysis queue is full; clip %s remains available on demand", clip_id)
            except OSError:
                logging.exception("Could not save transcription for %s", clip_id)
                self.publish_transcription(row, {"asr_status": "error", "asr_error": "转写结果未能写入磁盘，可重试。"}, False)

    def publish_transcription(self, row, changes, durable):
        # Transcript writers are serialized, independent of the microphone receiver's lock.
        if durable:
            self.store.update_transcription(row["id"], changes)
        if "transcript_revision" in changes and row["transcript"] is not None:
            with self.word_lock:
                if self.words is not None:
                    try:
                        self.words.invalidate(row["id"])
                    except Exception:
                        # The saved revision and text hash still reject old cached results.
                        logging.exception("Could not discard cached word analysis for %s", row["id"])
                with self.lock:
                    row.update(changes)
                    self.notify(history=True)
            return
        with self.lock:
            row.update(changes)
            self.notify(history=True)

    def saved_row(self, clip_id):
        with self.lock:
            if self.active is not None and self.active.id == clip_id:
                raise ApiError(409, "请先结束这条录音。")
            row = self.index.get(clip_id)
        if row is None:
            raise ApiError(404, "未找到这条录音。")
        return row

    def retry(self, clip_id):
        with self.transcript_lock:
            row = self.saved_row(clip_id)
            if row["asr_status"] == "transcribing":
                raise ApiError(409, "这条录音正在转写。")
            path = self.store.audio_path(clip_id)
            if path is None:
                raise ApiError(404, "未找到原始 WAV 文件。")
            self.publish_transcription(row, {"asr_status": "transcribing", "asr_error": ""}, False)
        # Reserve the job first, then call the engine without either inbox lock.
        try:
            accepted = self.asr.retry(clip_id, path)
        except Exception:
            logging.exception("Could not retry transcription for %s", clip_id)
            accepted = False
        if not accepted:
            message = "转写队列暂时无法接收请求，请稍后重试。"
            self.on_transcript(clip_id, "error", message, False)
            raise ApiError(503, message)
        return {"ok": True, "id": clip_id}

    def edit(self, clip_id, text, revision):
        with self.transcript_lock:
            row = self.saved_row(clip_id)
            if revision is not None and revision != row["transcript_revision"]:
                raise ApiError(409, "文字已更新，请核对后再保存。")
            return self.store_edit(row, text)

    def store_edit(self, row, text):
        new_revision = row["transcript_revision"] + 1
        changes = {"transcript": text, "transcript_edited": True, "asr_error": "",
                   "original_transcript": row["original_transcript"],
                   "asr_status": "transcribing" if row["asr_status"] == "transcribing" else "ready",
                   "transcript_revision": new_revision}
        self.publish_transcription(row, changes, True)
        return {"ok": True, "id": row["id"], "transcript_revision": new_revision, "text": text}

    def on_word_update(self, clip_id, revision):
        with self.lock:
            row = self.index.get(clip_id)
            if not self.closed and row is not None and row["transcript_revision"] == revision:
                self.notify()

    def word_service(self):
        # Called under word_lock. Optional NLP dependencies never gate recording startup.
        if self.closed:
            raise ApiError(503, "收件箱正在关闭。")
        if self.words is None:
            try:
                from word_tools import WordTools
                self.words = WordTools(self.store.directory, self.on_word_update)
            except (ImportError, OSError, RuntimeError) as exc:
                logging.exception("Word analysis could not be initialized")
                raise ApiError(503, "本机文字校对服务暂不可用。") from exc
        return self.words

    def word_row(self, clip_id, revision):
        row = self.saved_row(clip_id)
        if type(revision) is not int or revision < 0:
            raise ApiError(400, "需要有效的稿件版本。")
        if revision != row["transcript_revision"]:
            raise ApiError(409, "文字已更新，请重新打开最新稿件。")
        if not row.get("transcript"):
            raise ApiError(409, "请等整段转写完成后再校对。")
        return row

    def word_analysis(self, clip_id, revision, start=False, correct=False, force=False):
        with self.word_lock:
            row = self.word_row(clip_id, revision)
            service = self.word_service()
            text = row["transcript"]
            settings = self.asr.settings()
            options = {"hotwords": settings.get("hotwords", ()), "context": settings.get("context", "")}
            if not start:
                return service.get(clip_id, revision, text, **options) or {
                    "id": clip_id, "revision": revision, "status": "idle", "text": text,
                    "words": [], "suggestions": [], "alignment_status": "idle", "correction_status": "idle"}
            path = self.store.audio_path(clip_id)
            try:
                return service.request(clip_id, revision, text, path, correct=correct, force=force, **options)
            except RuntimeError as exc:
                raise ApiError(503, "校对服务繁忙，请稍后重试。") from exc

    def word_edit(self, clip_id, revision, start, end, expected, replacement):
        with self.transcript_lock:
            row = self.word_row(clip_id, revision)
            text = row["transcript"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ApiError(400, "词语位置无效。")
            if not isinstance(expected, str) or not isinstance(replacement, str):
                raise ApiError(400, "请提交原词和修改后的文字。")
            replacement.encode("utf-8")
            if text[start:end] != expected:
                raise ApiError(409, "所选原词已变化，请重新选择。")
            if expected == replacement:
                return {"ok": True, "id": clip_id, "transcript_revision": revision, "text": text}
            with self.word_lock:
                service = self.word_service()
                result = service.edit(clip_id, revision, text, start, end, replacement, expected=expected)
            return self.store_edit(row, result)

    def run_auto_words(self):
        while True:
            job = self.auto_words.get()
            if job is None or self.closed:
                return
            clip_id, revision = job
            while not self.closed:
                try:
                    self.word_analysis(clip_id, revision, start=True, correct=True)
                except ApiError as exc:
                    if exc.status == 503 and self.words is not None and isinstance(exc.__cause__, RuntimeError):
                        # The analysis worker's bounded queue is full. Keep this item
                        # without delaying new audio or the ASR event dispatcher.
                        if self.word_stop.wait(2):
                            return
                        continue
                    if exc.status != 409:
                        logging.warning("Automatic word analysis deferred for %s: %s", clip_id, exc)
                except Exception:
                    logging.exception("Automatic word analysis failed for %s", clip_id)
                break

    def configure(self, data):
        settings = self.asr.configure(**data)
        with self.lock:
            self.notify()
        return {"ok": True, "asr_settings": settings}

    def close(self):
        with self.lock:
            self.closed = True
            self.notify()
        self.asr.close()
        self.word_stop.set()
        try:
            self.auto_words.put_nowait(None)
        except queue.Full:
            pass  # The dispatcher sees closed as soon as it drains its next item.
        with self.word_lock:
            if self.words is not None:
                self.words.close()

    def snapshot(self, previous_history=None):
        settings = self.asr.settings()
        with self.lock:
            history = f"{self.instance}-{self.history_revision}"
            same_history = previous_history == history
            rows = [] if same_history else [row.copy() for row in self.rows]
            if self.active is not None:
                rows.insert(0, {**for_screen(self.active.snapshot()), **self.active_text})
            return {"status": "error" if self.error else "recording" if self.active else self.status,
                    "error": self.error, "device": self.device, "addresses": self.addresses,
                    "port": self.receiver.bound_port, "clips": rows, "data_dir": str(self.store.directory),
                    "history_revision": history, "history_unchanged": same_history,
                    "asr_settings": settings}


def interval(header, size):
    if not header:
        return 0, size - 1
    m = BYTE_RANGE.fullmatch(header.strip())
    if not m or not any(m.groups()) or size == 0:
        raise ValueError
    start, end = m.groups()
    if not start:
        count = int(end)
        if not count:
            raise ValueError
        return max(0, size - count), size - 1
    left = int(start)
    right = min(int(end), size - 1) if end else size - 1
    if left > right:
        raise ValueError
    return left, right


class WebServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, port, inbox):
        self.inbox = inbox
        self.page_path = Path(__file__).resolve().with_name("inbox.html")
        super().__init__((BROWSER, port), PageHandler)


class PageHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_HEAD(self):
        self.route(False)

    def do_GET(self):
        self.route(True)

    def local_host(self):
        port = self.server.server_port
        return self.headers.get("Host", "").lower() in (f"{BROWSER}:{port}", f"localhost:{port}")

    def do_POST(self):
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if (not self.local_host() or (origin and origin.lower() != "http://" + host)
                or self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site"):
            self.send_error(403)
            return
        try:
            path = urlsplit(self.path).path
            if path not in ("/api/transcribe", "/api/transcript", "/api/asr-settings", "/api/words", "/api/word-edit"):
                raise ApiError(404, "未找到这个操作。")
            data = self.read_object()
            inbox = self.server.inbox
            if path == "/api/asr-settings":
                if not data or set(data) - {"hotwords", "final_enabled", "final_engine", "context"}:
                    raise ApiError(400, "设置参数无效。")
                if "context" in data:
                    context = data["context"]
                    if not isinstance(context, str) or len(context) > 500:
                        raise ApiError(400, "口述背景最多可填写 500 个字。")
                    context.encode("utf-8")
                hotwords = data.get("hotwords", "")
                if not (isinstance(hotwords, str) or
                        isinstance(hotwords, list) and all(isinstance(w, str) for w in hotwords)):
                    raise ApiError(400, "专用词须为文字或文字列表。")
                for word in ([hotwords] if isinstance(hotwords, str) else hotwords):
                    word.encode("utf-8")
                if "final_enabled" in data and not isinstance(data["final_enabled"], bool):
                    raise ApiError(400, "复核开关须为布尔值。")
                if "final_engine" in data and data["final_engine"] not in ("auto", "qwen", "whisper", "stream"):
                    raise ApiError(400, "不支持所选的转写引擎。")
                payload = inbox.configure(data)
            else:
                clip_id = data.get("id")
                if not isinstance(clip_id, str) or not CLIP_ID.fullmatch(clip_id):
                    raise ApiError(400, "录音编号无效。")
                if path == "/api/transcribe":
                    payload = inbox.retry(clip_id)
                elif path == "/api/words":
                    if set(data) - {"id", "revision", "correct", "force"}:
                        raise ApiError(400, "词语分析参数无效。")
                    correct, force = data.get("correct", False), data.get("force", False)
                    if type(correct) is not bool or type(force) is not bool:
                        raise ApiError(400, "校对选项须为布尔值。")
                    payload = inbox.word_analysis(clip_id, data.get("revision"), start=True,
                                                  correct=correct, force=force)
                elif path == "/api/word-edit":
                    payload = inbox.word_edit(clip_id, data.get("revision"), data.get("start_char"),
                                              data.get("end_char"), data.get("expected"), data.get("replacement"))
                else:
                    text, revision = data.get("text"), data.get("revision")
                    if not isinstance(text, str) or (revision is not None and type(revision) is not int):
                        raise ApiError(400, "文字或版本号无效。")
                    text.encode("utf-8")  # Reject unpaired surrogates before touching a saved document.
                    payload = inbox.edit(clip_id, text, revision)
            self.json_response(payload)
        except ApiError as exc:
            self.json_response({"ok": False, "error": str(exc)}, status=exc.status)
        except (UnicodeError, ValueError):
            self.json_response({"ok": False, "error": "请求内容或设置参数无效。"}, status=400)
        except OSError as exc:
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                logging.exception("Local request failed")
                self.json_response({"ok": False, "error": "文件未能读写，请检查保存目录后重试。"}, status=500)

    def read_object(self):
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "请使用 JSON 格式。")
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            raise ApiError(411, "缺少有效的请求长度。")
        length = int(self.headers["Content-Length"])
        if length < 0 or length > MAX_BODY:
            raise ApiError(413, "请求内容过长。")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ApiError(400, "需要一个 JSON 对象。")
        return data

    def route(self, send_body):
        if not self.local_host():
            self.send_error(403)
            return
        try:
            target = urlsplit(self.path)
            path = target.path
            if path == "/":
                self.respond("text/html; charset=utf-8", self.server.page_path.read_bytes(), send_body)
            elif path in WEB_SCRIPTS:
                asset = self.server.page_path.with_name(WEB_SCRIPTS[path])
                if not asset.is_file():
                    self.send_error(404)
                    return
                self.respond("text/javascript; charset=utf-8", asset.read_bytes(), send_body)
            elif path == "/api/state":
                previous = parse_qs(target.query).get("history", [None])[0]
                state = self.server.inbox.snapshot(previous)
                self.json_response(state, send_body)
            elif path == "/api/events":
                self.events(send_body)
            elif path == "/api/asr-settings":
                self.json_response(self.server.inbox.asr.settings(), send_body)
            elif path == "/api/words":
                query = parse_qs(target.query, keep_blank_values=True)
                ids, revisions = query.get("id", []), query.get("revision", [])
                if (len(ids) != 1 or not CLIP_ID.fullmatch(ids[0]) or len(revisions) != 1
                        or not re.fullmatch(r"[0-9]{1,18}", revisions[0])):
                    raise ApiError(400, "请提供有效的录音编号和稿件版本。")
                payload = self.server.inbox.word_analysis(ids[0], int(revisions[0]))
                self.json_response(payload, send_body)
            elif match := AUDIO_ROUTE.fullmatch(path):
                self.audio(match.group(1), send_body)
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)
        except ApiError as exc:
            self.json_response({"ok": False, "error": str(exc)}, send_body, status=exc.status)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def events(self, send_body):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not send_body:
            return
        inbox = self.server.inbox
        previous = -1
        while True:
            with inbox.changed:
                inbox.changed.wait_for(lambda: inbox.closed or inbox.event_revision != previous, 12)
                if inbox.closed:
                    return
                current = inbox.event_revision
            chunk = f"data: {current}\n\n".encode("ascii") if current != previous else b": keepalive\n\n"
            self.wfile.write(chunk)
            self.wfile.flush()
            previous = current

    def json_response(self, payload, send_body=True, status=200):
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.respond("application/json; charset=utf-8", body, send_body, status)

    def respond(self, media_type, body, send_body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def audio(self, clip_id, send_body):
        path = self.server.inbox.store.audio_path(clip_id)
        if path is None:
            self.send_error(404)
            return
        try:
            source = path.open("rb")
        except FileNotFoundError:
            self.send_error(404)
            return
        with source:
            size = os.fstat(source.fileno()).st_size
            requested = self.headers.get("Range")
            try:
                left, right = interval(requested, size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", "bytes */" + str(size))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private")
            self.send_header("Content-Length", str(right - left + 1))
            if requested:
                self.send_header("Content-Range", f"bytes {left}-{right}/{size}")
            self.end_headers()
            if send_body:
                source.seek(left)
                remaining = right - left + 1
                while remaining:
                    chunk = source.read(min(remaining, 64 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)


def main():
    p = argparse.ArgumentParser(description="Local voice inbox for iPhone PCM recordings.")
    portable_folder = Path(__file__).resolve().with_name("Recordings")
    default_folder = portable_folder if portable_folder.is_dir() else Path.home() / "Music" / "VoiceInbox"
    p.add_argument("--data-dir", type=Path, default=default_folder)
    p.add_argument("--host", default="0.0.0.0", help="LAN IPv4 address for iPhone audio")
    p.add_argument("--port", type=int, default=8554, help="MicYou TCP port (UDP uses the next port)")
    p.add_argument("--http-port", type=int, default=8765, help="Local browser UI port")
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s")
    inbox = Inbox(args.data_dir, args.host, args.port)
    with WebServer(args.http_port, inbox) as web:
        inbox.receiver.start()
        try:
            link = f"http://{BROWSER}:{web.server_port}/"
            print("Voice Inbox:", link, flush=True)
            print("Audio folder:", str(inbox.store.directory), flush=True)
            print("iPhone TCP:", ", ".join(f"{a}:{inbox.receiver.bound_port}" for a in inbox.addresses), flush=True)
            if not args.no_browser:
                webbrowser.open(link)
            web.serve_forever(poll_interval=.15)
        finally:
            try:
                inbox.receiver.stop()
            finally:
                inbox.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as exc:
        print("Could not start Voice Inbox:", exc, file=sys.stderr)
        sys.exit(1)
