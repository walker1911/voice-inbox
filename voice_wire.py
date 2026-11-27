"""Receive MicYou 2.x PCM16 over TCP, or UDP paired with a TCP control channel.

The independent wire implementation follows MicYou's published protocol and
protobuf schema (github.com/MicYou-Dev/MicYou-iOS, docs/PROTOCOL.md and
Packages/MicYouProtocol/Proto/network.proto). This module has no third-party
dependencies. Enter the computer's IPv4 address manually on the phone.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import select
import socket
import struct
import threading
import time
import uuid


_LOGGER = logging.getLogger(__name__)
_HEADER = struct.Struct(">4sI")
_MAGIC = b"MicY"
_UDP_MAGIC = b"MicU"
_MAX_DATAGRAM = 1472
_REORDER_SECONDS = 0.09
_REORDER_PACKETS = 48
_MAX_FRAME = 1024 * 1024


class ProtocolError(ValueError):
    """A peer sent a malformed or unsupported wire message."""


@dataclass(frozen=True)
class ClipInfo:
    clip_id: str
    session_id: int
    peer_ip: str
    sample_rate: int
    channels: int
    sample_width: int
    started_at: datetime
    sent_at: datetime | None = None


def _read_uint(buf, offset):
    number = 0
    for shift in range(0, 70, 7):
        if offset >= len(buf):
            break
        byte = buf[offset]
        offset += 1
        if shift == 63 and byte > 1:
            break
        number |= (byte & 127) << shift
        if byte < 128:
            return number, offset
    raise ProtocolError("无效的 protobuf 整数")


def _message(buf):
    """Decode the wire types used by proto3. Unknown fields may be skipped."""
    result = {}
    offset = 0
    count = 0
    while offset < len(buf):
        count += 1
        key, offset = _read_uint(buf, offset)
        field, wire = divmod(key, 8)
        if not 1 <= field < 2**29 or count > 128:
            raise ProtocolError("无效的 protobuf 消息")
        if wire == 0:
            result[field], offset = _read_uint(buf, offset)
            continue
        if wire == 2:
            size, offset = _read_uint(buf, offset)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
        else:
            raise ProtocolError("不支持的 protobuf 编码")
        end = offset + size
        if end > len(buf):
            raise ProtocolError("protobuf 消息长度不完整")
        result[field] = buf[offset:end]
        offset = end
    return result


def _uint(message, field, default=0):
    value = message.get(field, default)
    if not isinstance(value, int):
        raise ProtocolError("数字字段类型不正确")
    return value


def _bytes(message, field):
    value = message.get(field, b"")
    if not isinstance(value, bytes):
        raise ProtocolError("字节字段类型不正确")
    return value


def _ping_frame():
    timestamp = time.time_ns() // 1_000_000
    encoded = bytearray([8])  # PingMessage.timestamp
    while timestamp >= 128:
        encoded.append((timestamp & 127) | 128)
        timestamp >>= 7
    encoded.append(timestamp)
    payload = bytes([42, len(encoded)]) + encoded  # MessageWrapper.ping
    return _HEADER.pack(_MAGIC, len(payload)) + payload


class _Peer:
    def __init__(self, receiver, address):
        self.receiver = receiver
        self.address = address
        self.session = None
        # The initial mute frame follows connect. UDP may arrive ahead of it.
        self.muted = None
        self.clip = None
        self.wait_audio_since = None
        self.next_seq = 0
        self.queued = {}
        self.gap_since = None
        self.latest_timestamp = 0
        self.last_sample_at = None
        self.resume_timestamp = 0
        self.format_notice = False

    def finish_clip(self, reason):
        clip, self.clip = self.clip, None
        if clip is not None:
            self.receiver.on_end(clip, reason)

    def receive(self, body, drain_audio=None):
        msg = _message(body)
        if self.session is None:
            if 2 not in msg:
                raise ProtocolError("首次消息缺少连接信息")
            hello = _message(_bytes(msg, 2))
            self.session = _uint(hello, 1)
            if self.session == 0:
                raise ProtocolError("连接缺少 MicYou 2.x 会话编号")
            self.receiver._status("connected")
            return
        if 2 in msg:
            raise ProtocolError("会话内重复连接")
        if 3 in msg:
            muted = bool(_uint(_message(_bytes(msg, 3)), 1))
            if muted and self.muted is not True:
                # UDP and TCP have independent queues. Preserve the final audio
                # already waiting when a push-to-talk release arrives over TCP.
                if self.muted is False and drain_audio is not None:
                    drain_audio()
                self.flush_udp(force=True)
                self.wait_audio_since = None
                self.finish_clip("muted")
            elif not muted and self.muted is not False:
                # Timestamps and sequence numbers survive mute toggles on iOS.
                # Discard delayed UDP from the preceding take on resumption.
                if self.muted is True and self.last_sample_at is not None:
                    elapsed_ms = int(1000 * (time.monotonic() - self.last_sample_at))
                    self.resume_timestamp = self.latest_timestamp + elapsed_ms - 30
                self.wait_audio_since = time.monotonic()
            self.muted = muted
        if 1 in msg and self.muted is False:
            self.receive_audio(_message(_bytes(msg, 1)))

    def receive_datagram(self, datagram, address):
        if self.session is None or address[0] != self.address:
            return False
        if not _HEADER.size < len(datagram) <= _MAX_DATAGRAM:
            return False
        magic, length = _HEADER.unpack_from(datagram)
        if magic != _UDP_MAGIC or length != len(datagram) - _HEADER.size:
            return False
        try:
            wrapper = _message(datagram[_HEADER.size:])
            if 1 not in wrapper:
                return False
            ordered = _message(_bytes(wrapper, 1))
            if _uint(ordered, 6) != self.session or _bytes(ordered, 4):
                return False
            sequence = _uint(ordered, 1) & 0xffffffff
            # Map the signed 32-bit iOS counter onto a monotonically growing index.
            offset = (sequence - self.next_seq) & 0xffffffff
            if offset >= 0x80000000:
                return False
            index = self.next_seq + offset
            if self.muted is not False:
                self.next_seq = index + 1
                return False
            timestamp = _uint(ordered, 3)
            if timestamp and timestamp < self.resume_timestamp:
                return False
            audio = self.parse_audio(ordered)
        except ProtocolError:
            # A bad/unrelated datagram must never close the active TCP session.
            return False
        if audio is None or index in self.queued:
            return False
        self.queued[index] = audio
        self.flush_udp()
        return True

    def flush_udp(self, force=False):
        now = time.monotonic()
        while self.queued:
            if self.next_seq not in self.queued:
                if self.gap_since is None:
                    self.gap_since = now
                if not force and len(self.queued) < _REORDER_PACKETS and now - self.gap_since < _REORDER_SECONDS:
                    return
                # Missing frames are skipped. Never insert an unbounded span of silence.
                self.next_seq = min(self.queued)
            audio = self.queued.pop(self.next_seq)
            self.next_seq += 1
            self.gap_since = None
            self.write_audio(*audio)

    def parse_audio(self, ordered):
        if _uint(ordered, 6) != self.session:
            raise ProtocolError("音频与当前会话编号不符")
        if ordered.get(4):
            return  # FEC parity is never playable PCM.
        packet = _message(_bytes(ordered, 2))
        if _uint(packet, 5) != 0 or _uint(packet, 4) != 2:
            self.wait_audio_since = None
            if not self.format_notice:
                self.receiver._status("error: 已收到音频，请在手机端选择 16 位 PCM 编码，然后重新连接")
                self.format_notice = True
            return
        rate, channels = _uint(packet, 2), _uint(packet, 3)
        if rate not in (16000, 44100, 48000) or channels not in (1, 2):
            raise ProtocolError("请选择 16、44.1 或 48 kHz 的单声道或双声道音频")
        data = _bytes(packet, 1)
        if len(data) > 65536 or len(data) % (2 * channels):
            raise ProtocolError("PCM 数据未按采样帧对齐，或长度超出范围")
        if not data:
            return
        return rate, channels, _uint(ordered, 3), data

    def receive_audio(self, ordered):
        audio = self.parse_audio(ordered)
        if audio is not None:
            self.write_audio(*audio)

    def write_audio(self, rate, channels, stamp_ms, data):
        if stamp_ms and stamp_ms >= self.latest_timestamp:
            self.latest_timestamp = stamp_ms
            self.last_sample_at = time.monotonic()
        self.wait_audio_since = None
        if self.clip and (self.clip.sample_rate, self.clip.channels) != (rate, channels):
            self.finish_clip("format_changed")
        if self.clip is None:
            sid = self.session
            if sid >= 1 << 63:
                sid -= 1 << 64
            started_at = datetime.now().astimezone()
            sent_at = None
            # Leave missing/implausible device clocks unknown. One day's
            # forward skew tolerates a mis-set phone, but not a wrong epoch.
            if 946684800000 <= stamp_ms <= (started_at.timestamp() + 86400) * 1000:
                sent_at = datetime.fromtimestamp(stamp_ms / 1000, timezone.utc)
            self.clip = ClipInfo(uuid.uuid4().hex, sid, self.address, rate, channels,
                                 2, started_at, sent_at)
            self.receiver.on_begin(self.clip)
        self.receiver.on_pcm(self.clip, data)


class PcmReceiver:
    """TCP/UDP PCM receiver. All callbacks run serially on the receiver thread.

    on_begin(ClipInfo), on_pcm(ClipInfo, bytes), on_end(ClipInfo, reason),
    on_status(text). A clip starts on its first nonempty audio packet. Mute,
    disconnect, stop and format changes seal the clip. Quiet samples received
    while unmuted are intentional audio, e.g. pauses in continuous dictation.
    """

    def __init__(self, on_begin, on_pcm, on_end, on_status=None,
                 host="0.0.0.0", port=8554):
        self.on_begin = on_begin
        self.on_pcm = on_pcm
        self.on_end = on_end
        self.on_status = on_status
        self.host = host
        self.port = port
        self.bound_port = None
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()

    def _status(self, message):
        if self.on_status is not None:
            try:
                self.on_status(message)
            except Exception:
                _LOGGER.exception("Status callback failed")

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if self._stop.is_set():
                    raise RuntimeError("接收器正在停止")
                return
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            datagrams = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    datagrams.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((self.host, self.port))
                port = listener.getsockname()[1]
                if port == 65535:
                    raise ValueError("TCP 端口须小于 65535，以便使用相邻的 UDP 端口")
                datagrams.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
                datagrams.bind((self.host, port + 1))
                datagrams.setblocking(False)
                listener.listen(2)
                listener.settimeout(0.2)
                self.bound_port = port
                self._stop.clear()
                self._thread = threading.Thread(target=self._run, args=(listener, datagrams),
                                                name="MicYou-PCM", daemon=True)
                self._thread.start()
            except BaseException:
                listener.close()
                datagrams.close()
                self.bound_port = None
                raise

    def stop(self):
        with self._lock:
            self._stop.set()
            worker = self._thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2)
            if worker.is_alive():
                raise RuntimeError("接收线程仍在结束保存，请稍后重试")

    def _run(self, listener, datagrams):
        with listener, datagrams:
            self._status("waiting")
            while not self._stop.is_set():
                try:
                    conn, address = listener.accept()
                except socket.timeout:
                    continue
                except OSError as exc:
                    self._status(f"error: 监听中断：{exc}")
                    return
                peer = _Peer(self, address[0])
                reason = "disconnected"
                with conn:
                    try:
                        self._stream(conn, datagrams, peer)
                    except ProtocolError as exc:
                        reason = "network_error"
                        self._status(f"error: 手机数据未被接受：{exc}")
                    except OSError as exc:
                        reason = "network_error"
                        self._status(f"error: 网络连接结束：{exc}")
                    except Exception as exc:
                        reason = "network_error"
                        self._status(f"error: 接收或保存失败：{exc}")
                    finally:
                        if self._stop.is_set():
                            reason = "stopped"
                        try:
                            try:
                                peer.flush_udp(force=True)
                            finally:
                                peer.finish_clip(reason)
                        except Exception as exc:
                            self._status(f"error: 录音收尾失败：{exc}")
                        if not self._stop.is_set():
                            self._status("waiting")

    def _stream(self, conn, datagrams, peer):
        conn.settimeout(0.4)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        pending = bytearray()
        phase = "hello"
        deadline = time.monotonic() + 5
        last_frame = time.monotonic()
        next_ping = last_frame

        def drain_audio():
            nonlocal last_frame
            # Rate limit each pass so TCP controls and pings remain responsive.
            for _ in range(64):
                try:
                    block, address = datagrams.recvfrom(65535)
                except BlockingIOError:
                    return
                if peer.receive_datagram(block, address):
                    last_frame = time.monotonic()

        while not self._stop.is_set():
            now = time.monotonic()
            if phase != "stream" and now >= deadline:
                raise ProtocolError("手机握手超时")
            if phase == "stream":
                peer.flush_udp()
                if now - last_frame >= 10:
                    raise TimeoutError("手机连接超时")
                if now >= next_ping:
                    conn.sendall(_ping_frame())
                    next_ping = now + 0.5
                if peer.wait_audio_since is not None and now - peer.wait_audio_since > 4:
                    self._status("error: 尚未收到音频。请检查手机已取消静音并选择 16 位 PCM，或试用「仅 TCP」")
                    peer.wait_audio_since = None
            ready, _, _ = select.select([conn, datagrams], [], [], 0.06)
            # Process any ready TCP controls before UDP, especially initial mute.
            if conn not in ready:
                if datagrams in ready:
                    drain_audio()
                continue
            block = conn.recv(64 * 1024)
            if not block:
                drain_audio()
                return
            pending.extend(block)
            if phase == "hello":
                if len(pending) < 12:
                    continue
                if pending[:12] != b"MicYouCheck1":
                    raise ProtocolError("未收到 MicYou 握手")
                del pending[:12]
                conn.sendall(b"MicYouCheck2")
                phase = "connect"
                deadline = time.monotonic() + 10

            consumed = 0
            while len(pending) - consumed >= _HEADER.size:
                magic, length = _HEADER.unpack_from(pending, consumed)
                if magic != _MAGIC or not 0 < length <= _MAX_FRAME:
                    raise ProtocolError("MicYou TCP 帧头无效")
                start = consumed + _HEADER.size
                end = start + length
                if end > len(pending):
                    break
                peer.receive(bytes(pending[start:end]), drain_audio)
                phase = "stream"
                last_frame = time.monotonic()
                consumed = end
            if consumed:
                del pending[:consumed]
            if datagrams in ready:
                drain_audio()
