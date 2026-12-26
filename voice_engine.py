"""Local speech-to-text (faster-whisper INT8 on CPU) and LAN HTTPS self-signed certificate helper."""

import datetime
import io
import ipaddress
import os
import socket
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

WHISPER_MODEL = os.environ.get("DND_WHISPER_MODEL", "small")
WHISPER_COMPUTE = os.environ.get("DND_WHISPER_COMPUTE", "int8")
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB (~20+ min Opus/AAC)


def _cpu_threads():
    cpus = os.cpu_count() or 4
    return min(12, max(2, cpus // 2))


class LocalWhisperTranscriber:
    def __init__(self, model_name=WHISPER_MODEL, compute_type=WHISPER_COMPUTE):
        self.model_name = model_name
        self.compute_type = compute_type
        self._lock = threading.Lock()
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=_cpu_threads(),
            )
            print(
                f"[voice] faster-whisper ready: {self.model_name} ({self.compute_type}, "
                f"{_cpu_threads()} threads) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            return self._model

    def transcribe_bytes(self, audio_bytes, language="it", initial_prompt=""):
        if not audio_bytes:
            raise ValueError("Empty audio recording.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise ValueError("Audio file is too large (max 25 MB).")
        model = self.load()
        lang_arg = language if language in ("it", "en") else None
        t0 = time.perf_counter()
        with self._lock:
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language=lang_arg,
                initial_prompt=(initial_prompt or None),
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 450},
                beam_size=5,
                condition_on_previous_text=True,
            )
            parts = []
            for seg in segments:
                txt = (seg.text or "").strip()
                if txt:
                    parts.append(txt)
        text = " ".join(parts).strip()
        elapsed = time.perf_counter() - t0
        dur = float(getattr(info, "duration", 0.0) or 0.0)
        det_lang = getattr(info, "language", lang_arg or "it")
        print(
            f"[voice] transcribed {dur:.1f}s audio -> {len(text)} chars in {elapsed:.2f}s (lang={det_lang})",
            flush=True,
        )
        return {"text": text, "language": det_lang, "duration": round(dur, 1), "elapsed": round(elapsed, 2)}


TRANSCRIBER = LocalWhisperTranscriber()


def detect_lan_ips():
    """Return sorted list of local IPv4 addresses (always including 127.0.0.1)."""
    ips = {"127.0.0.1"}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        host = socket.gethostname()
        for info in socket.getaddrinfo(host, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("169.254."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips)


def ensure_self_signed_cert(ssl_dir):
    """Create or refresh a local self-signed TLS certificate covering localhost + all current LAN IPs."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    ssl_path = Path(ssl_dir)
    ssl_path.mkdir(parents=True, exist_ok=True)
    cert_file = ssl_path / "cert.pem"
    key_file = ssl_path / "key.pem"
    lan_ips = detect_lan_ips()

    if cert_file.is_file() and key_file.is_file():
        try:
            existing = x509.load_pem_x509_certificate(cert_file.read_bytes())
            now = datetime.datetime.now(datetime.timezone.utc)
            san = existing.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            cert_ips = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            if existing.not_valid_after_utc > now + datetime.timedelta(days=30) and set(lan_ips).issubset(cert_ips):
                return cert_file, key_file, lan_ips
        except Exception:
            pass

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Mordenkainen.ai Local LAN"),
    ])
    now = datetime.datetime.now(datetime.timezone.utc)
    san_entries = [x509.DNSName("localhost")]
    try:
        hostname = socket.gethostname()
        if hostname and hostname.lower() != "localhost":
            san_entries.append(x509.DNSName(hostname))
            san_entries.append(x509.DNSName(f"{hostname}.local"))
    except OSError:
        pass
    for ip_str in lan_ips:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=820))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    key_file.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"[https] generated local TLS cert for SANs: localhost, {', '.join(lan_ips)}", flush=True)
    return cert_file, key_file, lan_ips
