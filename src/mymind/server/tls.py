"""Self-signed TLS certificate for the server. Clients pin it at pairing time."""

from __future__ import annotations

import contextlib
import datetime as dt
import ipaddress
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from ..config import tls_files


def _local_names() -> tuple[list[str], list[str]]:
    host = socket.gethostname()
    names = {"localhost", host, host.split(".")[0] + ".local"}
    ips = {"127.0.0.1"}
    try:
        for info in socket.getaddrinfo(host, None):
            ips.add(str(info[4][0]))
    except OSError:
        pass
    try:  # the address used for the default route (works without internet as long as a LAN exists)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(names), sorted(i for i in ips if not i.startswith("fe80"))


def ensure_cert(state_dir: Path) -> tuple[Path, Path]:
    cert_path, key_path = tls_files(state_dir)
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    names, ips = _local_names()
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"MyMind server ({socket.gethostname()})")])
    sans: list[x509.GeneralName] = [x509.DNSName(n) for n in names]
    for ip in ips:
        with contextlib.suppress(ValueError):
            sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    key_path.chmod(0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
