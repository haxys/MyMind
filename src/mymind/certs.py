"""Certificate fingerprints, shared by server and client.

Standard library only: clients don't install `cryptography`.
"""

from __future__ import annotations

import hashlib
import ssl


def fingerprint(cert_pem: str | bytes) -> str:
    """SHA-256 of the DER certificate, shown as groups of 4 hex digits (first 16 bytes)."""
    pem = cert_pem.decode() if isinstance(cert_pem, bytes) else cert_pem
    h = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest().upper()[:32]
    return " ".join(h[i : i + 4] for i in range(0, len(h), 4))
