"""API keys (per source, scoped), Ed25519 device signatures, replay protection.

Signing string (UTF-8):  "{METHOD}\n{PATH}\n{timestamp_ms}\n{nonce}\n{sha256_hex(raw request body)}"
Headers: X-RTR-Key, X-RTR-Device, X-RTR-Timestamp, X-RTR-Nonce, X-RTR-Signature (base64 of the 64-byte signature).
The body hash is taken over the bytes exactly as sent (before gzip decoding), so a proxy cannot re-encode it.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

KEY_PREFIX = "rtrk_"
SCOPES = {"ue", "file", "read", "admin", "analyst"}


def new_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    """API keys are 256-bit random tokens, so a plain SHA-256 is sufficient (no password stretching needed)."""
    return hashlib.sha256(key.encode()).hexdigest()


def keys_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a, b)


def signing_string(method: str, path: str, ts_ms: int | str, nonce: str, body: bytes) -> bytes:
    return f"{method.upper()}\n{path}\n{ts_ms}\n{nonce}\n{hashlib.sha256(body).hexdigest()}".encode()


def public_key_b64(priv: Ed25519PrivateKey) -> str:
    return base64.b64encode(priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()


def load_public_key(b64: str) -> Ed25519PublicKey:
    raw = base64.b64decode(b64, validate=True)
    if len(raw) != 32:
        raise ValueError("Ed25519 public key must be 32 raw bytes (base64)")
    return Ed25519PublicKey.from_public_bytes(raw)


def sign(priv: Ed25519PrivateKey, method: str, path: str, ts_ms: int, nonce: str, body: bytes) -> str:
    return base64.b64encode(priv.sign(signing_string(method, path, ts_ms, nonce, body))).decode()


def verify(pub_b64: str, signature_b64: str, method: str, path: str, ts_ms: str, nonce: str, body: bytes) -> bool:
    try:
        load_public_key(pub_b64).verify(base64.b64decode(signature_b64, validate=True),
                                         signing_string(method, path, ts_ms, nonce, body))
        return True
    except (InvalidSignature, ValueError):
        return False
