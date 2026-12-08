from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rtr_live.config import Settings
from rtr_live.normalize import StreamState, clock_quality, interval
from rtr_live.ratelimit import TokenBucket
from rtr_live.security import public_key_b64, sign, signing_string, verify


def test_signature_roundtrip_and_tamper_detection():
    p = Ed25519PrivateKey.generate()
    pub = public_key_b64(p)
    sig = sign(p, "POST", "/ingest/ue", 1700000000000, "n" * 16, b"body")
    assert verify(pub, sig, "POST", "/ingest/ue", "1700000000000", "n" * 16, b"body")
    assert not verify(pub, sig, "POST", "/ingest/ue", "1700000000000", "n" * 16, b"bodY")     # body tampered
    assert not verify(pub, sig, "POST", "/ingest/ue", "1700000000001", "n" * 16, b"body")     # timestamp tampered
    assert not verify(public_key_b64(Ed25519PrivateKey.generate()), sig, "POST", "/ingest/ue", "1700000000000", "n" * 16, b"body")
    assert not verify(pub, "not-base64!!", "POST", "/x", "1", "n", b"")
    assert signing_string("post", "/p", 5, "abc", b"").split(b"\n")[:4] == [b"POST", b"/p", b"5", b"abc"]


def test_interval_logic():
    st = StreamState("b1", 10_000_000_000, 1000)
    assert interval(None, "b1", 1, 0)[:2] == (None, "none")
    assert interval(st, "b1", 15_000_000_000, 6000)[:2] == (5000, "monotonic")
    assert interval(st, "b2", 1_000_000_000, 6000)[:2] == (None, "none")              # reboot resets the stream
    assert interval(st, "b1", 9_000_000_000, 6000)[:2] == (None, "none")              # clock went backwards
    assert interval(StreamState("b1", None, 1000), "b1", None, 4000)[:2] == (3000, "utc")


def test_clock_quality_thresholds():
    s = Settings()
    assert [clock_quality(v, s) for v in (None, 0, 1999, -25000, 60000)] == ["unknown", "ok", "ok", "suspect", "bad"]


def test_token_bucket():
    b = TokenBucket(60, burst=2)
    assert b.take("d", now=0) and b.take("d", now=0) and not b.take("d", now=0)
    assert b.take("d", now=1.01)                     # 1 token per second refills
