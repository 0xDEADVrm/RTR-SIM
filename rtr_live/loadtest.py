"""Concurrent signed-device load generator. Each stream is one enrolled device sending termux-format batches."""
from __future__ import annotations

import asyncio
import random
import statistics
import time

import httpx

from .client import new_batch, signed_request


def _item(i: int, dev_n: int, t_ms: int) -> dict:
    rng = random.Random(dev_n * 1_000_003 + i)
    cells = [{"type": "lte", "registered": True, "mcc": 404, "mnc": 45, "ci": 100000 + dev_n % 500, "pci": dev_n % 504,
              "tac": 12340, "earfcn": 1650, "rsrp": rng.randint(-115, -70), "rsrq": rng.randint(-15, -6), "rssnr": rng.randint(-5, 25)}]
    cells += [{"type": "lte", "registered": False, "pci": rng.randint(0, 503), "earfcn": 1650, "rsrp": rng.randint(-120, -80)}
              for _ in range(4)]
    return {"device_utc_ms": t_ms, "boottime_ns": (dev_n + 1) * 10**12 + i * 1_000_000_000, "boot_id": f"boot-{dev_n}",
            "cellinfo": cells, "location": {"latitude": 13.08 + rng.uniform(-0.02, 0.02), "longitude": 80.27 + rng.uniform(-0.02, 0.02),
                                            "accuracy": 20.0}, "android_sdk": 34}


def _presign(key, dev, priv, n, batches, items):
    """Build and sign every request up front so client-side crypto/gzip does not distort server latency.
    Signed timestamps stay inside the server's replay window for runs shorter than that window."""
    out, k, t0 = [], 0, int(time.time() * 1000)
    for b in range(batches):
        its = [_item(k + j, n, t0 + (b * items + j) * 1000) for j in range(items)]
        k += items
        out.append(signed_request(priv, key, dev, new_batch("termux_cellinfo_v1", its, {"collector_id": "loadtest"})))
    return out


async def _stream(cl, url, reqs, interval_s, lat, errs, sem):
    await asyncio.sleep(random.uniform(0, interval_s))          # de-synchronise stream start
    for h, body in reqs:
        async with sem:
            s = time.perf_counter()
            try:
                r = await cl.post(url + "/ingest/ue", content=body, headers=h)
                lat.append((time.perf_counter() - s) * 1000)
                if r.status_code != 200:
                    errs[str(r.status_code)] = errs.get(str(r.status_code), 0) + 1
            except httpx.HTTPError as e:
                errs[type(e).__name__] = errs.get(type(e).__name__, 0) + 1
        await asyncio.sleep(interval_s)


async def _run(url, key, privs, batches, items, interval_s, concurrency):
    lat, errs = [], {}
    reqs = {d: _presign(key, d, p, n, batches, items) for n, (d, p) in enumerate(privs.items())}
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=60, limits=limits) as cl:
        t = time.perf_counter()
        await asyncio.gather(*[_stream(cl, url, reqs[d], interval_s, lat, errs, sem) for d in privs])
        wall = time.perf_counter() - t
    lat.sort()
    q = lambda f: round(lat[min(int(f * len(lat)), len(lat) - 1)], 2) if lat else None
    offered = len(privs) / interval_s
    return {"streams": len(privs), "batch_interval_s": interval_s, "offered_requests_per_s": round(offered, 1),
            "requests": len(lat), "items_per_request": items, "errors": errs, "wall_s": round(wall, 2),
            "requests_per_s": round(len(lat) / wall, 1), "latency_ms": {"p50": q(0.5), "p95": q(0.95), "p99": q(0.99),
            "max": round(lat[-1], 2) if lat else None, "mean": round(statistics.mean(lat), 2) if lat else None}}


def run(url, key, privs, *, batches=3, items=6, interval_s=1.0, concurrency=1000) -> dict:
    return asyncio.run(_run(url, key, privs, batches, items, interval_s, concurrency))
