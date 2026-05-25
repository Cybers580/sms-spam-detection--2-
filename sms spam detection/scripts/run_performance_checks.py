#!/usr/bin/env python3
"""
Lightweight performance smoke tests for the SMS spam platform (local / CI).
Uses httpx ASGITransport — no live server required.

Run from repository root, e.g.:
  python3 scripts/run_performance_checks.py load
  python3 scripts/run_performance_checks.py all
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Awaitable, Callable
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# --- isolated DB before any backend import ---
_fd, _PERF_DB = tempfile.mkstemp(suffix=".perf.db")
os.close(_fd)
os.environ["SMS_SPAM_DB_PATH"] = _PERF_DB
os.environ.setdefault("JWT_SECRET", "perf-test-jwt-secret-key-min-32-chars!")
os.environ.setdefault("OPENAI_API_KEY", "")
# Quieter imports / first scorer touch (avoid tqdm/progress noise in captured reports)
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import httpx
from sqlalchemy import func, select

from backend.database import SessionLocal, init_db
from backend.main import app
from backend.orm_models import User
REPO_ROOT = _REPO


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank p percentile (sorted input)."""
    if not sorted_vals:
        return 0.0
    xs = sorted_vals
    n = len(xs)
    k = int(math.ceil((p / 100.0) * n)) - 1
    return xs[max(0, min(n - 1, k))]


async def _with_client(
    fn: Callable[[httpx.AsyncClient], Awaitable[None]],
) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://perf.test", timeout=60.0) as client:
        await fn(client)


def _print_header(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)


async def scenario_load(client: httpx.AsyncClient) -> None:
    _print_header("Load testing — sequential GET /api/health")
    n = 250
    latencies: list[float] = []
    errors = 0
    for _ in range(n):
        t0 = time.perf_counter()
        r = await client.get("/api/health")
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)
        if r.status_code != 200:
            errors += 1
    latencies.sort()
    print(f"requests:           {n}")
    print(f"errors:             {errors}")
    print(f"latency avg (ms):   {statistics.mean(latencies):.3f}")
    print(f"latency p50 (ms):   {_percentile(latencies, 50):.3f}")
    print(f"latency p95 (ms):   {_percentile(latencies, 95):.3f}")
    print(f"latency max (ms):   {latencies[-1]:.3f}")
    print(f"total wall (s):     {sum(latencies) / 1000.0:.3f}")


async def scenario_stress(client: httpx.AsyncClient) -> None:
    _print_header("Stress testing — high concurrent GET /api/health")
    concurrency = 300

    async def one() -> tuple[int, float]:
        t0 = time.perf_counter()
        r = await client.get("/api/health")
        return r.status_code, (time.perf_counter() - t0) * 1000.0

    wall0 = time.perf_counter()
    results = await asyncio.gather(*[one() for _ in range(concurrency)])
    wall = time.perf_counter() - wall0
    codes = [c for c, _ in results]
    lats = [ms for _, ms in results]
    lats.sort()
    ok = sum(1 for c in codes if c == 200)
    print(f"concurrent requests: {concurrency}")
    print(f"successful (200):    {ok} / {concurrency}")
    print(f"wall time (s):       {wall:.3f}")
    print(f"latency p50 (ms):    {_percentile(lats, 50):.3f}")
    print(f"latency p95 (ms):    {_percentile(lats, 95):.3f}")


async def scenario_spike(client: httpx.AsyncClient) -> None:
    _print_header("Spike testing — burst / idle / burst")

    async def burst(size: int) -> float:
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[client.get("/api/health") for _ in range(size)])
        wall = time.perf_counter() - t0
        assert all(r.status_code == 200 for r in rs)
        return wall

    b1 = await burst(120)
    await asyncio.sleep(0.15)
    b2 = await burst(120)
    print(f"first burst (120):   {b1:.3f}s wall")
    print(f"idle gap:            0.15s")
    print(f"second burst (120):  {b2:.3f}s wall")


async def scenario_scalability(client: httpx.AsyncClient) -> None:
    _print_header("Scalability smoke — same work at two concurrency levels")
    total_reqs = 160

    async def run_level(concurrency: int) -> float:
        sem = asyncio.Semaphore(concurrency)

        async def bounded() -> None:
            async with sem:
                r = await client.get("/api/health")
                assert r.status_code == 200

        t0 = time.perf_counter()
        await asyncio.gather(*[bounded() for _ in range(total_reqs)])
        return time.perf_counter() - t0

    w10 = await run_level(10)
    w40 = await run_level(40)
    ideal_ratio = 40 / 10
    actual_ratio = w10 / w40 if w40 > 0 else 0.0
    print(f"total requests each run: {total_reqs}")
    print(f"wall @ concurrency 10:   {w10:.3f}s")
    print(f"wall @ concurrency 40:   {w40:.3f}s")
    print(f"speedup (w10/w40):       {actual_ratio:.2f}x (ideal linear ~{ideal_ratio:.1f}x if perfectly parallel)")


async def scenario_api_latency(client: httpx.AsyncClient) -> None:
    _print_header("API / static response time (representative routes)")

    async def time_path(method: str, path: str, **kw) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        r = await client.request(method, path, **kw)
        return path, (time.perf_counter() - t0) * 1000.0, r.status_code

    paths = [
        ("GET", "/api/health"),
        ("GET", "/"),
        ("GET", "/static/css/dashboard.css"),
        ("GET", "/login"),
    ]
    samples: list[tuple[str, float, int]] = []
    for _ in range(30):
        for method, path in paths:
            p, ms, code = await time_path(method, path)
            samples.append((p, ms, code))
    by_path: dict[str, list[float]] = {}
    for p, ms, code in samples:
        if code != 200:
            print(f"WARNING {p} got {code}")
        by_path.setdefault(p, []).append(ms)
    for p in sorted(by_path.keys()):
        vals = sorted(by_path[p])
        print(
            f"{p:40}  n={len(vals):3}  avg={statistics.mean(vals):6.2f}ms  "
            f"p95={_percentile(vals, 95):6.2f}ms  max={vals[-1]:6.2f}ms"
        )


async def scenario_concurrent_users(client: httpx.AsyncClient) -> None:
    _print_header("Concurrent user simulation — users × requests (async)")
    users = 40
    per_user = 15

    async def user_session() -> tuple[int, list[float]]:
        lats: list[float] = []
        ok = 0
        for _ in range(per_user):
            t0 = time.perf_counter()
            r = await client.get("/api/health")
            lats.append((time.perf_counter() - t0) * 1000.0)
            if r.status_code == 200:
                ok += 1
        return ok, lats

    wall0 = time.perf_counter()
    sessions = await asyncio.gather(*[user_session() for _ in range(users)])
    wall = time.perf_counter() - wall0
    total_ok = sum(s[0] for s in sessions)
    all_lats = [x for s in sessions for x in s[1]]
    all_lats.sort()
    print(f"virtual users:        {users}")
    print(f"requests per user:    {per_user}")
    print(f"total requests:       {users * per_user}")
    print(f"successful:           {total_ok} / {users * per_user}")
    print(f"wall time (s):        {wall:.3f}")
    print(f"aggregate RPS:        {(users * per_user) / wall:.1f}")
    print(f"latency p95 (ms):     {_percentile(all_lats, 95):.3f}")


def scenario_database() -> None:
    _print_header("Database performance — ORM read workload (SQLite test DB)")
    init_db()
    iterations = 200
    with SessionLocal() as db:
        t0 = time.perf_counter()
        for _ in range(iterations):
            db.scalar(select(func.count()).select_from(User))
        raw = time.perf_counter() - t0
    per_ms = (raw / iterations) * 1000.0
    print(f"query:                SELECT count(*) FROM users")
    print(f"iterations:           {iterations}")
    print(f"total time (s):       {raw:.4f}")
    print(f"avg per query (ms):   {per_ms:.4f}")


async def scenario_memory(client: httpx.AsyncClient) -> None:
    _print_header("Memory usage — tracemalloc peak during health workload")
    tracemalloc.start()
    for _ in range(400):
        r = await client.get("/api/health")
        assert r.status_code == 200
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"tracemalloc current:  {current / 1024:.1f} KiB")
    print(f"tracemalloc peak:     {peak / 1024:.1f} KiB")
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        rss = ru.ru_maxrss
        # macOS: often bytes when value is large; Linux: KiB
        if rss > 1_000_000:
            print(f"ru_maxrss (approx):   {rss / (1024 * 1024):.1f} MiB (interpreted as bytes)")
        else:
            print(f"ru_maxrss:            {rss} KiB (Linux-style)")
    except Exception as e:
        print(f"resource.getrusage:   n/a ({e})")


def scenario_cpu() -> None:
    _print_header("CPU usage — process_time for crypto/JWT-style work (micro-benchmark)")
    from backend.security import create_access_token, decode_token

    n = 8000
    t0 = time.process_time()
    for i in range(n):
        tok = create_access_token(f"u{i}@perf.test", "user", i)
        decode_token(tok)
    cpu = time.process_time() - t0
    print(f"iterations:           {n} (create + decode JWT)")
    print(f"process CPU (s):      {cpu:.3f}")
    print(f"per iteration (ms):   {(cpu / n) * 1000:.4f}")


def scenario_frontend() -> None:
    _print_header("Frontend static asset footprint")
    fe = REPO_ROOT / "frontend"
    exts = {".html", ".css", ".js"}
    files: list[tuple[Path, int]] = []
    for p in fe.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append((p, p.stat().st_size))
    files.sort(key=lambda x: -x[1])
    total = sum(s for _, s in files)
    print(f"files matched:        {len(files)}  (html/css/js under frontend/)")
    print(f"total size (bytes):   {total}")
    print(f"total size (KiB):     {total / 1024:.1f}")
    print("largest 8 files:")
    for p, s in files[:8]:
        rel = p.relative_to(REPO_ROOT)
        print(f"  {s / 1024:8.1f} KiB  {rel}")


async def scenario_throughput(client: httpx.AsyncClient) -> None:
    _print_header("Throughput — max stable /api/health requests in fixed window")
    window_s = 2.0
    count = 0
    errors = 0
    t_end = time.perf_counter() + window_s
    while time.perf_counter() < t_end:
        r = await client.get("/api/health")
        count += 1
        if r.status_code != 200:
            errors += 1
    print(f"window (s):           {window_s}")
    print(f"completed requests:   {count}")
    print(f"errors:               {errors}")
    print(f"throughput (req/s):   {count / window_s:.1f}")


async def scenario_soak(client: httpx.AsyncClient) -> None:
    _print_header("Endurance / soak — moderate sustained load (~8s)")
    duration_s = 8.0
    batch = 25
    t0 = time.perf_counter()
    total = 0
    errs = 0
    while time.perf_counter() - t0 < duration_s:
        rs = await asyncio.gather(*[client.get("/api/health") for _ in range(batch)])
        total += len(rs)
        errs += sum(1 for r in rs if r.status_code != 200)
        await asyncio.sleep(0.02)
    wall = time.perf_counter() - t0
    print(f"target duration (s):  {duration_s}")
    print(f"actual wall (s):      {wall:.2f}")
    print(f"total requests:       {total}")
    print(f"errors:               {errs}")
    print(f"average RPS:          {total / wall:.1f}")


ASYNC_SCENARIOS: dict[str, Callable[[httpx.AsyncClient], Awaitable[None]]] = {
    "load": scenario_load,
    "stress": scenario_stress,
    "spike": scenario_spike,
    "scalability": scenario_scalability,
    "api-latency": scenario_api_latency,
    "concurrent-users": scenario_concurrent_users,
    "memory": scenario_memory,
    "throughput": scenario_throughput,
    "soak": scenario_soak,
}

SYNC_SCENARIOS: dict[str, Callable[[], None]] = {
    "database": scenario_database,
    "cpu": scenario_cpu,
    "frontend": scenario_frontend,
}


def _run_async(coro_fn: Callable[[httpx.AsyncClient], Awaitable[None]]) -> None:
    asyncio.run(_with_client(coro_fn))


def main() -> None:
    order = [
        "load",
        "stress",
        "spike",
        "scalability",
        "api-latency",
        "concurrent-users",
        "database",
        "memory",
        "cpu",
        "frontend",
        "throughput",
        "soak",
    ]
    all_names = sorted(set(order))
    parser = argparse.ArgumentParser(description="Performance smoke checks (ASGI in-process).")
    parser.add_argument(
        "scenario",
        nargs="?",
        default="all",
        choices=all_names + ["all"],
        help="Scenario name or 'all'",
    )
    args = parser.parse_args()
    init_db()

    def run_one(name: str) -> None:
        if name in ASYNC_SCENARIOS:
            _run_async(ASYNC_SCENARIOS[name])
        else:
            SYNC_SCENARIOS[name]()

    if args.scenario == "all":
        for name in order:
            run_one(name)
    else:
        run_one(args.scenario)


if __name__ == "__main__":
    main()