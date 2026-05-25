# Stress testing

**Scope:** **300** simultaneous **`GET /api/health`** calls (`asyncio.gather`) to stress the async stack, DB pool usage, and scorer path under burst concurrency.

**Tooling:** `scripts/run_performance_checks.py` scenario **`stress`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py stress
```

## Terminal output (captured)

```
============================================================
Stress testing — high concurrent GET /api/health
============================================================
concurrent requests: 300
successful (200):    300 / 300
wall time (s):       1.504
latency p50 (ms):    1234.747
latency p95 (ms):    1292.382
```

**Interpretation:** All requests succeeded (**200**). High per-request latency is expected when many coroutines contend in a **single in-process** event loop; this is a **smoke** stress test, not a cluster benchmark.
