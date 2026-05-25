# Load testing

**Scope (whole project):** Sequential **`GET /api/health`** against the real **FastAPI** app via **httpx ASGITransport** (in-process; no separate `uvicorn` process). Exercises app startup dependencies, **`get_production_scorer`**, and DB access on each request.

**Tooling:** `scripts/run_performance_checks.py` scenario **`load`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py load
```

Run **every** scenario in order (full project sweep):

```bash
python3 scripts/run_performance_checks.py all
```

## Terminal output (captured)

```
============================================================
Load testing — sequential GET /api/health
============================================================
requests:           250
errors:             0
latency avg (ms):   1.756
latency p50 (ms):   0.627
latency p95 (ms):   0.727
latency max (ms):   279.922
total wall (s):     0.439
```

**Interpretation:** Steady load completes with **zero errors**. High **max** latency often reflects **first-touch** model / HF init; typical latencies are sub-millisecond on a warm app.

**Note:** For production-scale load, add **k6**, **Locust**, or **vegeta** against a running server with realistic concurrency.
