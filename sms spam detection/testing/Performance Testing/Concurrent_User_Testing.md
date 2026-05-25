# Concurrent user testing

**Scope:** **40** virtual users each issuing **15** sequential **`GET /api/health`** requests in parallel sessions (all sessions run concurrently). **600** total requests.

**Tooling:** `scripts/run_performance_checks.py` scenario **`concurrent-users`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py concurrent-users
```

## Terminal output (captured)

```
============================================================
Concurrent user simulation — users × requests (async)
============================================================
virtual users:        40
requests per user:    15
total requests:       600
successful:           600 / 600
wall time (s):        2.338
aggregate RPS:        256.6
latency p95 (ms):     1951.121
```

**Interpretation:** All requests succeeded. **RPS** and latency are specific to this machine and in-process ASGI transport.
