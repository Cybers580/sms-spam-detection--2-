# Throughput testing

**Scope:** As many **`GET /api/health`** requests as possible within a fixed **2.0 s** wall-clock window (single client, sequential async awaits). Reports **requests/sec**.

**Tooling:** `scripts/run_performance_checks.py` scenario **`throughput`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py throughput
```

## Terminal output (captured)

```
============================================================
Throughput — max stable /api/health requests in fixed window
============================================================
window (s):           2.0
completed requests:   2937
errors:               0
throughput (req/s):   1468.5
```

**Interpretation:** High RPS is expected for in-process ASGI with a warm model; real **networked** throughput will be lower.
