# Endurance / soak testing

**Scope:** **~8 s** of moderate load: batches of **25** concurrent **`GET /api/health`**, **20 ms** pause between batches, until duration elapses. Checks for **error accumulation** or obvious slowdown over time (lightweight soak).

**Tooling:** `scripts/run_performance_checks.py` scenario **`soak`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py soak
```

## Terminal output (captured)

```
============================================================
Endurance / soak — moderate sustained load (~8s)
============================================================
target duration (s):  8.0
actual wall (s):      8.01
total requests:       4075
errors:               0
average RPS:          508.7
```

**Interpretation:** **Zero errors** over thousands of requests in this window. For real soak tests, run **30–60+ minutes** with monitoring (memory leaks, FD exhaustion) using an external load tool.
