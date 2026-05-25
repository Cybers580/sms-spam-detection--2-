# CPU usage testing

**Scope:** **CPU-bound micro-benchmark**: **8000** iterations of **`create_access_token`** + **`decode_token`** (JWT HS256), using **`time.process_time()`** (not wall clock). Isolates crypto/JWT cost from network I/O.

**Tooling:** `scripts/run_performance_checks.py` scenario **`cpu`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py cpu
```

## Terminal output (captured)

```
============================================================
CPU usage — process_time for crypto/JWT-style work (micro-benchmark)
============================================================
iterations:           8000 (create + decode JWT)
process CPU (s):      0.197
per iteration (ms):   0.0246
```

**Interpretation:** JWT operations are **tens of µs** per round-trip on this host. Training/inference CPU tests are **not** included here (see notebooks / GPU jobs).
