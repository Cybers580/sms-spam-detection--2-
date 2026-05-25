# Memory usage testing

**Scope:** **`tracemalloc`** peak while serving **400** **`GET /api/health`** requests; **`resource.getrusage`** max RSS (best-effort interpretation on macOS).

**Tooling:** `scripts/run_performance_checks.py` scenario **`memory`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py memory
```

## Terminal output (captured)

```
============================================================
Memory usage — tracemalloc peak during health workload
============================================================
tracemalloc current:  12645.7 KiB
tracemalloc peak:     23857.5 KiB
ru_maxrss (approx):   561.1 MiB (interpreted as bytes)
```

**Interpretation:** Peak Python-traced allocations and process RSS reflect **ML / transformers** footprint after health checks. Values vary by whether HF/DistilBERT paths load.
