# Scalability testing

**Scope:** **160** total requests to **`/api/health`** at **concurrency 10** vs **40**, comparing wall time. In-process async often improves with higher concurrency up to a point (I/O bound).

**Tooling:** `scripts/run_performance_checks.py` scenario **`scalability`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py scalability
```

## Terminal output (captured)

```
============================================================
Scalability smoke — same work at two concurrency levels
============================================================
total requests each run: 160
wall @ concurrency 10:   1.020s
wall @ concurrency 40:   0.106s
speedup (w10/w40):       9.60x (ideal linear ~4.0x if perfectly parallel)
```

**Interpretation:** Higher concurrency reduced wall time dramatically in this run (async I/O). **Ideal linear** speedup is a reference only; real multi-host scalability needs horizontal tests with a load balancer.
