# API response time testing

**Scope:** Repeated timings for **`/`**, **`/api/health`**, **`/login`**, **`/static/css/dashboard.css`** (30 rounds × 4 routes = **30 samples per path**). Covers HTML shell, JSON health (with scorer), and static CSS.

**Tooling:** `scripts/run_performance_checks.py` scenario **`api-latency`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py api-latency
```

## Terminal output (captured)

```
============================================================
API / static response time (representative routes)
============================================================
/                                         n= 30  avg=  0.53ms  p95=  0.59ms  max=  1.79ms
/api/health                               n= 30  avg=  7.78ms  p95=  0.93ms  max=213.12ms
/login                                    n= 30  avg=  0.49ms  p95=  0.61ms  max=  0.62ms
/static/css/dashboard.css                 n= 30  avg=  0.53ms  p95=  0.63ms  max=  0.73ms
```

**Interpretation:** Static and HTML routes are sub-millisecond on average. **`/api/health`** average is dominated by occasional **cold** scorer/HF work (**max**); typical requests align with low **p95** when warm.
