# Spike testing

**Scope:** Two **120-request** bursts with a short idle gap, mimicking sudden traffic spikes (e.g. campaign or class demo) on **`/api/health`**.

**Tooling:** `scripts/run_performance_checks.py` scenario **`spike`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py spike
```

## Terminal output (captured)

```
============================================================
Spike testing — burst / idle / burst
============================================================
first burst (120):   1.440s wall
idle gap:            0.15s
second burst (120):  0.156s wall
```

**Interpretation:** Second burst is much faster (warm caches / model). Useful for spotting **cold-start** vs **warm** behavior.
