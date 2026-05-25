# Frontend performance testing

**Scope:** Static **payload size** for the whole **`frontend/`** tree: all **`.html`**, **`.css`**, **`.js`** files (count, total bytes, largest assets). Proxy for transfer cost on slow networks; not a substitute for **Lighthouse** / **WebPageTest**.

**Tooling:** `scripts/run_performance_checks.py` scenario **`frontend`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py frontend
```

## Terminal output (captured)

```
============================================================
Frontend static asset footprint
============================================================
files matched:        15  (html/css/js under frontend/)
total size (bytes):   157521
total size (KiB):     153.8
largest 8 files:
      38.5 KiB  frontend/app/user.html
      32.0 KiB  frontend/app/researcher.html
      20.1 KiB  frontend/app/admin.html
      19.8 KiB  frontend/css/dashboard.css
      15.7 KiB  frontend/portal.html
       3.9 KiB  frontend/styles.css
       3.6 KiB  frontend/login.html
       3.4 KiB  frontend/register.html
```

**Next steps:** Run **Lighthouse** in Chrome against `http://127.0.0.1:8000` for FCP/LCP/TTI; enable **gzip/brotli** and caching at the reverse proxy.
