# Component testing

**Scope:** UI components are **static HTML**, **CSS**, and **JS** under `frontend/`, plus **FastAPI routes** that serve every public app shell (`/`, `/about`, `/app/*`, etc.).

**Automated tests**

- `tests/test_component_inventory.py` — required files exist; minimum HTML count.
- `tests/test_main_routes.py` — HTTP 200/307 for all primary pages.

**How to run (repository root):**

```bash
python3 -m pytest tests/test_component_inventory.py tests/test_main_routes.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 20 items

tests/test_component_inventory.py::test_frontend_component_file_exists[home.html] PASSED [  5%]
tests/test_component_inventory.py::test_frontend_component_file_exists[login.html] PASSED [ 10%]
tests/test_component_inventory.py::test_frontend_component_file_exists[register.html] PASSED [ 15%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/user.html] PASSED [ 20%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/researcher.html] PASSED [ 25%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/admin.html] PASSED [ 30%]
tests/test_component_inventory.py::test_frontend_component_file_exists[css/dashboard.css] PASSED [ 35%]
tests/test_component_inventory.py::test_frontend_component_file_exists[js/shared.js] PASSED [ 40%]
tests/test_component_inventory.py::test_static_mount_directory_has_min_html_count PASSED [ 45%]
tests/test_main_routes.py::test_public_html_routes_exist[/] PASSED       [ 50%]
tests/test_main_routes.py::test_public_html_routes_exist[/about] PASSED  [ 55%]
tests/test_main_routes.py::test_public_html_routes_exist[/login] PASSED  [ 60%]
tests/test_main_routes.py::test_public_html_routes_exist[/register] PASSED [ 65%]
tests/test_main_routes.py::test_public_html_routes_exist[/forgot-password] PASSED [ 70%]
tests/test_main_routes.py::test_public_html_routes_exist[/reset-password] PASSED [ 75%]
tests/test_main_routes.py::test_public_html_routes_exist[/demo] PASSED   [ 80%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/user] PASSED [ 85%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/researcher] PASSED [ 90%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/admin] PASSED [ 95%]
tests/test_main_routes.py::test_public_html_routes_exist[/portal.html] PASSED [100%]

============================== 20 passed in 0.10s ==============================
```

**Result:** 20 passed.
