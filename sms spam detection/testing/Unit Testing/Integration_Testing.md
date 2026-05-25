# Integration testing

**Scope:** **End-to-end** behaviour across DB + HTTP + roles (including **automated security checks** in `tests/test_security_assessment.py`; reports under `testing/Security Testing/`; **performance smoke** via `scripts/run_performance_checks.py`; reports under `testing/Performance Testing/`): **researcher** (including 404/400/501 stubs, token-highlights validation, interpret-sample) and **admin** dashboards (**audit log**, experiments list, compare-models and metrics-summary 404s), **member** `/api/me/*` (**check-sms** with mocked scorer, **`chat-about-sms`** with mocked `chat_about_sms`), **register → approve → login → me**, **health**, **module import smoke** (`backend.training_*`, all routers), and **OpenAI helper** surface (no live API calls). Plus **project-wide** `compileall` on `backend`, `src`, and `scripts`.

**Not covered in CI by default (heavy / GPU / long-running):** `POST /api/researcher/experiments/train-lr` / `train-distilbert` — add targeted tests or run in a separate job if needed.

**Automated tests (representative bundle):**

```bash
python3 -m pytest tests/test_researcher_routes.py tests/test_admin_routes.py \
  tests/test_end_user_auth.py tests/test_integration.py tests/test_project_imports.py \
  tests/test_openai_explain_unit.py -v --tb=short
```

## Terminal output — `compileall` (captured)

```
compileall OK
```

(Command: `python3 -m compileall backend src scripts -q && echo compileall OK`)

## Terminal output — integration bundle (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 34 items

tests/test_researcher_routes.py::test_researcher_dashboard_401 PASSED    [  2%]
tests/test_researcher_routes.py::test_researcher_dashboard_200 PASSED    [  5%]
tests/test_researcher_routes.py::test_researcher_datasets_list PASSED    [  8%]
tests/test_researcher_routes.py::test_researcher_experiments_list PASSED [ 11%]
tests/test_researcher_routes.py::test_researcher_forbidden_for_plain_user PASSED [ 14%]
tests/test_researcher_routes.py::test_researcher_experiment_detail_404 PASSED [ 17%]
tests/test_researcher_routes.py::test_researcher_dataset_preview_404 PASSED [ 20%]
tests/test_researcher_routes.py::test_researcher_train_bert_501 PASSED   [ 23%]
tests/test_researcher_routes.py::test_researcher_train_llama_501 PASSED  [ 26%]
tests/test_researcher_routes.py::test_researcher_token_highlights_requires_text PASSED [ 29%]
tests/test_researcher_routes.py::test_researcher_interpret_sample_unknown_experiment PASSED [ 32%]
tests/test_admin_routes.py::test_admin_dashboard_401 PASSED              [ 35%]
tests/test_admin_routes.py::test_admin_dashboard_200 PASSED              [ 38%]
tests/test_admin_routes.py::test_admin_system_config_get PASSED          [ 41%]
tests/test_admin_routes.py::test_admin_users_list PASSED                 [ 44%]
tests/test_admin_routes.py::test_admin_stats PASSED                      [ 47%]
tests/test_admin_routes.py::test_admin_forbidden_for_user PASSED         [ 50%]
tests/test_admin_routes.py::test_admin_audit_log PASSED                  [ 52%]
tests/test_admin_routes.py::test_admin_experiments_list PASSED           [ 55%]
tests/test_admin_routes.py::test_admin_compare_models_missing_experiments_404 PASSED [ 58%]
tests/test_admin_routes.py::test_admin_experiment_metrics_summary_404 PASSED [ 61%]
tests/test_end_user_auth.py::test_ai_status_authenticated PASSED         [ 64%]
tests/test_end_user_auth.py::test_history_empty_authenticated PASSED     [ 67%]
tests/test_end_user_auth.py::test_check_sms_requires_auth PASSED         [ 70%]
tests/test_end_user_auth.py::test_check_sms_with_mock_scorer PASSED      [ 73%]
tests/test_end_user_auth.py::test_chat_about_sms_mocked PASSED           [ 76%]
tests/test_integration.py::test_register_login_me_flow PASSED            [ 79%]
tests/test_integration.py::test_health_after_init PASSED                 [ 82%]
tests/test_project_imports.py::test_import_backend_routers PASSED        [ 85%]
tests/test_project_imports.py::test_import_training_modules PASSED       [ 88%]
tests/test_project_imports.py::test_import_main_app PASSED               [ 91%]
tests/test_openai_explain_unit.py::test_openai_capabilities_shape PASSED [ 94%]
tests/test_openai_explain_unit.py::test_fallback_no_key_spam_mentions_confidence PASSED [ 97%]
tests/test_openai_explain_unit.py::test_language_instruction_hi PASSED   [100%]

============================== 34 passed in 9.33s ==============================
```

## Terminal output — **full suite** (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 130 items

tests/test_admin_routes.py::test_admin_dashboard_401 PASSED              [  0%]
tests/test_admin_routes.py::test_admin_dashboard_200 PASSED              [  1%]
tests/test_admin_routes.py::test_admin_system_config_get PASSED          [  2%]
tests/test_admin_routes.py::test_admin_users_list PASSED                 [  3%]
tests/test_admin_routes.py::test_admin_stats PASSED                      [  3%]
tests/test_admin_routes.py::test_admin_forbidden_for_user PASSED         [  4%]
tests/test_admin_routes.py::test_admin_audit_log PASSED                  [  5%]
tests/test_admin_routes.py::test_admin_experiments_list PASSED           [  6%]
tests/test_admin_routes.py::test_admin_compare_models_missing_experiments_404 PASSED [  6%]
tests/test_admin_routes.py::test_admin_experiment_metrics_summary_404 PASSED [  7%]
tests/test_api_endpoints.py::test_health_returns_json PASSED             [  8%]
tests/test_api_endpoints.py::test_root_serves_html PASSED                [  9%]
tests/test_api_endpoints.py::test_static_css PASSED                      [ 10%]
tests/test_api_endpoints.py::test_score_with_mock_scorer PASSED          [ 10%]
tests/test_api_endpoints.py::test_score_public_passes_language_to_scorer_resolver PASSED [ 11%]
tests/test_auth_routes_extended.py::test_register_password_too_short_422 PASSED [ 12%]
tests/test_auth_routes_extended.py::test_register_invalid_email_422 PASSED [ 13%]
tests/test_auth_routes_extended.py::test_login_invalid_credentials_401 PASSED [ 13%]
tests/test_auth_routes_extended.py::test_register_duplicate_email_400 PASSED [ 14%]
tests/test_auth_routes_extended.py::test_forgot_password_always_ok PASSED [ 15%]
tests/test_auth_routes_extended.py::test_me_requires_auth PASSED         [ 16%]
tests/test_auth_routes_extended.py::test_me_with_token PASSED            [ 16%]
tests/test_auth_routes_extended.py::test_login_pending_user_403 PASSED   [ 17%]
tests/test_auth_routes_extended.py::test_patch_me_updates_full_name PASSED [ 18%]
tests/test_auth_routes_extended.py::test_patch_me_admin_forbidden PASSED [ 19%]
tests/test_authentication.py::test_hash_and_verify_password PASSED       [ 20%]
tests/test_authentication.py::test_jwt_roundtrip PASSED                  [ 20%]
tests/test_authentication.py::test_jwt_invalid_raises PASSED             [ 21%]
tests/test_authentication.py::test_reset_token_hash_stable PASSED        [ 22%]
tests/test_component_inventory.py::test_frontend_component_file_exists[home.html] PASSED [ 23%]
tests/test_component_inventory.py::test_frontend_component_file_exists[login.html] PASSED [ 23%]
tests/test_component_inventory.py::test_frontend_component_file_exists[register.html] PASSED [ 24%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/user.html] PASSED [ 25%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/researcher.html] PASSED [ 26%]
tests/test_component_inventory.py::test_frontend_component_file_exists[app/admin.html] PASSED [ 26%]
tests/test_component_inventory.py::test_frontend_component_file_exists[css/dashboard.css] PASSED [ 27%]
tests/test_component_inventory.py::test_frontend_component_file_exists[js/shared.js] PASSED [ 28%]
tests/test_component_inventory.py::test_static_mount_directory_has_min_html_count PASSED [ 29%]
tests/test_config_settings.py::test_load_settings_has_paths PASSED       [ 30%]
tests/test_config_settings.py::test_load_settings_env_override_bundle PASSED [ 30%]
tests/test_database_models.py::test_init_db_creates_system_config PASSED [ 31%]
tests/test_database_models.py::test_user_table_roundtrip PASSED          [ 32%]
tests/test_database_utils.py::test_migrate_legacy_demo_emails_runs PASSED [ 33%]
tests/test_end_user_auth.py::test_ai_status_authenticated PASSED         [ 33%]
tests/test_end_user_auth.py::test_history_empty_authenticated PASSED     [ 34%]
tests/test_end_user_auth.py::test_check_sms_requires_auth PASSED         [ 35%]
tests/test_end_user_auth.py::test_check_sms_with_mock_scorer PASSED      [ 36%]
tests/test_end_user_auth.py::test_chat_about_sms_mocked PASSED           [ 36%]
tests/test_function_unit.py::test_clean_label[spam-spam] PASSED          [ 37%]
tests/test_function_unit.py::test_clean_label[HAM-ham] PASSED            [ 38%]
tests/test_function_unit.py::test_clean_label[  Spam  -spam] PASSED      [ 39%]
tests/test_function_unit.py::test_clean_label_invalid PASSED             [ 40%]
tests/test_function_unit.py::test_normalize_text_unicode_devanagari PASSED [ 40%]
tests/test_function_unit.py::test_clean_hindi_bundle_preserves_devanagari PASSED [ 41%]
tests/test_function_unit.py::test_clean_week6_lowercases_english PASSED  [ 42%]
tests/test_integration.py::test_register_login_me_flow PASSED            [ 43%]
tests/test_integration.py::test_health_after_init PASSED                 [ 43%]
tests/test_kaggle_paths.py::test_is_kaggle_kernel_false_locally PASSED   [ 44%]
tests/test_kaggle_paths.py::test_resolve_combined_dataset_csv_explicit PASSED [ 45%]
tests/test_kaggle_paths.py::test_resolve_combined_missing_explicit_raises PASSED [ 46%]
tests/test_kaggle_paths.py::test_resolve_repo_root_with_env PASSED       [ 46%]
tests/test_main_routes.py::test_public_html_routes_exist[/] PASSED       [ 47%]
tests/test_main_routes.py::test_public_html_routes_exist[/about] PASSED  [ 48%]
tests/test_main_routes.py::test_public_html_routes_exist[/login] PASSED  [ 49%]
tests/test_main_routes.py::test_public_html_routes_exist[/register] PASSED [ 50%]
tests/test_main_routes.py::test_public_html_routes_exist[/forgot-password] PASSED [ 50%]
tests/test_main_routes.py::test_public_html_routes_exist[/reset-password] PASSED [ 51%]
tests/test_main_routes.py::test_public_html_routes_exist[/demo] PASSED   [ 52%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/user] PASSED [ 53%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/researcher] PASSED [ 53%]
tests/test_main_routes.py::test_public_html_routes_exist[/app/admin] PASSED [ 54%]
tests/test_main_routes.py::test_public_html_routes_exist[/portal.html] PASSED [ 55%]
tests/test_model_runtime.py::test_hindi_scorer_none_when_paths_unresolved PASSED [ 56%]
tests/test_openai_explain_unit.py::test_openai_capabilities_shape PASSED [ 56%]
tests/test_openai_explain_unit.py::test_fallback_no_key_spam_mentions_confidence PASSED [ 57%]
tests/test_openai_explain_unit.py::test_language_instruction_hi PASSED   [ 58%]
tests/test_platform_audit.py::test_ensure_usage_row_creates_counter PASSED [ 59%]
tests/test_platform_audit.py::test_record_login_attempt_commits PASSED   [ 60%]
tests/test_platform_audit.py::test_log_audit_commits PASSED              [ 60%]
tests/test_preprocessing_features.py::test_numeric_feature_cols_non_empty PASSED [ 61%]
tests/test_preprocessing_features.py::test_random_state_constant PASSED  [ 62%]
tests/test_preprocessing_features.py::test_iqr_capper_fit_transform PASSED [ 63%]
tests/test_project_imports.py::test_import_backend_routers PASSED        [ 63%]
tests/test_project_imports.py::test_import_training_modules PASSED       [ 64%]
tests/test_project_imports.py::test_import_main_app PASSED               [ 65%]
tests/test_researcher_routes.py::test_researcher_dashboard_401 PASSED    [ 66%]
tests/test_researcher_routes.py::test_researcher_dashboard_200 PASSED    [ 66%]
tests/test_researcher_routes.py::test_researcher_datasets_list PASSED    [ 67%]
tests/test_researcher_routes.py::test_researcher_experiments_list PASSED [ 68%]
tests/test_researcher_routes.py::test_researcher_forbidden_for_plain_user PASSED [ 69%]
tests/test_researcher_routes.py::test_researcher_experiment_detail_404 PASSED [ 70%]
tests/test_researcher_routes.py::test_researcher_dataset_preview_404 PASSED [ 70%]
tests/test_researcher_routes.py::test_researcher_train_bert_501 PASSED   [ 71%]
tests/test_researcher_routes.py::test_researcher_train_llama_501 PASSED  [ 72%]
tests/test_researcher_routes.py::test_researcher_token_highlights_requires_text PASSED [ 73%]
tests/test_researcher_routes.py::test_researcher_interpret_sample_unknown_experiment PASSED [ 73%]
tests/test_scorer_preprocess.py::test_preprocess_hindi_manifest_uses_unicode_cleaner PASSED [ 74%]
tests/test_scorer_preprocess.py::test_preprocess_default_uses_week6_cleaner PASSED [ 75%]
tests/test_security_assessment.py::test_sqli_login_uses_parameterized_lookup_no_500 PASSED [ 76%]
tests/test_security_assessment.py::test_sqli_login_union_attempt_still_auth_failure PASSED [ 76%]
tests/test_security_assessment.py::test_xss_check_sms_returns_json_not_html PASSED [ 77%]
tests/test_security_assessment.py::test_csrf_login_returns_json_token_not_session_cookie PASSED [ 78%]
tests/test_security_assessment.py::test_auth_weak_password_rejected PASSED [ 79%]
tests/test_security_assessment.py::test_auth_login_user_enumeration_same_status_for_unknown_email PASSED [ 80%]
tests/test_security_assessment.py::test_authz_member_cannot_access_admin_users PASSED [ 80%]
tests/test_security_assessment.py::test_authz_member_cannot_access_researcher_dashboard PASSED [ 81%]
tests/test_security_assessment.py::test_authz_researcher_cannot_patch_system_config PASSED [ 82%]
tests/test_security_assessment.py::test_jwt_malformed_bearer_rejected PASSED [ 83%]
tests/test_security_assessment.py::test_jwt_tampered_signature_rejected PASSED [ 83%]
tests/test_security_assessment.py::test_jwt_decode_roundtrip_contains_role_and_uid PASSED [ 84%]
tests/test_security_assessment.py::test_input_score_text_max_length_enforced PASSED [ 85%]
tests/test_security_assessment.py::test_input_score_language_max_length_enforced PASSED [ 86%]
tests/test_security_assessment.py::test_input_check_sms_empty_text_rejected PASSED [ 86%]
tests/test_security_assessment.py::test_upload_rejects_non_csv PASSED    [ 87%]
tests/test_security_assessment.py::test_upload_path_traversal_filename_confined_under_user_dir PASSED [ 88%]
tests/test_security_assessment.py::test_password_bcrypt_hash_and_verify PASSED [ 89%]
tests/test_security_assessment.py::test_api_unauthenticated_admin_stats_401 PASSED [ 90%]
tests/test_security_assessment.py::test_api_unauthenticated_researcher_datasets_401 PASSED [ 90%]
tests/test_security_assessment.py::test_api_unauthenticated_me_check_sms_401 PASSED [ 91%]
tests/test_security_assessment.py::test_cors_preflight_get_health_from_allowed_origin PASSED [ 92%]
tests/test_security_assessment.py::test_cors_disallowed_origin_not_echoed PASSED [ 93%]
tests/test_security_assessment.py::test_rate_limit_not_configured_burst_health_ok PASSED [ 93%]
tests/test_security_assessment.py::test_sensitive_me_json_excludes_password_hash PASSED [ 94%]
tests/test_security_assessment.py::test_sensitive_login_response_only_token_fields PASSED [ 95%]
tests/test_services.py::test_manifest_from_path_roundtrip PASSED         [ 96%]
tests/test_services.py::test_resolve_hindi_scorer_paths_returns_none_or_pair PASSED [ 96%]
tests/test_services.py::test_try_load_scorer_with_missing_joblib PASSED  [ 97%]
tests/test_validation.py::test_score_empty_text_allowed_by_schema PASSED [ 98%]
tests/test_validation.py::test_score_rejects_wrong_type PASSED           [ 99%]
tests/test_validation.py::test_score_accepts_language_field PASSED       [100%]

============================= 130 passed in 16.54s =============================

```

**Full-suite command:**

```bash
python3 -m pytest tests/ -v --tb=short
```

**Result:** **130 passed** (whole-project automated run).
