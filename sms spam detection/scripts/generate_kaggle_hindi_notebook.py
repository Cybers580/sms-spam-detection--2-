#!/usr/bin/env python3
"""One-off generator for notebooks/kaggle/Kaggle_Hindi_Spam_Dataset.ipynb"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks" / "kaggle" / "Kaggle_Hindi_Spam_Dataset.ipynb"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(s).strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(s).strip("\n").splitlines(keepends=True),
    }


def main() -> None:
    cells: list[dict] = []

    cells.append(
        md(
            """
            # Hindi SMS spam — full import, EDA, and project-ready export

            **Dataset:** [onkarbhanarkar/hindi-spam-dataset](https://www.kaggle.com/datasets/onkarbhanarkar/hindi-spam-dataset)

            This notebook is **self-contained** for Kaggle (or local with `kagglehub`). Sections below cover:

            - **Acquire** the files (Add data or `kagglehub`).
            - **Load** CSV with encoding fallbacks and optional separator override.
            - **Profile** dtypes, nulls, duplicates, and size.
            - **Infer** text vs label columns (with optional overrides).
            - **Normalize** Unicode text (Hindi-safe) and map labels to **`ham` / `spam`** (ASCII, numeric, common Hindi script).
            - **Dedupe** identical `(text, label_raw)` rows; **flag** conflicting labels on the same text.
            - **EDA:** class balance, length stats, **saved PNG**.
            - **Export** `hindi_spam_standardized.csv` + `hindi_dataset_profile.json`.
            - **Train** a **Week-6–style** handoff: **char WB TF–IDF** + **sigmoid-calibrated** logistic, **train/val/test** split, **τ** from validation **Fβ** (spam), save **`hindi_calibrated_char_lr.joblib`** + **`hindi_manifest.json`** (+ metrics JSON). Matches `scripts/train_scoring_bundle.py` flow, but Hindi uses **unicode preprocessing** (see `text_preprocessing` in the manifest).
            - **Troubleshooting** and **handoff** checklists.

            **Integration:** Point the API at the Hindi bundle + manifest (`text_preprocessing`: `unicode_nfkc_whitespace`) so inference skips the English Week-6 cleaner.

            ---

            ### How to attach data

            | Mode | Action |
            |------|--------|
            | **A. Kaggle “Add data”** | Attach the dataset, set `USE_KAGGLE_INPUT = True` in §2. |
            | **B. kagglehub** | Keep `USE_KAGGLE_INPUT = False` (downloads to cache). |

            ### Files to download from `/kaggle/working/hindi_spam_export/`

            - `hindi_spam_standardized.csv`
            - `hindi_dataset_profile.json`
            - `models/hindi_calibrated_char_lr.joblib` — vectorizer + calibrated LR (**production handoff**)
            - `models/hindi_manifest.json` — **τ**, classes, `text_preprocessing` for the backend
            - `models/hindi_training_metrics.json` — val/test AUC, reports
            - `figures/hindi_eda_class_and_length.png` (if matplotlib runs)
            """
        )
    )

    cells.append(md("## 1) Environment and output folders"))

    cells.append(
        code(
            r"""
            # kagglehub: install only if missing
            try:
                import kagglehub
            except ImportError:
                %pip install -q kagglehub
                import kagglehub

            import json
            import re
            import sys
            import unicodedata
            import warnings
            from datetime import datetime, timezone
            from pathlib import Path

            import numpy as np
            import pandas as pd

            warnings.filterwarnings("ignore", category=FutureWarning)

            WORK = Path("/kaggle/working")
            if WORK.is_dir():
                OUT = WORK / "hindi_spam_export"
            else:
                OUT = Path("./hindi_spam_export")
            FIG = OUT / "figures"
            MODEL_DIR = OUT / "models"
            OUT.mkdir(parents=True, exist_ok=True)
            FIG.mkdir(parents=True, exist_ok=True)
            MODEL_DIR.mkdir(parents=True, exist_ok=True)

            ENV_INFO = {
                "python": sys.version.split()[0],
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            print("Output directory:", OUT.resolve())
            print("Figures:", FIG.resolve())
            print("Models:", MODEL_DIR.resolve())
            print("Environment:", json.dumps(ENV_INFO, indent=2))
            """
        )
    )

    cells.append(
        md(
            """
            ## 2) Locate dataset files

            Lists every file under the dataset root with byte sizes (quick audit).
            """
        )
    )

    cells.append(
        code(
            r"""
            USE_KAGGLE_INPUT = False  # True if you used Kaggle “Add data”

            def dataset_root() -> Path:
                if USE_KAGGLE_INPUT:
                    kin = Path("/kaggle/input")
                    if not kin.is_dir():
                        raise FileNotFoundError("USE_KAGGLE_INPUT is True but /kaggle/input is missing.")
                    candidates = sorted([p for p in kin.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
                    for p in candidates:
                        if "hindi" in p.name.lower() or "spam" in p.name.lower():
                            return p
                    return candidates[0]
                return Path(kagglehub.dataset_download("onkarbhanarkar/hindi-spam-dataset"))

            root = dataset_root()
            print("Dataset root:", root.resolve())

            for f in sorted(root.rglob("*")):
                if f.is_file():
                    try:
                        sz = f.stat().st_size
                        print(f"  {f.relative_to(root)}\t{sz:,} bytes")
                    except OSError:
                        print(f"  {f.relative_to(root)}\t(size unreadable)")
            """
        )
    )

    cells.append(
        md(
            """
            ## 3) Load CSV — multi-file pick, encoding, separator

            - **`MULTI_CSV_INDEX`:** increment if the wrong table loads.
            - **Encodings tried:** `utf-8` → `utf-8-sig` → `latin-1`.
            - **`FORCE_SEP`:** set to `"\t"` or `";"` if columns collapse into one.
            """
        )
    )

    cells.append(
        code(
            r"""
            csvs = sorted(root.rglob("*.csv"))
            if not csvs:
                raise FileNotFoundError(f"No .csv files under {root}")

            MULTI_CSV_INDEX = 0
            if len(csvs) == 1:
                csv_path = csvs[0]
            else:
                print("Multiple CSV files — pick with MULTI_CSV_INDEX:")
                for i, p in enumerate(csvs):
                    print(f"  [{i}] {p.relative_to(root)}")
                csv_path = csvs[MULTI_CSV_INDEX]

            FORCE_SEP = None  # e.g. "\t" or ";"

            def read_csv_robust(path: Path) -> pd.DataFrame:
                encodings = ("utf-8", "utf-8-sig", "latin-1")
                last_err = None
                for enc in encodings:
                    try:
                        if FORCE_SEP is not None:
                            return pd.read_csv(path, encoding=enc, sep=FORCE_SEP)
                        return pd.read_csv(path, encoding=enc)
                    except Exception as e:
                        last_err = e
                raise RuntimeError(f"Could not read {path} with {encodings}: {last_err}")

            raw = read_csv_robust(csv_path)
            raw.columns = [str(c).strip().lstrip("\ufeff").lower().replace(" ", "_") for c in raw.columns]

            print("Using:", csv_path)
            print("Shape:", raw.shape)
            print("Columns:", list(raw.columns))
            print(raw.dtypes)
            raw.head(12)
            """
        )
    )

    cells.append(md("## 4) Table quality — nulls, duplicates, size"))

    cells.append(
        code(
            r"""
            null_counts = raw.isna().sum().sort_values(ascending=False)
            if null_counts.max() == 0:
                print("Nulls: none")
            else:
                print("Null counts (non-zero):")
                print(null_counts[null_counts > 0].head(25))

            dup_full = int(raw.duplicated().sum())
            print("Duplicate rows (all columns):", dup_full)
            print(f"DataFrame size (deep): {raw.memory_usage(deep=True).sum() / (1024**2):.2f} MiB")
            """
        )
    )

    cells.append(
        md(
            """
            ## 5) Infer columns (or override)

            Set **`TEXT_COL_OVERRIDE`** / **`LABEL_COL_OVERRIDE`** to a column name from the printed list if inference fails.
            """
        )
    )

    cells.append(
        code(
            r"""
            TEXT_COL_OVERRIDE = None
            LABEL_COL_OVERRIDE = None

            TEXT_CANDS = (
                "text", "message", "sms", "content", "body", "v2", "msg",
                "हिंदी_संदेश", "hindi_text", "sms_text", "tweet", "comment",
            )
            LABEL_CANDS = ("label", "target", "class", "category", "v1", "type")

            def pick_named_col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
                for n in names:
                    if n in df.columns:
                        return n
                return None

            def infer_text_col(df: pd.DataFrame) -> str | None:
                best_c, best_score = None, -1.0
                for c in df.columns:
                    s = df[c]
                    if not (s.dtype == object or str(s.dtype).startswith("string")):
                        continue
                    mean_len = float(s.astype(str).str.len().mean())
                    if mean_len > best_score:
                        best_score, best_c = mean_len, c
                return best_c

            def infer_label_col(df: pd.DataFrame, text_col: str | None) -> str | None:
                for c in df.columns:
                    if c == text_col:
                        continue
                    if df[c].nunique(dropna=False) <= 25:
                        return c
                return None

            text_col = TEXT_COL_OVERRIDE or pick_named_col(raw, TEXT_CANDS) or infer_text_col(raw)
            label_col = LABEL_COL_OVERRIDE or pick_named_col(raw, LABEL_CANDS) or infer_label_col(raw, text_col)

            if text_col is None or label_col is None:
                raise ValueError(
                    f"Inference failed: text_col={text_col!r} label_col={label_col!r}. "
                    f"Columns={list(raw.columns)}"
                )

            print("Text column:", text_col)
            print("Label column:", label_col)
            print("\nRaw label value_counts:")
            print(raw[label_col].value_counts(dropna=False))
            raw[[text_col, label_col]].head(10)
            """
        )
    )

    cells.append(
        md(
            """
            ## 6) Normalize text + map labels → `ham` / `spam`

            Extend **`LABEL_SPAM`** / **`LABEL_HAM`** if you see unmapped values in the error output.

            Dedupes rows with identical **`(text, label_raw)`** after normalization.
            """
        )
    )

    cells.append(
        code(
            r"""
            LABEL_SPAM = {
                "spam", "1", "true", "yes", "y",
                "स्पैम", "स्पम",
            }
            LABEL_HAM = {
                "ham", "0", "false", "no", "n",
                "not_spam", "not spam", "legit", "legitimate",
                "नॉट_स्पैम", "नॉटस्पैम", "हैम",
            }

            def normalize_text_unicode(s) -> str:
                if pd.isna(s):
                    return ""
                t = unicodedata.normalize("NFKC", str(s))
                t = t.replace("\r\n", "\n").replace("\r", "\n").strip()
                t = re.sub(r"\s+", " ", t)
                return t

            def normalize_label_key(s: str) -> str:
                s = unicodedata.normalize("NFKC", str(s)).strip().lower()
                s = re.sub(r"\s+", " ", s)
                return s

            def clean_target(v) -> str | None:
                if pd.isna(v):
                    return None
                raw_s = str(v)
                key = normalize_label_key(raw_s)
                if key in LABEL_SPAM:
                    return "spam"
                if key in LABEL_HAM:
                    return "ham"
                try:
                    x = int(float(key))
                    if x == 1:
                        return "spam"
                    if x == 0:
                        return "ham"
                except ValueError:
                    pass
                kl = key
                if "spam" in kl and "ham" not in kl.split():
                    return "spam"
                if kl == "ham" or kl.endswith(" ham") or kl.startswith("ham "):
                    return "ham"
                if "स्पैम" in raw_s or "स्पम" in raw_s:
                    return "spam"
                return None

            probe = raw[[text_col, label_col]].copy()
            probe.columns = ["text_raw", "label_raw"]
            probe["text"] = probe["text_raw"].map(normalize_text_unicode)
            probe = probe[probe["text"].str.len() > 0]

            before_dedup = len(probe)
            probe = probe.drop_duplicates(subset=["text", "label_raw"]).reset_index(drop=True)
            after_dedup = len(probe)
            print(f"Dedup (text, label_raw): removed {before_dedup - after_dedup}, rows={after_dedup}")

            probe["target"] = probe["label_raw"].map(clean_target)
            bad = probe["target"].isna()
            if bad.any():
                print("Unmapped labels (top):")
                print(probe.loc[bad, "label_raw"].value_counts().head(40))
                raise ValueError("Unmapped labels — extend LABEL_SPAM/LABEL_HAM in this cell.")

            out_df = probe[["text", "target"]].copy()
            assert set(out_df["target"].unique()) <= {"ham", "spam"}

            print(out_df["target"].value_counts())
            print("Total rows:", len(out_df))

            # Show samples without requiring IPython display in all contexts
            rng = np.random.RandomState(42)
            for lbl in ("ham", "spam"):
                sub = out_df[out_df.target == lbl]
                k = min(3, len(sub))
                print(f"\nSample {lbl} (n={k}):")
                for _, row in sub.sample(k, random_state=rng).iterrows():
                    preview = row["text"][:180] + ("…" if len(row["text"]) > 180 else "")
                    print(" -", preview)
            """
        )
    )

    cells.append(md("## 7) EDA — lengths + saved figure"))

    cells.append(
        code(
            r"""
            t = out_df["text"]
            tmp = out_df.assign(
                char_len=t.str.len(),
                devanagari_chars=t.apply(
                    lambda s: sum(1 for c in s if "\u0900" <= c <= "\u097f")
                ),
            )
            print(tmp.groupby("target")["char_len"].describe(percentiles=[0.5, 0.9, 0.99]))
            print("\nDevanagari char count (mean) by target:")
            print(tmp.groupby("target")["devanagari_chars"].mean())

            try:
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(1, 2, figsize=(11, 4))
                vc = tmp["target"].value_counts()
                axes[0].bar(vc.index.astype(str), vc.values, color=["#4c78a8", "#f58518"])
                axes[0].set_title("Class counts")
                axes[0].set_ylabel("rows")

                for lbl, color in [("ham", "#4c78a8"), ("spam", "#f58518")]:
                    sub = tmp.loc[tmp["target"] == lbl, "char_len"]
                    if len(sub) == 0:
                        continue
                    axes[1].hist(sub, bins=40, alpha=0.45, label=lbl, color=color, density=True)
                axes[1].set_title("Text length (characters)")
                axes[1].set_xlabel("char_len")
                axes[1].legend()
                fig.tight_layout()
                fig_path = FIG / "hindi_eda_class_and_length.png"
                fig.savefig(fig_path, dpi=120, bbox_inches="tight")
                plt.show()
                print("Saved:", fig_path)
            except ImportError:
                print("matplotlib not installed; skip figure")
            """
        )
    )

    cells.append(md("## 8) Export CSV + JSON profile"))

    cells.append(
        code(
            r"""
            export_df = out_df[["text", "target"]].copy()
            csv_out = OUT / "hindi_spam_standardized.csv"
            export_df.to_csv(csv_out, index=False, encoding="utf-8")

            # Same text, different labels (training hazard)
            vc_text = export_df.groupby("text")["target"].nunique()
            n_label_conflict = int((vc_text > 1).sum())
            if n_label_conflict:
                print("WARNING: texts with conflicting labels:", n_label_conflict)

            try:
                rel_src = str(csv_path.relative_to(root))
            except ValueError:
                rel_src = str(csv_path)

            profile = {
                "dataset_slug": "onkarbhanarkar/hindi-spam-dataset",
                "environment": ENV_INFO,
                "source_csv_relative": rel_src,
                "source_csv_absolute": str(csv_path.resolve()),
                "use_kaggle_input": USE_KAGGLE_INPUT,
                "inferred_text_col": text_col,
                "inferred_label_col": label_col,
                "overrides": {"text": TEXT_COL_OVERRIDE, "label": LABEL_COL_OVERRIDE},
                "n_rows_exported": int(len(export_df)),
                "dedup_removed_same_text_same_label": int(before_dedup - after_dedup),
                "n_texts_with_conflicting_labels": n_label_conflict,
                "class_counts": export_df["target"].value_counts().to_dict(),
                "label_synonyms": {"spam": sorted(LABEL_SPAM), "ham": sorted(LABEL_HAM)},
                "figures": [str(p.relative_to(OUT)) for p in sorted(FIG.glob("*.png"))],
                "downstream_notes": [
                    "Run §9–10 to train char TF–IDF + calibrated LR and write models/ artifacts.",
                    "For multilingual BERT, add a separate notebook; this export is char n-gram LR.",
                ],
            }
            prof_path = OUT / "hindi_dataset_profile.json"
            prof_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

            print("Wrote:", csv_out)
            print("Wrote:", prof_path)
            """
        )
    )

    cells.append(
        md(
            """
            ## 9) Train — char TF–IDF + calibrated logistic (Week-6–style)

            Same **70% / 15% / 15%** split idea as `scripts/train_scoring_bundle.py`: train on **unicode-normalized** `out_df["text"]` (not the English emoji/slang cleaner).

            - **Vectorizer:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), …)` — works for Devanagari + Roman Hinglish.
            - **Classifier:** `LogisticRegression` + `CalibratedClassifierCV(method="sigmoid")`.
            - **Calibration CV** shrinks automatically if a class is too small for 3 folds.

            Requires **≥ 4 rows per class** (recommended much more) so stratified splits and calibration are stable.
            """
        )
    )

    cells.append(
        code(
            r"""
            import joblib
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, roc_auc_score
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import LabelEncoder

            RANDOM_STATE = 42
            FBETA_SPAM = 2.0
            TFIDF_MAX = 80_000

            X_txt = out_df["text"].values
            le = LabelEncoder()
            y = le.fit_transform(out_df["target"].astype(str))
            class_names = [str(c).lower() for c in le.classes_]
            print("Classes (LabelEncoder order):", class_names, "rows:", len(y))

            vc = out_df["target"].value_counts()
            if vc.min() < 4:
                print("WARNING: smallest class count < 4 — stratify/calibration may fail; collect more data.")

            X_train, X_temp, y_train, y_temp = train_test_split(
                X_txt, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
            )
            print("Train / val / test sizes:", len(X_train), len(X_val), len(X_test))

            min_df = 2 if len(X_train) > 400 else 1
            vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=min_df,
                max_features=TFIDF_MAX,
                sublinear_tf=True,
            )
            Xtr = vec.fit_transform(X_train)

            pos = int((y_train == 1).sum())
            neg = int((y_train == 0).sum())
            cal_cv = min(3, max(2, min(pos, neg)))
            print("CalibratedClassifierCV cv =", cal_cv)

            base = LogisticRegression(
                max_iter=2500,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                solver="saga",
                n_jobs=-1,
            )
            cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cal_cv)
            cal.fit(Xtr, y_train)

            Xva = vec.transform(X_val)
            Xte = vec.transform(X_test)
            p_val = cal.predict_proba(Xva)[:, 1]
            p_test = cal.predict_proba(Xte)[:, 1]
            # LabelEncoder on ["ham","spam"] → ham=0, spam=1; column 1 is P(spam).
            print("Val ROC-AUC:", round(roc_auc_score(y_val, p_val), 4))
            """
        )
    )

    cells.append(
        md(
            """
            ## 10) Threshold (validation Fβ), test metrics, save `joblib` + manifest

            **τ** is chosen on **validation** spam **Fβ** (β = 2, same default spirit as Week 6). The manifest sets **`text_preprocessing`: `unicode_nfkc_whitespace`** so the FastAPI scorer uses Hindi-safe cleaning (see `backend/scorer.py`).
            """
        )
    )

    cells.append(
        code(
            r"""
            best_t, best_f = 0.5, -1.0
            for t in np.linspace(0.05, 0.95, 91):
                pred = (p_val >= t).astype(int)
                f = fbeta_score(y_val, pred, beta=FBETA_SPAM, pos_label=1, zero_division=0)
                if f > best_f:
                    best_f, best_t = f, t
            print("Chosen τ (val):", round(best_t, 4), "val Fβ(spam):", round(best_f, 4))
            print("Test ROC-AUC:", round(roc_auc_score(y_test, p_test), 4))

            pred_test = (p_test >= best_t).astype(int)
            print("\nTest classification report:")
            print(classification_report(y_test, pred_test, target_names=class_names, digits=4))
            print("Test confusion_matrix [ [TN FP] [FN TP] ]:")
            print(confusion_matrix(y_test, pred_test))

            bundle_path = MODEL_DIR / "hindi_calibrated_char_lr.joblib"
            joblib.dump({"vectorizer": vec, "calibrated_lr": cal}, bundle_path)

            manifest = {
                "random_state": RANDOM_STATE,
                "ensemble_w_lr": 1.0,
                "ensemble_w_hf": 0.0,
                "decision_threshold": float(best_t),
                "fbeta_spam": float(FBETA_SPAM),
                "classes": class_names,
                "use_distilbert": False,
                "text_preprocessing": "unicode_nfkc_whitespace",
                "vectorizer": "tfidf_char_wb",
                "char_ngram_range": [3, 5],
                "tfidf_max_features": TFIDF_MAX,
                "tfidf_min_df": min_df,
                "dataset_slug": "onkarbhanarkar/hindi-spam-dataset",
                "note": "Hindi char TF–IDF + calibrated LR from Kaggle_Hindi_Spam_Dataset.ipynb",
            }
            manifest_path = MODEL_DIR / "hindi_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

            metrics = {
                "val_roc_auc": float(roc_auc_score(y_val, p_val)),
                "test_roc_auc": float(roc_auc_score(y_test, p_test)),
                "decision_threshold": float(best_t),
                "val_fbeta_spam_at_threshold": float(best_f),
                "test_classification_report": classification_report(
                    y_test, pred_test, target_names=class_names, output_dict=True, zero_division=0
                ),
                "test_confusion_matrix": confusion_matrix(y_test, pred_test).tolist(),
                "train_val_test_sizes": [int(len(X_train)), int(len(X_val)), int(len(X_test))],
            }
            metrics_path = MODEL_DIR / "hindi_training_metrics.json"
            metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

            print("\nSaved:", bundle_path)
            print("Saved:", manifest_path)
            print("Saved:", metrics_path)
            """
        )
    )

    cells.append(
        md(
            """
            ## 11) Troubleshooting

            - **Wrong table loaded:** change `MULTI_CSV_INDEX` in §3 (multiple CSVs).
            - **All data in one column:** set `FORCE_SEP` to `\\t` or `;` in §3.
            - **Parser/encoding errors:** confirm the file is really CSV; re-save as UTF-8 if needed (loaders try utf-8, utf-8-sig, latin-1).
            - **`Unmapped labels`:** extend `LABEL_SPAM` / `LABEL_HAM` in §6, or set `TEXT_COL_OVERRIDE` / `LABEL_COL_OVERRIDE` in §5.
            - **Training / stratify error:** each class needs enough rows for **train/val/test** (aim for hundreds+). If one class is tiny, collect more data or merge classes carefully.
            - **`kagglehub` download fails offline:** use Kaggle **Add data** and `USE_KAGGLE_INPUT = True` in §2.
            """
        )
    )

    cells.append(
        md(
            """
            ## 12) Handoff checklist — what to send your teammate / Cursor

            From **`/kaggle/working/hindi_spam_export/`** (or `./hindi_spam_export/` locally) — download as Kaggle **Output**:

            1. **`models/hindi_calibrated_char_lr.joblib`** + **`models/hindi_manifest.json`** — wire into the API (`text_preprocessing` must stay **`unicode_nfkc_whitespace`**).
            2. **`models/hindi_training_metrics.json`** — report / slides.
            3. **`hindi_spam_standardized.csv`** — reproducibility / ablations.
            4. **`hindi_dataset_profile.json`** — data provenance.
            5. **`figures/hindi_eda_class_and_length.png`** — optional.

            If anything failed:

            6. Paste **`Columns:`** and raw **`value_counts`** from §5; **`Unmapped labels`** from §6.

            **Privacy:** do not share Kaggle API secrets; files above are enough.
            """
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote", OUT_NB)


if __name__ == "__main__":
    main()
