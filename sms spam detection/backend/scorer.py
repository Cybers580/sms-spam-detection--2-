"""Load Week 6–style joblib bundle + manifest; optional DistilBERT ensemble."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from src.sms_scoring_text import clean_sms_for_week6_bundle, clean_text_for_hindi_char_bundle


@dataclass
class Manifest:
    decision_threshold: float
    classes: list[str]
    use_distilbert: bool
    raw: dict

    @classmethod
    def from_path(cls, path: Path) -> Manifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        classes = [str(c).lower() for c in data.get("classes", ["ham", "spam"])]
        thr = float(data.get("decision_threshold", 0.5))
        return cls(
            decision_threshold=thr,
            classes=classes,
            use_distilbert=bool(data.get("use_distilbert", False)),
            raw=data,
        )


def _pick_torch_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ScoringService:
    """Scores using calibrated LR; blends with DistilBERT when export dir is available."""

    def __init__(
        self,
        bundle_path: Path,
        manifest_path: Path,
        hf_export_dir: Path | None = None,
        hf_max_length: int = 128,
    ):
        self.bundle_path = bundle_path
        self.manifest_path = manifest_path
        self.hf_export_dir_override = hf_export_dir
        self.hf_max_length = hf_max_length
        self._bundle: dict | None = None
        self._manifest: Manifest | None = None
        self._spam_index: int = 1
        self._w_lr: float = 1.0
        self._w_hf: float = 0.0
        self._device = None
        self._hf_model = None
        self._hf_tok = None
        self.hf_ready: bool = False

    @property
    def is_ready(self) -> bool:
        return (
            self.bundle_path.is_file()
            and self.manifest_path.is_file()
            and self._bundle is not None
            and self._manifest is not None
        )

    def _resolve_hf_dir(self) -> Path | None:
        if self.hf_export_dir_override is not None:
            p = self.hf_export_dir_override.resolve()
            if p.is_dir():
                return p
        data = self._manifest.raw if self._manifest else {}
        for key in ("hf_export_dir", "distilbert_path"):
            raw = data.get(key)
            if not raw:
                continue
            p = Path(str(raw)).expanduser()
            if not p.is_absolute():
                p = (self.manifest_path.parent / p).resolve()
            else:
                p = p.resolve()
            if p.is_dir():
                return p
        sibling = self.manifest_path.parent / "distilbert_w6_export"
        if sibling.is_dir():
            return sibling.resolve()
        return None

    def _load_hf(self) -> None:
        self.hf_ready = False
        self._hf_model = self._hf_tok = self._device = None
        if not self._manifest.use_distilbert:
            return
        hf_dir = self._resolve_hf_dir()
        if hf_dir is None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            return

        self._device = _pick_torch_device()
        try:
            self._hf_tok = AutoTokenizer.from_pretrained(str(hf_dir))
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(str(hf_dir))
            self._hf_model.to(self._device)
            self._hf_model.eval()
            self.hf_ready = True
        except Exception:
            self._hf_model = self._hf_tok = self._device = None
            self.hf_ready = False

    def _hf_proba_spam(self, texts: list[str]) -> np.ndarray:
        import torch

        assert self._hf_tok is not None and self._hf_model is not None and self._device is not None
        out: list[float] = []
        bs = 8
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                enc = self._hf_tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.hf_max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = self._hf_model(**enc).logits
                pr = torch.softmax(logits, -1)[:, 1].detach().cpu().numpy()
                out.extend(float(x) for x in pr)
        return np.array(out, dtype=np.float64)

    def load(self) -> None:
        if not self.bundle_path.is_file():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self._bundle = joblib.load(self.bundle_path)
        self._manifest = Manifest.from_path(self.manifest_path)
        if "spam" in self._manifest.classes:
            self._spam_index = self._manifest.classes.index("spam")
        else:
            self._spam_index = 1

        self._w_lr = float(self._manifest.raw.get("ensemble_w_lr", 1.0))
        self._w_hf = float(self._manifest.raw.get("ensemble_w_hf", 0.0))
        s = self._w_lr + self._w_hf
        if s > 0:
            self._w_lr /= s
            self._w_hf /= s

        self._load_hf()
        if self._manifest.use_distilbert and self._w_hf > 0 and not self.hf_ready:
            self._w_lr, self._w_hf = 1.0, 0.0

    def ensure_loaded(self) -> None:
        if self._bundle is None or self._manifest is None:
            self.load()

    def _preprocess_text(self, raw_text: str) -> str:
        assert self._manifest is not None
        mode = str(self._manifest.raw.get("text_preprocessing", "week6_english")).lower()
        if mode in ("unicode_nfkc_whitespace", "hindi_unicode"):
            return clean_text_for_hindi_char_bundle(raw_text)
        return clean_sms_for_week6_bundle(raw_text)

    def score(self, raw_text: str) -> dict:
        self.ensure_loaded()
        assert self._bundle is not None and self._manifest is not None

        vec = self._bundle["vectorizer"]
        cal = self._bundle["calibrated_lr"]

        clean = self._preprocess_text(raw_text)
        if not clean:
            return {
                "label": "ham",
                "probability_spam": 0.0,
                "probability_spam_lr": 0.0,
                "probability_spam_hf": None,
                "decision_threshold": self._manifest.decision_threshold,
                "classes_order": self._manifest.classes,
                "clean_text": "",
                "note": "empty_after_cleaning",
                "model_note": None,
            }

        X = vec.transform([clean])
        proba_lr_row = cal.predict_proba(X)[0]
        p_lr = float(proba_lr_row[self._spam_index])

        p_hf = None
        if self.hf_ready:
            p_hf = float(self._hf_proba_spam([clean])[0])
            p_spam = self._w_lr * p_lr + self._w_hf * p_hf
            note = (
                f"Ensemble: {self._w_lr:.3f}×LR + {self._w_hf:.3f}×DistilBERT "
                f"(device={self._device})."
            )
        else:
            p_spam = p_lr
            note = "LR+calibration only (DistilBERT folder or deps missing)."

        is_spam = p_spam >= self._manifest.decision_threshold
        label = "spam" if is_spam else "ham"

        return {
            "label": label,
            "probability_spam": round(p_spam, 6),
            "probability_spam_lr": round(p_lr, 6),
            "probability_spam_hf": None if p_hf is None else round(p_hf, 6),
            "decision_threshold": self._manifest.decision_threshold,
            "classes_order": self._manifest.classes,
            "clean_text": clean[:500],
            "model_note": note,
        }


def try_load_scorer(
    bundle_path: Path,
    manifest_path: Path,
    hf_export_dir: Path | None = None,
) -> ScoringService | None:
    if not bundle_path.is_file() or not manifest_path.is_file():
        return None
    s = ScoringService(bundle_path, manifest_path, hf_export_dir=hf_export_dir)
    try:
        s.load()
    except Exception:
        return None
    return s
