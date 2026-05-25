"""Token-level attention weights from a saved DistilBERT classifier (for researcher explainability)."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def distilbert_token_highlights(text: str, export_dir: Path, max_length: int = 128) -> dict:
    """Return tokenizer tokens and CLS attention weights (layer-mean, head-mean, last layer)."""
    path = Path(export_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"HF export not found: {path}")
    device = _device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    model.eval()
    enc = tok(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=False,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    att = out.attentions[-1].mean(dim=1)[0]
    scores = att[0].detach().float().cpu().numpy()
    ids = enc["input_ids"][0].tolist()
    tokens = tok.convert_ids_to_tokens(ids)
    s_max = float(scores.max()) or 1.0
    normed = (scores / s_max).tolist()
    return {
        "tokens": [
            {"token": t, "attention": float(w), "highlight": float(n)}
            for t, w, n in zip(tokens, scores.tolist(), normed)
        ]
    }
