const API_BASE = ""; // same origin when served from FastAPI

const $ = (id) => document.getElementById(id);

async function refreshHealth() {
  const el = $("health");
  try {
    const r = await fetch(`${API_BASE}/api/health`);
    const j = await r.json();
    if (j.model_loaded) {
      const hf = j.distilbert_loaded ? " + DistilBERT" : " (LR only)";
      el.textContent = "API ready — model loaded" + hf + ".";
      el.className = "health ok";
    } else {
      el.textContent =
        "API up — model missing. Run: python scripts/train_scoring_bundle.py";
      el.className = "health bad";
    }
  } catch (e) {
    el.textContent = "Cannot reach API. Start: python -m uvicorn backend.main:app --reload";
    el.className = "health bad";
  }
}

function showResult(data) {
  const sec = $("result");
  const pill = $("pill-label");
  const err = $("error");
  sec.classList.remove("hidden");
  err.classList.add("hidden");
  err.textContent = "";

  pill.textContent = data.label.toUpperCase();
  pill.className = "pill " + (data.label === "spam" ? "spam" : "ham");
  $("prob").textContent = data.probability_spam.toFixed(4);
  $("thr").textContent = Number(data.decision_threshold).toFixed(4);

  const rowLr = $("row-lr");
  const rowHf = $("row-hf");
  if (data.probability_spam_lr != null && data.probability_spam_lr !== undefined) {
    rowLr.classList.remove("hidden");
    $("prob-lr").textContent = Number(data.probability_spam_lr).toFixed(4);
  } else {
    rowLr.classList.add("hidden");
  }
  if (data.probability_spam_hf != null && data.probability_spam_hf !== undefined) {
    rowHf.classList.remove("hidden");
    $("prob-hf").textContent = Number(data.probability_spam_hf).toFixed(4);
  } else {
    rowHf.classList.add("hidden");
  }

  const prev = data.clean_text
    ? `Cleaned preview: ${data.clean_text.slice(0, 280)}${data.clean_text.length > 280 ? "…" : ""}`
    : "";
  $("clean-preview").textContent = prev + (data.model_note ? ` · ${data.model_note}` : "");
}

function showError(msg) {
  const sec = $("result");
  const err = $("error");
  sec.classList.remove("hidden");
  err.classList.remove("hidden");
  err.textContent = msg;
}

$("btn-score").addEventListener("click", async () => {
  const text = $("sms").value;
  try {
    const r = await fetch(`${API_BASE}/api/score`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!r.ok) {
      const body = await r.json().catch(() => ({}));
      const detail = body.detail;
      const msg =
        typeof detail === "object" && detail?.message
          ? detail.message
          : typeof detail === "string"
            ? detail
            : r.statusText;
      showError(msg);
      return;
    }
    const data = await r.json();
    showResult(data);
  } catch (e) {
    showError(String(e.message || e));
  }
});

$("btn-clear").addEventListener("click", () => {
  $("sms").value = "";
  $("result").classList.add("hidden");
});

refreshHealth();
