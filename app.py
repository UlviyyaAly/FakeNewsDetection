from __future__ import annotations
import os, joblib, json, numpy as np
from flask import Flask, request, render_template_string
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from scipy.special import expit
from utils import clean_text, doc_avg_vector, load_json

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
ENV_THRESH = float(os.environ.get("THRESH", "0.5"))
MAX_LEN = int(os.environ.get("MAX_LEN", "64"))

SVM_PATH = os.path.join(MODELS_DIR, "svm_tfidf.joblib")
RF_PATH  = os.path.join(MODELS_DIR, "rf_w2v.joblib")
W2V_PATH = os.path.join(MODELS_DIR, "w2v.model")
CNN_PATH = os.path.join(MODELS_DIR, "cnn_fasttext.h5")
TOK_PATH = os.path.join(MODELS_DIR, "keras_tokenizer.joblib")
LBL_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

art = {}
if os.path.exists(SVM_PATH): art["svm"] = joblib.load(SVM_PATH)
if os.path.exists(RF_PATH):  art["rf"]  = joblib.load(RF_PATH)
if os.path.exists(W2V_PATH): art["w2v"] = Word2Vec.load(W2V_PATH)
if os.path.exists(CNN_PATH): art["cnn"] = load_model(CNN_PATH)
if os.path.exists(TOK_PATH): art["tok"] = joblib.load(TOK_PATH)
if os.path.exists(LBL_PATH): art["le"]  = joblib.load(LBL_PATH)
LABELS = list(art["le"].classes_) if "le" in art else ["0","1"]
metrics_blob = load_json(METRICS_PATH)
device_info = metrics_blob.get("device", {"dml":0,"cuda":0})
avg_type = metrics_blob.get("average","binary")

app = Flask(__name__)

HTML = """
<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Truthseeker — GPU-aware + Metrics</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto;max-width:1000px;margin:0 auto;padding:24px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.card{border:1px solid #ddd;border-radius:12px;padding:14px}
textarea{width:100%;min-height:120px;border:1px solid #bbb;border-radius:8px;padding:10px}
button{padding:10px 16px;border:0;border-radius:8px;background:#111;color:#fff;cursor:pointer}
.small{font-size:12px;color:#666}
.pred{font-size:18px;font-weight:700;margin:6px 0}
.badge{display:inline-block;padding:2px 8px;border:1px solid #ddd;border-radius:999px;margin-right:6px}
.range-row{display:flex;align-items:center;gap:12px;margin-top:8px}
input[type=range]{width:260px}
.val{font-variant-numeric:tabular-nums}
h3{margin:8px 0}
</style>
<script>function syncLabel(el){ document.getElementById('thval').textContent = Number(el.value).toFixed(2); }</script>
</head><body>
<h2>Truthseeker — GPU-aware</h2>
<div class="small">Device: CUDA={{dev.cuda}}, DML={{dev.dml}} · Average={{avg}}</div>

<form method="POST" action="/predict" style="margin-top:10px">
  <div class="range-row">
    <label for="thresh" class="small">Threshold:</label>
    <input type="range" id="thresh" name="thresh" min="0" max="1" step="0.01" value="{{ thresh }}" oninput="syncLabel(this)">
    <span class="badge val" id="thval">{{ "%.2f"|format(thresh) }}</span>
  </div>
  <textarea name="text" placeholder="Type a tweet...">{{ preset_text or "" }}</textarea>
  <div style="margin-top:10px"><button type="submit">Analyze</button></div>
</form>

{% if results %}
<div class="grid" style="margin-top:12px">
  <div class="card">
    <div class="small">SVM (TF-IDF, calibrated)</div>
    <div class="pred">{{ results.svm.label }} <span class="small">[p1={{ results.svm.p1 }}, p0={{ results.svm.p0 }}]</span></div>
    <div class="small">status: {{ results.svm.status }}</div>
  </div>
  <div class="card">
    <div class="small">RandomForest (Word2Vec)</div>
    <div class="pred">{{ results.rf.label }} <span class="small">[p1={{ results.rf.p1 }}, p0={{ results.rf.p0 }}]</span></div>
    <div class="small">status: {{ results.rf.status }}</div>
  </div>
  <div class="card">
    <div class="small">CNN (FastText)</div>
    <div class="pred">{{ results.cnn.label }} <span class="small">[p1={{ results.cnn.p1 }}, p0={{ results.cnn.p0 }}]</span></div>
    <div class="small">status: {{ results.cnn.status }}</div>
  </div>
</div>

<div class="card" style="margin-top:12px">
  <div class="small">Ensemble (majority vote)</div>
  <div class="pred">{{ results.ensemble.label }}</div>
  <div class="small">Votes: {{ results.ensemble.votes }}</div>
</div>
{% endif %}

<h3>Model Metrics</h3>
<div class="grid">
  {% for m in ["svm","rf","cnn"] %}
  <div class="card">
    <div class="small" style="font-weight:700;text-transform:uppercase">{{ m }}</div>
    <div class="small">VAL — acc: {{ metrics[m+"_val"].accuracy | default("n/a") }}, p: {{ metrics[m+"_val"].precision | default("n/a") }}, r: {{ metrics[m+"_val"].recall | default("n/a") }}, f1: {{ metrics[m+"_val"].f1 | default("n/a") }}</div>
    <div class="small">TEST — acc: {{ metrics[m+"_test"].accuracy | default("n/a") }}, p: {{ metrics[m+"_test"].precision | default("n/a") }}, r: {{ metrics[m+"_test"].recall | default("n/a") }}, f1: {{ metrics[m+"_test"].f1 | default("n/a") }}</div>
  </div>
  {% endfor %}
</div>

<div class="small" style="margin-top:16px">Loaded:
  SVM {{ 'ok' if has.svm else 'missing' }} · RF {{ 'ok' if has.rf else 'missing' }} ·
  W2V {{ 'ok' if has.w2v else 'missing' }} · CNN {{ 'ok' if has.cnn else 'missing' }} ·
  Tokenizer {{ 'ok' if has.tok else 'missing' }} · Labels {{ 'ok' if has.le else 'missing' }}
</div>
</body></html>
"""

def _fmt_bin(p1: float, labels, thresh: float):
    p1 = float(p1); p0 = 1.0 - p1
    idx = 1 if p1 >= thresh else 0
    return (labels[idx] if idx<len(labels) else str(idx)), p1, p0

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML, results=None, thresh=ENV_THRESH, preset_text="", metrics=metrics_blob, avg=avg_type, dev=device_info, has={
        "svm":"svm" in art, "rf":"rf" in art, "w2v":"w2v" in art, "cnn":"cnn" in art, "tok":"tok" in art, "le":"le" in art
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        thresh = float(request.form.get("thresh", ENV_THRESH))
        thresh = max(0.0, min(1.0, thresh))
    except Exception: thresh = ENV_THRESH
    text = (request.form.get("text") or "").strip()
    cleaned = clean_text(text)
    if not cleaned:
        empty = {"label":"n/a","p1":"n/a","p0":"n/a","status":"skip"}
        return render_template_string(HTML, results={"svm":empty,"rf":empty,"cnn":empty,"ensemble":{"label":"n/a","votes":[]}}, thresh=thresh, preset_text=text, metrics=metrics_blob, avg=avg_type, dev=device_info, has={
            "svm":"svm" in art, "rf":"rf" in art, "w2v":"w2v" in art, "cnn":"cnn" in art, "tok":"tok" in art, "le":"le" in art
        })

    tokens = cleaned.split()

    # SVM
    if "svm" in art:
        try:
            model = art["svm"]["pipeline"]
            if hasattr(model, "predict_proba"):
                p1 = float(model.predict_proba([cleaned])[0][1])
            elif hasattr(model, "decision_function"):
                p1 = float(expit(model.decision_function([cleaned])[0]))
            else:
                p1 = 1.0 if int(model.predict([cleaned])[0])==1 else 0.0
            lab, p1v, p0v = _fmt_bin(p1, LABELS, thresh)
            svm_res = {"label": lab, "p1": f"{p1v:.3f}", "p0": f"{p0v:.3f}", "status":"ok"}
        except Exception as e:
            svm_res = {"label":"error","p1":"n/a","p0":"n/a","status":f"err: {e}"}
    else:
        svm_res = {"label":"n/a","p1":"n/a","p0":"n/a","status":"model missing"}

    # RF
    if "rf" in art and "w2v" in art:
        try:
            dim = art["rf"]["vector_size"]
            vec = doc_avg_vector(tokens, art["w2v"].wv, dim).reshape(1,-1)
            if hasattr(art["rf"]["model"], "predict_proba"):
                proba = art["rf"]["model"].predict_proba(vec)[0]
                p1rf = float(proba[1]) if len(proba)==2 else float(np.max(proba))
            else:
                p1rf = 1.0 if int(art["rf"]["model"].predict(vec)[0])==1 else 0.0
            lab, p1v, p0v = _fmt_bin(p1rf, LABELS, thresh)
            rf_res = {"label": lab, "p1": f"{p1v:.3f}", "p0": f"{p0v:.3f}", "status":"ok"}
        except Exception as e:
            rf_res = {"label":"error","p1":"n/a","p0":"n/a","status":f"err: {e}"}
    else:
        rf_res = {"label":"n/a","p1":"n/a","p0":"n/a","status":"model/w2v missing"}

    # CNN
    if "cnn" in art and "tok" in art:
        try:
            seq = art["tok"].texts_to_sequences([cleaned])
            pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
            out = art["cnn"].predict(pad, verbose=0)
            p1cnn = float(out.ravel()[0]) if out.shape[-1]==1 else float(out[0][1])
            lab, p1v, p0v = _fmt_bin(p1cnn, LABELS, thresh)
            cnn_res = {"label": lab, "p1": f"{p1v:.3f}", "p0": f"{p0v:.3f}", "status":"ok"}
        except Exception as e:
            cnn_res = {"label":"error","p1":"n/a","p0":"n/a","status":f"err: {e}"}
    else:
        cnn_res = {"label":"n/a","p1":"n/a","p0":"n/a","status":"model/tokenizer missing"}

    votes = [r["label"] for r in (svm_res, rf_res, cnn_res) if r["label"] not in ("n/a","error")]
    if votes:
        vals, cnts = np.unique(votes, return_counts=True)
        ens = vals[np.argmax(cnts)]
    else:
        ens = "n/a"

    results = {"svm":svm_res,"rf":rf_res,"cnn":cnn_res,"ensemble":{"label":ens,"votes":votes}}
    return render_template_string(HTML, results=results, thresh=thresh, preset_text=text, metrics=metrics_blob, avg=avg_type, dev=device_info, has={
        "svm":"svm" in art, "rf":"rf" in art, "w2v":"w2v" in art, "cnn":"cnn" in art, "tok":"tok" in art, "le":"le" in art
    })

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT","5000")))