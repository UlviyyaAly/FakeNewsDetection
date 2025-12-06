# plots.py  — ROC/PR/CM/Calibration/Threshold/SVM-topwords (sklearn calibration fix + defaults)
from __future__ import annotations
import os, json, argparse, numpy as np, pandas as pd
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
# Why: bazı sklearn sürümlerinde calibration_curve, metrics altında değildir
try:
    from sklearn.calibration import calibration_curve  # preferred
except Exception:
    calibration_curve = None  # fallback: skip calibration plot

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import joblib
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- lightweight text utils (niye: bağımsız script) ---
import re, string
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_HTML = re.compile(r"<.*?>")
_NUM = re.compile(r"\b\d+\b")
_EMOJI = re.compile("[" 
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE)
_PUNCT = str.maketrans("", "", string.punctuation)

def clean_text(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.strip()
    s = _HTML.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _EMOJI.sub(" ", s)
    s = s.lower()
    s = _NUM.sub(" ", s)
    s = s.translate(_PUNCT)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize_list(texts: List[str]) -> List[List[str]]:
    return [t.split() for t in texts]

def doc_avg_vector(tokens: List[str], kv, dim: int) -> np.ndarray:
    vs = [kv[w] for w in tokens if w in kv]
    if not vs: return np.zeros(dim, dtype=np.float32)
    return np.mean(np.stack(vs, axis=0), axis=0)

def ensure_dirs(path: str):
    os.makedirs(path, exist_ok=True)

# --- veri/artefakt yükleme ---
def load_data_split(path, text_col, label_col, seed=42) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, LabelEncoder]:
    df = None
    for enc in ("utf-8","utf-8-sig","cp1252","latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc); break
        except Exception:
            pass
    if df is None: raise RuntimeError(f"CSV okunamadı: {path}")
    assert text_col in df.columns and label_col in df.columns, f"Kolon yok: {text_col}, {label_col}"

    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str)
    df["clean"] = df[text_col].apply(clean_text)
    df = df[df["clean"].str.len()>0].reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).values)
    X = df["clean"].values

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    return pd.Series(X_tr), pd.Series(X_va), pd.Series(X_te), pd.Series(y_tr), pd.Series(y_va), pd.Series(y_te), le

def load_artifacts(models_dir: str):
    paths = {
        "svm": os.path.join(models_dir, "svm_tfidf.joblib"),
        "rf": os.path.join(models_dir, "rf_w2v.joblib"),
        "w2v": os.path.join(models_dir, "w2v.model"),
        "cnn": os.path.join(models_dir, "cnn_fasttext.h5"),
        "tok": os.path.join(models_dir, "keras_tokenizer.joblib"),
        "le":  os.path.join(models_dir, "label_encoder.joblib"),
    }
    art = {}
    if os.path.exists(paths["svm"]): art["svm"] = joblib.load(paths["svm"])
    if os.path.exists(paths["rf"]):  art["rf"]  = joblib.load(paths["rf"])
    if os.path.exists(paths["w2v"]): art["w2v"] = Word2Vec.load(paths["w2v"])
    if os.path.exists(paths["cnn"]): art["cnn"] = load_model(paths["cnn"])
    if os.path.exists(paths["tok"]): art["tok"] = joblib.load(paths["tok"])
    if os.path.exists(paths["le"]):  art["le"]  = joblib.load(paths["le"])
    return art

# --- tahmin/proba ---
def predict_scores(art: Dict, X_te: pd.Series) -> Dict[str, np.ndarray]:
    out = {}
    # SVM
    if "svm" in art:
        model = art["svm"]["pipeline"]
        if hasattr(model, "predict_proba"):
            out["svm"] = model.predict_proba(X_te.values)[:,1]
        elif hasattr(model, "decision_function"):
            from scipy.special import expit
            out["svm"] = expit(model.decision_function(X_te.values))
        else:
            out["svm"] = (model.predict(X_te.values).astype(int)).astype(float)
    # RF
    if "rf" in art and "w2v" in art:
        dim = art["rf"]["vector_size"]
        tokens = tokenize_list(X_te.values)
        M = np.stack([doc_avg_vector(t, art["w2v"].wv, dim) for t in tokens], axis=0)
        if hasattr(art["rf"]["model"], "predict_proba"):
            out["rf"] = art["rf"]["model"].predict_proba(M)[:,1]
        else:
            out["rf"] = art["rf"]["model"].predict(M).astype(float)
    # CNN
    if "cnn" in art and "tok" in art:
        seq = art["tok"].texts_to_sequences(X_te.values.tolist())
        pad = pad_sequences(seq, maxlen=64, padding="post", truncating="post")
        p = art["cnn"].predict(pad, verbose=0)
        out["cnn"] = p.ravel() if p.shape[-1]==1 else p[:,1]
    return out

# --- metrik yardımcıları ---
def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, thr=0.5) -> Dict[str, float]:
    y_pred = (y_score >= thr).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

# --- çizimler (yalnız matplotlib) ---
def plot_class_dist(y: np.ndarray, outdir: str):
    ensure_dirs(outdir)
    vals, cnts = np.unique(y, return_counts=True)
    plt.figure()
    plt.bar([str(v) for v in vals], cnts)
    plt.title("Sınıf Dağılımı (Test)")
    plt.xlabel("Sınıf"); plt.ylabel("Adet")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "class_distribution_test.png")); plt.close()

def plot_length_hist(X: pd.Series, outdir: str):
    ensure_dirs(outdir)
    lengths_char = [len(t) for t in X.values]
    lengths_tok = [len(t.split()) for t in X.values]
    plt.figure(); plt.hist(lengths_char, bins=40); plt.title("Metin Uzunluğu (Karakter)")
    plt.xlabel("Karakter"); plt.ylabel("Frekans"); plt.tight_layout()
    plt.savefig(os.path.join(outdir, "length_hist_chars.png")); plt.close()
    plt.figure(); plt.hist(lengths_tok, bins=40); plt.title("Metin Uzunluğu (Kelime)")
    plt.xlabel("Kelime"); plt.ylabel("Frekans"); plt.tight_layout()
    plt.savefig(os.path.join(outdir, "length_hist_tokens.png")); plt.close()

def plot_confusion(y_true: np.ndarray, y_score: np.ndarray, name: str, outdir: str, thr=0.5):
    ensure_dirs(outdir)
    y_pred = (y_score >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Karışıklık Matrisi — {name.upper()}")
    plt.xlabel("Tahmin"); plt.ylabel("Gerçek")
    for (i,j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"cm_{name}.png")); plt.close()

def plot_roc(models_scores: Dict[str, np.ndarray], y_true: np.ndarray, outdir: str):
    ensure_dirs(outdir)
    plt.figure()
    for name, scores in models_scores.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        r = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name.upper()} (AUC={r:.3f})")
    plt.plot([0,1],[0,1], linestyle="--")
    plt.title("ROC Eğrisi")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "roc_all.png")); plt.close()

def plot_pr(models_scores: Dict[str, np.ndarray], y_true: np.ndarray, outdir: str):
    ensure_dirs(outdir)
    plt.figure()
    for name, scores in models_scores.items():
        p, r, _ = precision_recall_curve(y_true, scores)
        ap = auc(r, p)
        plt.plot(r, p, label=f"{name.upper()} (AP~{ap:.3f})")
    plt.title("Precision-Recall Eğrisi")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pr_all.png")); plt.close()

def plot_calibration(models_scores: Dict[str, np.ndarray], y_true: np.ndarray, outdir: str, n_bins=10):
    if calibration_curve is None:
        print("[skip] calibration_curve yok; kalibrasyon grafiği atlandı.")
        return
    ensure_dirs(outdir)
    plt.figure()
    for name, scores in models_scores.items():
        prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=n_bins, strategy="uniform")
        plt.plot(prob_pred, prob_true, marker="o", label=name.upper())
    plt.plot([0,1],[0,1], linestyle="--")
    plt.title("Kalibrasyon (Reliability) Diyagramı")
    plt.xlabel("Tahmin Olasılığı (bin ort.)"); plt.ylabel("Gerçek Pozitif Oranı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "calibration.png")); plt.close()

def plot_threshold_sweep(y_true: np.ndarray, models_scores: Dict[str, np.ndarray], outdir: str):
    ensure_dirs(outdir)
    ths = np.linspace(0.05, 0.95, 19)
    for metric in ("precision","recall","f1"):
        plt.figure()
        for name, scores in models_scores.items():
            vals = []
            for t in ths:
                y_pred = (scores >= t).astype(int)
                if metric=="precision":
                    v = precision_score(y_true, y_pred, zero_division=0)
                elif metric=="recall":
                    v = recall_score(y_true, y_pred, zero_division=0)
                else:
                    v = f1_score(y_true, y_pred, zero_division=0)
                vals.append(v)
            plt.plot(ths, vals, label=name.upper())
        plt.title(f"Eşik Süpürme — {metric.capitalize()}")
        plt.xlabel("Threshold"); plt.ylabel(metric.capitalize())
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"threshold_{metric}.png")); plt.close()

def plot_svm_top_words(art: Dict, top_k=20, outdir: str = "reports/plots"):
    if "svm" not in art: return
    pipe = art["svm"]["pipeline"]
    try:
        vec = pipe.named_steps["tfidf"]
        cls = pipe.named_steps["svm"]
        coefs = []
        if hasattr(cls, "calibrated_classifiers_"):
            for cc in cls.calibrated_classifiers_:
                est = getattr(cc, "base_estimator", None) or getattr(cc, "estimator", None)
                if hasattr(est, "coef_"):
                    coefs.append(est.coef_.ravel())
        if not coefs: return
        coef = np.mean(np.stack(coefs, axis=0), axis=0)
        vocab = vec.get_feature_names_out()
        idx_pos = np.argsort(coef)[-top_k:][::-1]
        idx_neg = np.argsort(coef)[:top_k]

        plt.figure(figsize=(10,6))
        plt.barh(range(top_k), coef[idx_pos][::-1]); plt.yticks(range(top_k), vocab[idx_pos][::-1])
        plt.title("SVM — En Pozitif 20 Terim"); plt.tight_layout()
        plt.savefig(os.path.join(outdir, "svm_top_pos.png")); plt.close()

        plt.figure(figsize=(10,6))
        plt.barh(range(top_k), coef[idx_neg]); plt.yticks(range(top_k), vocab[idx_neg])
        plt.title("SVM — En Negatif 20 Terim"); plt.tight_layout()
        plt.savefig(os.path.join(outdir, "svm_top_neg.png")); plt.close()
    except Exception:
        return  # Why: bazı sklearn sürümlerinde iç estimatöre erişim farklı olabilir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Twitter Analysis.csv")
    ap.add_argument("--text_col", default="tweet")
    ap.add_argument("--label_col", default="majority_target")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir = "reports/plots"
    ensure_dirs(outdir)

    X_tr, X_va, X_te, y_tr, y_va, y_te, le = load_data_split(args.data, args.text_col, args.label_col, seed=args.seed)
    art = load_artifacts(args.models_dir)
    scores = predict_scores(art, X_te)

    metrics = {}
    for name, s in scores.items():
        metrics[name] = compute_metrics(y_te.values, s, thr=0.5)
    ensure_dirs("reports")
    with open(os.path.join("reports", "metrics_recomputed.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_class_dist(y_te.values, outdir)
    plot_length_hist(X_te, outdir)
    for name, s in scores.items():
        plot_confusion(y_te.values, s, name, outdir, 0.5)
    if scores:
        plot_roc(scores, y_te.values, outdir)
        plot_pr(scores, y_te.values, outdir)
        plot_calibration(scores, y_te.values, outdir)
        plot_threshold_sweep(y_te.values, scores, outdir)
    plot_svm_top_words(art, top_k=20, outdir=outdir)

    print(f"[OK] Grafikler: {outdir}")
    for fn in sorted(os.listdir(outdir)):
        print(" -", fn)

if __name__ == "__main__":
    main()
