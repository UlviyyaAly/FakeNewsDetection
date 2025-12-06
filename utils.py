from __future__ import annotations
import json, os, re, string
from typing import Any, Dict, Iterable, List
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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

def tokenize(texts: Iterable[str]) -> List[List[str]]:
    return [t.split() for t in texts]

def doc_avg_vector(tokens: List[str], kv, dim: int) -> np.ndarray:
    vs = [kv[w] for w in tokens if w in kv]
    if not vs: return np.zeros(dim, dtype=np.float32)
    return np.mean(np.stack(vs, axis=0), axis=0)

def batch_doc_avg_matrix(docs: List[List[str]], kv, dim: int) -> np.ndarray:
    return np.stack([doc_avg_vector(t, kv, dim) for t in docs], axis=0)

def save_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def compute_metrics(y_true, y_pred, average: str) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)
    return {"accuracy": acc, "precision": float(p), "recall": float(r), "f1": float(f1)}
