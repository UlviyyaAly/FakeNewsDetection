# train.py — PATCH for Calibrated SVM (version-safe)

from __future__ import annotations
import os, argparse, warnings, joblib, numpy as np, pandas as pd
from typing import Optional
from sklearn import __version__ as skl_version
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from gensim.models import Word2Vec, FastText as GFastText
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models, callbacks, optimizers
from utils import clean_text, tokenize, batch_doc_avg_matrix, compute_metrics, save_json

warnings.filterwarnings("ignore")

# ---------------- FIXED: version-safe calibrated SVM ----------------
def build_svm_calibrated() -> Pipeline:
    """
    sk-learn >=1.4: CalibratedClassifierCV(estimator=...)
    sk-learn <=1.3: CalibratedClassifierCV(base_estimator=...)
    """
    base = LinearSVC(C=1.0, class_weight="balanced")
    try:
        # Prefer new API
        cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)
    except TypeError:
        # Fallback to old API
        cal = CalibratedClassifierCV(base_estimator=base, method="sigmoid", cv=5)

    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=100_000, min_df=2)),
        ("svm", cal)
    ])

# ---------------- rest of your existing train.py stays the same ----------------
def detect_device() -> dict:
    dml = tf.config.list_physical_devices("DML")
    gpus = tf.config.list_physical_devices("GPU")
    return {"dml": len(dml), "cuda": len(gpus)}

def load_data(path: str, text_col: str, label_col: str, limit: Optional[int]) -> pd.DataFrame:
    for enc in ("utf-8","utf-8-sig","cp1252","latin-1"):
        try: df = pd.read_csv(path, encoding=enc); break
        except Exception: df=None
    if df is None: raise RuntimeError(f"Cannot read CSV: {path}")
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Missing columns: {text_col}, {label_col}.")
    df = df[[text_col, label_col]].rename(columns={text_col:"text", label_col:"label"})
    df["text"] = df["text"].astype(str)
    df = df.dropna(subset=["text","label"])
    if limit and len(df) > limit: df = df.sample(limit, random_state=42)
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len()>0].reset_index(drop=True)
    return df

def train_w2v_rf(train_tokens, y_train, vector_size=300, window=5, min_count=2, n_estimators=300):
    w2v = Word2Vec(sentences=train_tokens, vector_size=vector_size, window=window, min_count=min_count,
                   workers=os.cpu_count() or 1, sg=1, negative=10, epochs=10, seed=42)
    X_train = batch_doc_avg_matrix(train_tokens, w2v.wv, vector_size)
    rf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, class_weight="balanced", random_state=42)
    rf.fit(X_train, y_train)
    return w2v, rf

def build_cnn(vocab_size: int, emb_dim: int, max_len: int, emb_matrix: Optional[np.ndarray], n_classes: int):
    inp = layers.Input(shape=(max_len,), dtype="int32")
    emb = layers.Embedding(vocab_size, emb_dim, input_length=max_len)(inp) if emb_matrix is None \
        else layers.Embedding(vocab_size, emb_dim, weights=[emb_matrix], input_length=max_len, trainable=True)(inp)
    x = layers.Conv1D(256, 3, activation="relu")(emb)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    if n_classes==2:
        out = layers.Dense(1, activation="sigmoid")(x); loss="binary_crossentropy"
    else:
        out = layers.Dense(n_classes, activation="softmax")(x); loss="sparse_categorical_crossentropy"
    m = models.Model(inp,out)
    m.compile(optimizer=optimizers.Adam(2e-4), loss=loss, metrics=["accuracy"])
    return m

def build_emb_matrix(tok: Tokenizer, kv, emb_dim: int, vocab_size: int) -> np.ndarray:
    mat = np.random.normal(0,0.05,(vocab_size, emb_dim)).astype(np.float32)
    for w,i in tok.word_index.items():
        if i<vocab_size and w in kv: mat[i]=kv[w]
    return mat

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Twitter Analysis.csv")
    ap.add_argument("--text_col", default="tweet")
    ap.add_argument("--label_col", default="majority_target")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--vocab_size", type=int, default=50000)
    ap.add_argument("--embedding_dim", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--mixed_precision", choices=["auto","on","off"], default="off")
    args = ap.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    device = detect_device()

    df = load_data(args.data, args.text_col, args.label_col, args.limit)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].astype(str).values)
    avg = "binary" if len(le.classes_)==2 else "macro"

    X_train, X_tmp, y_train, y_tmp = train_test_split(df["clean"].values, y, test_size=0.2, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

    train_tokens = tokenize(X_train); val_tokens = tokenize(X_val); test_tokens = tokenize(X_test)

    metrics_blob = {"device": device, "average": avg, "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)}}

    # --- SVM (Calibrated; now version-safe) ---
    svm = build_svm_calibrated()
    svm.fit(X_train, y_train)
    if len(le.classes_)==2:
        p_val = svm.predict_proba(X_val)[:,1]; yv = (p_val>=0.5).astype(int)
        p_tst = svm.predict_proba(X_test)[:,1]; yt = (p_tst>=0.5).astype(int)
    else:
        yv = svm.predict(X_val); yt = svm.predict(X_test)
    from utils import compute_metrics
    metrics_blob["svm_val"] = compute_metrics(y_val, yv, avg)
    metrics_blob["svm_test"] = compute_metrics(y_test, yt, avg)
    joblib.dump({"pipeline":svm, "classes_": le.classes_}, os.path.join(args.models_dir, "svm_tfidf.joblib"))

    # --- RF (W2V) ---
    w2v, rf = train_w2v_rf(train_tokens, y_train, vector_size=args.embedding_dim)
    Xv_rf = batch_doc_avg_matrix(val_tokens, w2v.wv, args.embedding_dim)
    Xt_rf = batch_doc_avg_matrix(test_tokens, w2v.wv, args.embedding_dim)
    yv_rf = rf.predict(Xv_rf); yt_rf = rf.predict(Xt_rf)
    metrics_blob["rf_val"] = compute_metrics(y_val, yv_rf, avg)
    metrics_blob["rf_test"] = compute_metrics(y_test, yt_rf, avg)
    w2v.save(os.path.join(args.models_dir, "w2v.model"))
    joblib.dump({"model":rf, "vector_size":args.embedding_dim}, os.path.join(args.models_dir, "rf_w2v.joblib"))

    # --- CNN (FastText + GPU-aware) ---
    use_mixed = False
    if tf.config.list_physical_devices("GPU") and args.mixed_precision in ("on","auto"):
        try:
            from tensorflow.keras import mixed_precision
            mixed_precision.set_global_policy("mixed_float16"); use_mixed=True
        except Exception:
            use_mixed=False

    tok = Tokenizer(num_words=args.vocab_size, oov_token="<unk>")
    tok.fit_on_texts(X_train)
    Xtr = pad_sequences(tok.texts_to_sequences(X_train), maxlen=args.max_len, padding="post", truncating="post")
    Xva = pad_sequences(tok.texts_to_sequences(X_val),   maxlen=args.max_len, padding="post", truncating="post")
    Xte = pad_sequences(tok.texts_to_sequences(X_test),  maxlen=args.max_len, padding="post", truncating="post")

    ft = GFastText(vector_size=args.embedding_dim, window=5, min_count=2, workers=os.cpu_count() or 1, sg=1, negative=10, seed=42)
    ft.build_vocab(corpus_iterable=train_tokens)
    ft.train(corpus_iterable=train_tokens, total_examples=len(train_tokens), epochs=10)

    vocab_size = min(args.vocab_size, len(tok.word_index)+1)
    emb_matrix = build_emb_matrix(tok, ft.wv, args.embedding_dim, vocab_size)
    cnn = build_cnn(vocab_size, args.embedding_dim, args.max_len, emb_matrix, n_classes=len(le.classes_))

    cw_vals = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(c): float(w) for c,w in zip(np.unique(y_train), cw_vals)}

    es = callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    ck_path = os.path.join(args.models_dir, "cnn_fasttext_best.h5")
    ck = callbacks.ModelCheckpoint(ck_path, monitor="val_accuracy", save_best_only=True)

    cnn.fit(Xtr, y_train, validation_data=(Xva, y_val), epochs=10, batch_size=args.batch_size,
            callbacks=[es, ck], verbose=1, class_weight=class_weight)

    if len(le.classes_)==2:
        yv_prob = cnn.predict(Xva, verbose=0).ravel(); yv_cnn = (yv_prob>=0.5).astype(int)
        yt_prob = cnn.predict(Xte, verbose=0).ravel(); yt_cnn = (yt_prob>=0.5).astype(int)
    else:
        yv_cnn = np.argmax(cnn.predict(Xva, verbose=0), axis=1)
        yt_cnn = np.argmax(cnn.predict(Xte, verbose=0), axis=1)

    metrics_blob["cnn_val"] = compute_metrics(y_val, yv_cnn, avg)
    metrics_blob["cnn_test"] = compute_metrics(y_test, yt_cnn, avg)

    # save artifacts + metrics
    joblib.dump(tok, os.path.join(args.models_dir, "keras_tokenizer.joblib"))
    joblib.dump(le,  os.path.join(args.models_dir, "label_encoder.joblib"))
    cnn.save(os.path.join(args.models_dir, "cnn_fasttext.h5"))
    save_json(os.path.join(args.models_dir, "metrics.json"), metrics_blob)
    save_json(os.path.join(args.models_dir, "summary.json"), {
        "rows": len(df),
        "classes": list(le.classes_),
        "device": detect_device(),
        "paths": {
            "svm": "svm_tfidf.joblib",
            "rf": "rf_w2v.joblib",
            "w2v": "w2v.model",
            "cnn": "cnn_fasttext.h5",
            "tokenizer": "keras_tokenizer.joblib",
            "label_encoder": "label_encoder.joblib",
            "metrics": "metrics.json"
        },
        "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)}
    })
    print("\n[OK] Saved models/ & metrics.json | Device:", detect_device())

if __name__ == "__main__":
    main()
