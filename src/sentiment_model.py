# -*- coding: UTF-8 -*-
"""Sentiment Analysis: TF-IDF + Logistic Regression vs BERTimbau embeddings"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from utils import get_config


config = get_config()

OUTPUT_DIR = Path("outputs/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Labels ────────────────────────────────────────────────────────────────────

def build_binary_label(rating: float) -> str | None:
    """5⭐ → positive | 1-4⭐ → negative | NaN → None (descartado)"""
    if pd.isna(rating):
        return None
    return "positive" if int(rating) == 5 else "negative"


def prepare_data(df: pd.DataFrame, text_col: str, rating_col: str):
    """Filtra, constrói label binário e retorna X, y limpos."""
    temp = df[[text_col, rating_col]].copy()
    temp["label"] = temp[rating_col].apply(build_binary_label)
    temp = temp.dropna(subset=["label", text_col])
    temp = temp[temp[text_col].str.strip() != ""]
    return temp[text_col].tolist(), temp["label"].tolist()


# ── TF-IDF + Logistic Regression ──────────────────────────────────────────────

def train_tfidf_model(X_train, X_test, y_train, y_test, prefix: str):
    """Treina pipeline TF-IDF + Logística e salva modelo, métricas e gráficos."""

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf",   LogisticRegression(class_weight="balanced", max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    _save_artifacts(pipeline, y_test, y_pred, prefix=prefix, model_type="tfidf")
    return pipeline


# ── BERTimbau Embeddings + Logistic Regression ────────────────────────────────

def train_bert_model(X_train, X_test, y_train, y_test, prefix: str):
    """Extrai embeddings do BERTimbau e treina Logística em cima."""

    print(f"[{prefix}] Gerando embeddings com BERTimbau...")
    bert = SentenceTransformer("neuralmind/bert-base-portuguese-cased")

    X_train_emb = bert.encode(X_train, show_progress_bar=True)
    X_test_emb  = bert.encode(X_test,  show_progress_bar=True)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(X_train_emb, y_train)
    y_pred = clf.predict(X_test_emb)

    _save_artifacts(clf, y_test, y_pred, prefix=prefix, model_type="bert")
    return clf, bert


# ── Artifacts ─────────────────────────────────────────────────────────────────

def _save_artifacts(model, y_test, y_pred, prefix: str, model_type: str):
    """Salva modelo (.pkl), métricas (.json) e matriz de confusão (.png)."""

    base = OUTPUT_DIR / f"{prefix}_{model_type}"

    # Modelo
    with open(f"{base}_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Métricas
    report = classification_report(y_test, y_pred, output_dict=True)
    with open(f"{base}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred, labels=["positive", "negative"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["positive", "negative"])
    disp.plot(cmap="Blues")
    plt.title(f"{prefix.upper()} — {model_type.upper()} Confusion Matrix")
    plt.savefig(f"{base}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[{prefix}] {model_type.upper()} salvo em {base}_*")


# ── Runner ────────────────────────────────────────────────────────────────────

def run_sentiment_analysis(df: pd.DataFrame):
    """Treina os 4 modelos: order e logistics × tfidf e bert."""

    configs = [
        {"prefix": "order",     "text_col": "normalized_text_order",     "rating_col": "rating_order"},
        {"prefix": "logistics", "text_col": "normalized_text_logistics",  "rating_col": "rating_logistics"},
    ]

    for cfg in configs:
        print(f"\n{'='*50}")
        print(f"Treinando modelos para: {cfg['prefix'].upper()}")
        print(f"{'='*50}")

        X, y = prepare_data(df, cfg["text_col"], cfg["rating_col"])

        if len(X) < 20:
            print(f"[{cfg['prefix']}] Dados insuficientes, pulando.")
            continue

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        train_tfidf_model(X_train, X_test, y_train, y_test, prefix=cfg["prefix"])
        train_bert_model(X_train, X_test, y_train, y_test,  prefix=cfg["prefix"])



if __name__ == "__main__":

    data_path = config["project_path"] / "data"
    
    df = pd.read_csv(data_path / "reviews_processed.csv")
    run_sentiment_analysis(df)