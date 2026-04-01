# -*- coding: UTF-8 -*-
""" Import Modules """
import ast
import json
import re
import time
from datetime import date, timedelta

import nltk
import numpy as np
import pandas as pd
import requests
from dateutil.relativedelta import relativedelta
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from unidecode import unidecode
import spacy
from collections import Counter

from utils import get_config

config = get_config()


def get_model(model:str="pt_core_news_sm"):

    try:
        return spacy.load(model)
    except OSError:
        raise OSError(
            f"Modelo {model} não encontrado. "
            f"Execute: python -m spacy download {model}"
        )
    

def summarize_pos(doc, top_k=6):
    tags = [t.pos_ for t in doc if not t.is_space]
    return ", ".join([p for p, _ in Counter(tags).most_common(top_k)])

def summarize_noun_chunks(doc, top_k=8):
    chunks = []
    for nc in doc.noun_chunks:
        txt = nc.text.strip().lower()
        if 2 <= len(txt) <= 50:
            chunks.append(txt)
    return ", ".join([c for c, _ in Counter(chunks).most_common(top_k)])

def summarize_ents(doc):
    orgs, places, others = [], [], []
    for ent in doc.ents:
        if ent.label_ == "ORG":
            orgs.append(ent.text.strip())
        elif ent.label_ in ("GPE", "LOC"):
            places.append(ent.text.strip())
        else:
            others.append(f"{ent.text.strip()} ({ent.label_})")
    orgs   = list(dict.fromkeys(orgs))[:8]
    places = list(dict.fromkeys(places))[:8]
    others = list(dict.fromkeys(others))[:8]
    return ", ".join(orgs), ", ".join(places), ", ".join(others)

def process_texts(df: pd.DataFrame, nlp, text_col: str, prefix: str) -> pd.DataFrame:
    """
    Roda o spaCy numa coluna de texto e retorna um DataFrame
    com as colunas de NLP prefixadas (ex: order_top_pos, logistics_top_pos)
    """
    texts = df[text_col].fillna("").tolist()
    rows = []

    for doc in nlp.pipe(texts, batch_size=32):
        token_count = sum(1 for t in doc if not t.is_space)
        sent_count  = sum(1 for _ in doc.sents) or 1
        orgs, places, other_ents = summarize_ents(doc)

        rows.append({
            f"{prefix}_token_count"        : token_count,
            f"{prefix}_sent_count"         : sent_count,
            f"{prefix}_tokens_per_sentence": round(token_count / sent_count, 2),
            f"{prefix}_top_pos"            : summarize_pos(doc),
            f"{prefix}_top_noun_chunks"    : summarize_noun_chunks(doc),
            f"{prefix}_orgs"               : orgs,
            f"{prefix}_places"             : places,
            f"{prefix}_other_ents"         : other_ents,
        })

    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def run_spacy(df: pd.DataFrame, model: str = "pt_core_news_sm") -> pd.DataFrame:
    """
    Função principal — processa order e logistics e retorna o df enriquecido
    """
    nlp = get_model(model)

    df = process_texts(df, nlp, text_col="texto_final_order",      prefix="order")
    df = process_texts(df, nlp, text_col="texto_final_logistics",  prefix="logistics")

    return df



if __name__ == "__main__":

    data_path = config["project_path"] / "data"

    df_reviews = pd.read_csv(data_path / "df_reviews.csv")
    df_spacy = run_spacy(df_reviews)

    breakpoint()

    df_spacy.to_csv(data_path / "reviews_spacy.csv", index=False)