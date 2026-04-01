# -*- coding: UTF-8 -*-
""" Import Modules """
import json
import re

import nltk
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from unidecode import unidecode

from utils import get_config

config = get_config()


def check_nltk():

    for module in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        
        try:
            nltk.data.find(module)
        except Exception:
            print(f"Baixando o módulo do nltk: {module}")
            nltk.download(module)


def normalize_text(text:str):

    text = "" if not text else text
    text = text.strip().lower()
    text = unidecode(text) # remocao de caracteres especiais e acentos caracteristicos de textos em pt-br
    text = re.sub(r"[^a-z0-9\s]", " ", text) # permitindo letras, numeros e espacos
    text = re.sub(r"\s+", " ", text).strip()

    return text


def nltk_process(text:str, stopwords: set, lemmatizer, stemmer):

    text = normalize_text(text)
    tokens = [
        token for token in word_tokenize(text)
        if (
            token.isalnum() 
            and len(token) > 2
            and token not in stopwords
        )
    ]

    lemmas = [lemmatizer.lemmatize(token) for token in tokens]
    stems = " ".join([stemmer.stem(lemma) for lemma in lemmas])

    return {
        "normalized_text": text,
        "tokens": " ".join(tokens),
        "lemmas": " ".join(lemmas),
        "stems": stems
    }


def build_tfidf(texts, max_features=50000):

    vector = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X = vector.fit_transform(texts)
    vocab = vector.get_feature_names_out().tolist()
    
    return X, vocab


if __name__ == "__main__":

    data_path = config["project_path"] / "data"
    check_nltk()
    
    df_reviews = pd.read_csv(data_path / "df_reviews.csv")
    lemmatizer = WordNetLemmatizer()
    stemmer = PorterStemmer()
    stopwords = set(nltk.corpus.stopwords.words("portuguese"))

    for text_col in ["texto_final_order", "texto_final_logistics"]:

        type = text_col.split("_")[-1]
        texts = df_reviews[text_col].fillna("").tolist()

        processed_texts = [nltk_process(text, stopwords, lemmatizer, stemmer) for text in texts]
        norm_texts = [processed["normalized_text"] for processed in processed_texts]
        tokens = [processed["tokens"] for processed in processed_texts]
        lemmas = [processed["lemmas"] for processed in processed_texts]
        stems = [processed["stems"] for processed in processed_texts]

        df_reviews[f"normalized_text_{type}"] = norm_texts
        df_reviews[f"tokens_{type}"] = tokens
        df_reviews[f"lemmas_{type}"] = lemmas
        df_reviews[f"stems_{type}"] = stems

        X, vocab = build_tfidf(lemmas)

        sparse.save_npz(data_path / f"tfidf_{type}.npz", X)
        with open(data_path / f"vocab_{type}.json", "w", encoding="utf-8") as f:

            json.dump(vocab, f, ensure_ascii=True, indent=2)

    df_reviews.to_csv(data_path / "reviews_processed.csv", index=False)