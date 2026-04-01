# -*- coding: UTF-8 -*-
""" Import Modules """
import ast
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
from dateutil.relativedelta import relativedelta

from utils import get_config

config = get_config()


def get_ifood_ratings(review_type:str, start_date:str, end_date:str,
                      page_size:int=2000, page_number:int=1):
    
    try:

        if not start_date or start_date == "default":
            try:
                start_date = (end_date - relativedelta(months=3)).strftime("%Y-%m-%d")
            except ValueError as e:
                raise Exception(f"Você não passo uma data inicial, e a sua data final não é uma data: {e}") from e

        url = (
            config["base_ifood_api_url"]
            .replace("{api_key}", config["API_KEY"])
        )

        review_type = config[review_type]

        params = {
            "startDate": start_date,
            "endDate": end_date,
            "type": review_type,
            "pageSize": page_size,
            "page": page_number,
        }

        headers = {
            "Authorization": f"Bearer {config["ACCESS_TOKEN"]}"
        }

        response = requests.get(url, headers=headers, 
                                params=params)

        if not response.ok:
            print(f"Não foi possível requisitar a api de review - {review_type}. Status: {response.status_code}")
            raise requests.ConnectionError()
        
        return response.json()["reviews"]
    
    except Exception as e:
        raise Exception(f"Não foi possível realizar as requisições à api de review: {review_type}: {e}") from e
    

def get_ifood_tags_data(review_id:str):

    try:

        if isinstance(review_id, float):
            return ""

        url = (
            config["base_ratings_complements_url"]
            .replace("{api_key}", config["API_KEY"])
            .replace("{review_id}", review_id)
        )

        headers = {
            "Authorization": f"Bearer {config["ACCESS_TOKEN"]}"
        }

        time.sleep(0.5)

        response = requests.get(url, headers=headers)

        if response.status_code == 429:
            time.sleep(40)
            return get_ifood_tags_data(review_id)

        if not response.ok:
            print(f"Não foi possível requisitar a api de tags das reviews. Status: {response.status_code}")
            return ""

        survey = response.json().get("survey", None) or []
        if not survey:
            return ""
        
        tags = ", ".join(survey[0].get("answers", []))
        
        return tags
    
    except Exception as e:
        raise Exception(f"Não foi possível realizar as requisições às apis de tags das reviews: {e}") from e
    

def build_reviews_df(orders_json:dict, 
                  logistics_json:dict):
    
        
    try:

        df_orders = (
            pd.DataFrame(orders_json)
            .assign(
                order_id = lambda x: x["order"].apply(lambda y: y.get("id", None)),
                createdAt = lambda x: x["order"].apply(lambda y: y.get("createdAt", None)),
            )
            .rename(columns={"id": "order_review_id"})
            .drop(["order", "status", "visibility", 
                   "moderation", "replyTime"], axis=1)
        )

        df_logistics = (
            pd.DataFrame(logistics_json)
            .assign(
                order_id = lambda x: x["order"].apply(lambda y: y.get("id", None))
            )
            .rename(columns={"id": "logistics_review_id"})
            .drop(["order", "status", "visibility", "createdAt"], axis=1)
        )

        df_temp = (
            df_orders
            .merge(df_logistics, 
                   on="order_id", 
                   how="outer",
                   suffixes=["_order", "_logistics"])[["order_id", "order_review_id", 
                              "logistics_review_id", 
                              "createdAt", "rating_order",
                              "rating_logistics", "comment"]]
        )
        
        return df_temp
    
    except Exception as e:
        raise Exception(f"Não foi possível construir o dataset de reviews: {e}") from e


def build_tags_df(temp_reviews_df:pd.DataFrame, 
                  order_review_id_col:str="order_review_id",
                  logistics_review_id_col:str="logistics_review_id"):

    if temp_reviews_df.empty:
        raise pd.errors.EmptyDataError()
    
    try:

        tags_df = (
            temp_reviews_df
            .assign(
                order_tags = lambda x: x[order_review_id_col].apply(lambda y: get_ifood_tags_data(y)),
                logistics_tags = lambda x: x[logistics_review_id_col].apply(lambda y: get_ifood_tags_data(y))
            )
        )

        return tags_df

    except Exception as e:
        raise Exception(f"Não foi possível adicionar as tags ao dataset: {e}") from e
    

def build_texto_final(row, col_comentario='comment', col_tags='tags'):
    """
    Constrói o texto final da avaliação.
    - Se tiver comentário, usa ele.
    - Se não tiver, constrói a partir das tags.
    - Se não tiver nenhum, retorna string vazia.
    """
    comentario = row.get(col_comentario, '')
    tags = row.get(col_tags, [])

    if pd.notna(comentario) and str(comentario).strip():
        return str(comentario).strip()
    
    if tags:
        # tags pode vir como lista ou string separada por vírgula
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(',')]
        return ', '.join(tags)
    
    return ''


if __name__ == "__main__":

    end_date = date.today().strftime("%Y-%m-%d")
    data_path = config["project_path"] / "data"
    
    orders_reviews_data = get_ifood_ratings("orders_ratings", 
                                            "2022-01-01", 
                                            end_date)
    
    logistics_reviews_data = get_ifood_ratings("logistics_ratings",
                                               "2022-01-01", end_date)
    
    
    df_review_temp = build_reviews_df(orders_reviews_data, 
                    logistics_reviews_data)
    
    df_review_temp.to_csv(data_path / "df_review_temp.csv", index=False)

    df_tags = build_tags_df(df_review_temp)

    df_final = (
        df_tags
        .assign(
            order_sentiment = lambda x: np.select(
                [
                    x["rating_order"] == 5,
                    x["rating_order"] != 5
                ],
                [
                    "positive",
                    "negative"
                ], default="neutral"),
            logistics_sentiment = lambda x: np.select(
                [
                    x["rating_logistics"] == 5,
                    x["rating_logistics"] != 5
                ],
                [
                    "positive",
                    "negative"
                ], default="neutral"),
                logistics_comment = "",
            texto_final_order = lambda x: x.apply(lambda row: build_texto_final(row, col_comentario="comment",
                                                                                col_tags="order_tags"), axis=1),
            texto_final_logistics = lambda x: x.apply(lambda row: build_texto_final(row, col_comentario="logistics_comment", 
                                                                                    col_tags="logistics_tags"), axis=1)

        )
    )

    df_final.to_csv(data_path / "reviews_df.csv", index=False)