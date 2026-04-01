# -*- coding: UTF-8 -*-
""" Import Modules """
import requests
import pandas as pd
from datetime import date, timedelta
from dotenv import load_dotenv
from yaml.loader import SafeLoader
from yaml import load
import os
from pathlib import Path

load_dotenv()

project_path = Path(__file__).resolve().parent.parent

def get_config():

    try:
        data = {}
        with open(project_path / "src/env.yml", encoding="utf-8") as file:
            data = load(file, Loader=SafeLoader)
            data["project_path"] = project_path
            data["API_KEY"] = os.getenv("IFOOD_API_KEY")
            data["ACCESS_TOKEN"] = os.getenv("ACCESS_TOKEN")

        return data

    except Exception as e:
        raise Exception(f"Não foi possível carregar as configurações do projeto: {e}") from e