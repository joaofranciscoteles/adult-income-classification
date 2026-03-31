import pandas as pd
from src.confg import COLUMN_NAMES

def carregar_adult(caminho_arquivo: str) -> pd.DataFrame:
    df = pd.read_csv(
        caminho_arquivo,
        header = None,
        names=COLUMN_NAMES,
        na_values ="?",
        skipinitialspace=True
    )
    return df