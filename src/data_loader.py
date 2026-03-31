import pandas as pd
from config import RAW_DATA_PATH, COLUMNS


def load_data() -> pd.DataFrame:
    df = pd.read_csv(
        RAW_DATA_PATH,
        header=None,
        names=COLUMNS,
        na_values="?",
        skipinitialspace=True
    )
    return df