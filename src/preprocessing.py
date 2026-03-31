import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    PROCESSED_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
)


def create_directories() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)


def show_basic_info(df: pd.DataFrame) -> None:
    print("\nPrimeiras linhas:")
    print(df.head())

    print("\nShape:")
    print(df.shape)

    print("\nColunas:")
    print(df.columns.tolist())

    print("\nTipos de dados:")
    print(df.dtypes)

    print("\nDistribuição da variável alvo (antes da codificação):")
    print(df[TARGET_COLUMN].value_counts(dropna=False))

    print("\nValores ausentes por coluna:")
    print(df.isna().sum())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # padroniza target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip()

    # codifica target
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({
        "<=50K": 0,
        ">50K": 1
    })

    # remove linhas com ausentes
    rows_before = df.shape[0]
    df.dropna(inplace=True)
    rows_after = df.shape[0]

    print(f"\nLinhas removidas por valores ausentes: {rows_before - rows_after}")
    print(f"Novo shape após limpeza: {df.shape}")

    return df


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def split_train_test(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    return preprocessor


def save_clean_data(df_clean: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame,
                    y_train: pd.Series, y_test: pd.Series) -> None:
    create_directories()

    df_clean.to_csv(PROCESSED_DIR / "adult_clean.csv", index=False)
    X_train.to_csv(PROCESSED_DIR / "X_train_raw.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test_raw.csv", index=False)
    y_train.to_frame(name=TARGET_COLUMN).to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_frame(name=TARGET_COLUMN).to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    print("\nArquivos salvos em data/processed/")