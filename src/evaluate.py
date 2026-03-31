import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import FIGURES_DIR, RESULTS_DIR, N_SPLITS_CV, RANDOM_STATE


def create_report_directories():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_missing_values(df):
    create_report_directories()

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if missing.empty:
        return

    plt.figure(figsize=(8, 4))
    missing.plot(kind="bar")
    plt.title("Valores ausentes por coluna")
    plt.ylabel("Quantidade")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missing_values.png")
    plt.close()


def plot_target_distribution(df, target_col="income"):
    create_report_directories()

    plt.figure(figsize=(6, 4))
    df[target_col].value_counts().sort_index().plot(kind="bar")
    plt.title("Distribuição da variável alvo")
    plt.xlabel("Classe")
    plt.ylabel("Frequência")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distribution.png")
    plt.close()


def cross_validate_models(models, X_train, y_train):
    cv = StratifiedKFold(
        n_splits=N_SPLITS_CV,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    rows = []

    for model_name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        row = {
            "model": model_name,
            "cv_accuracy_mean": scores["test_accuracy"].mean(),
            "cv_accuracy_std": scores["test_accuracy"].std(),
            "cv_precision_mean": scores["test_precision"].mean(),
            "cv_precision_std": scores["test_precision"].std(),
            "cv_recall_mean": scores["test_recall"].mean(),
            "cv_recall_std": scores["test_recall"].std(),
            "cv_f1_mean": scores["test_f1"].mean(),
            "cv_f1_std": scores["test_f1"].std(),
            "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
            "cv_roc_auc_std": scores["test_roc_auc"].std(),
        }

        rows.append(row)

    results_df = pd.DataFrame(rows).sort_values(by="cv_f1_mean", ascending=False)
    results_df.to_csv(RESULTS_DIR / "cross_validation_results.csv", index=False)

    return results_df


def fit_and_evaluate_test(models, X_train, X_test, y_train, y_test):
    rows = []
    roc_data = []

    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        print(f"\n===== {model_name} =====")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, digits=4))

        rows.append({
            "model": model_name,
            "test_accuracy": acc,
            "test_precision": prec,
            "test_recall": rec,
            "test_f1": f1,
            "test_roc_auc": auc
        })

        # confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Matriz de Confusão - {model_name}")
        plt.xlabel("Predito")
        plt.ylabel("Real")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"confusion_matrix_{model_name}.png")
        plt.close()

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data.append((model_name, fpr, tpr, auc))

    test_results_df = pd.DataFrame(rows).sort_values(by="test_f1", ascending=False)
    test_results_df.to_csv(RESULTS_DIR / "test_results.csv", index=False)

    # gráfico ROC conjunto
    plt.figure(figsize=(7, 5))
    for model_name, fpr, tpr, auc in roc_data:
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Curvas ROC - Conjunto de Teste")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves_test.png")
    plt.close()

    return test_results_df


def plot_model_comparison(cv_results_df):
    create_report_directories()

    metrics = [
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean"
    ]

    metric_names = {
        "cv_accuracy_mean": "Acurácia",
        "cv_precision_mean": "Precisão",
        "cv_recall_mean": "Recall",
        "cv_f1_mean": "F1-score",
        "cv_roc_auc_mean": "ROC-AUC"
    }

    for metric in metrics:
        plt.figure(figsize=(7, 4))
        sns.barplot(data=cv_results_df, x="model", y=metric)
        plt.title(f"Comparação de Modelos - {metric_names[metric]}")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"{metric}.png")
        plt.close()

def plot_test_results(test_results_df):
    create_report_directories()

    plot_df = test_results_df[[
        "model",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc"
    ]].copy()

    plot_df = plot_df.rename(columns={
        "test_accuracy": "Accuracy",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1-score",
        "test_roc_auc": "ROC-AUC"
    })

    plot_df = plot_df.set_index("model")

    ax = plot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Comparação dos Modelos - Conjunto de Teste")
    ax.set_ylabel("Valor da Métrica")
    ax.set_xlabel("Modelo")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(title="Métricas", ncol=3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "test_grouped_results.png")
    plt.close()