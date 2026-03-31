from data_loader import load_data
from preprocessing import (
    show_basic_info,
    clean_data,
    split_features_target,
    split_train_test,
    build_preprocessor,
    save_clean_data,
)
from models import get_models
from evaluate import (
    plot_missing_values,
    plot_target_distribution,
    cross_validate_models,
    fit_and_evaluate_test,
    plot_model_comparison,
    plot_test_results,
)


def main():
    print("Carregando base...")
    df = load_data()

    # visão inicial
    show_basic_info(df)

    # gráficos iniciais
    plot_missing_values(df)

    # limpeza
    print("\nAplicando limpeza dos dados...")
    df_clean = clean_data(df)

    # gráfico da classe após codificação/limpeza
    plot_target_distribution(df_clean, target_col="income")

    # separação X e y
    X, y = split_features_target(df_clean)

    # treino e teste
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    print("\nShapes:")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test :", y_test.shape)

    # salva base limpa e splits brutos
    save_clean_data(df_clean, X_train, X_test, y_train, y_test)

    # preprocessing para ML
    preprocessor = build_preprocessor(X_train)

    # modelos
    models = get_models(preprocessor)

    # validação cruzada
    print("\nExecutando validação cruzada...")
    cv_results_df = cross_validate_models(models, X_train, y_train)
    print("\nResultados da validação cruzada:")
    print(cv_results_df)

    # gráficos de comparação
    plot_model_comparison(cv_results_df)

    # avaliação no teste
    print("\nAvaliando no conjunto de teste...")
    test_results_df = fit_and_evaluate_test(models, X_train, X_test, y_train, y_test)
    print("\nResultados no conjunto de teste:")
    print(test_results_df)

    plot_test_results(test_results_df)

    print("\nConcluído!")
    print("Gráficos salvos em reports/figures")
    print("Resultados salvos em reports/results")


if __name__ == "__main__":
    main()