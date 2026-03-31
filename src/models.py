from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


def get_models(preprocessor):
    models = {
        "LogisticRegression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "KNN": Pipeline([
            ("preprocessor", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=3))
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ))
        ]),
    }
    return models