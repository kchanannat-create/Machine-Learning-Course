import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model(k, weights, scale):
    steps = [("scaler", StandardScaler())] if scale else []
    steps.append(("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)))
    return Pipeline(steps)


def tune(X, y, k_values=(1, 3, 5, 7, 9, 11)):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    rows = []
    for scale in (False, True):
        for weights in ("uniform", "distance"):
            for k in k_values:
                pred = build_model(k, weights, scale).fit(X_tr, y_tr).predict(X_val)
                rows.append({"k": k, "weights": weights, "scale": scale,
                             "accuracy": accuracy_score(y_val, pred),
                             "macro_f1": f1_score(y_val, pred, average="macro")})
                print(rows[-1])
    return pd.DataFrame(rows)
