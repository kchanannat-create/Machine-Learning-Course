import argparse
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, f1_score
from src import data, model, plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/mitbih_train.csv")
    ap.add_argument("--test", default="data/mitbih_test.csv")
    args = ap.parse_args()

    figures, results = Path("figures"), Path("results")
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    X_train, y_train = data.load_csv(args.train)
    X_test, y_test = data.load_csv(args.test)
    print("train:", X_train.shape, "test:", X_test.shape)
    plots.samples(X_train, y_train, figures / "ecg_samples.png")
    plots.class_distribution(y_train, figures / "class_distribution.png")

    table = model.tune(X_train, y_train)
    table.to_csv(results / "tuning.csv", index=False)
    plots.k_curve(table, figures / "k_tuning.png")
    best = table.loc[table.macro_f1.idxmax()]
    params = dict(k=int(best.k), weights=best.weights, scale=bool(best.scale))
    print("best:", params)

    clf = model.build_model(**params).fit(X_train, y_train)
    pred = clf.predict(X_test)
    report = classification_report(
        y_test, pred, labels=range(5), target_names=data.CLASS_NAMES,
        digits=4, zero_division=0)
    summary = (f"Best parameters: {params}\n"
               f"Accuracy: {accuracy_score(y_test, pred):.4f}\n"
               f"Macro F1: {f1_score(y_test, pred, average='macro'):.4f}\n\n{report}")
    (results / "metrics.txt").write_text(summary, encoding="utf-8")
    plots.confusion(y_test, pred, figures / "confusion_matrix.png")
    print(summary)


if __name__ == "__main__":
    main()
