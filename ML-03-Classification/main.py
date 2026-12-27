"""ML-03: จำแนกจังหวะการเต้นของหัวใจจากสัญญาณ ECG ด้วย Decision Tree"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).parent
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
CLASSES = ["N", "S", "V", "F", "Q"]
SEED = 42


def load(name):
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"ไม่พบ {path} ดาวน์โหลดจาก Kaggle ตามขั้นตอนใน README.md")
    df = pd.read_csv(path, header=None)
    before = len(df)
    df = df.dropna()
    print(f"{name}: {len(df):,} แถว (ตัดข้อมูลไม่สมบูรณ์ {before - len(df)} แถว)")
    return df.iloc[:, :-1].to_numpy(np.float32), df.iloc[:, -1].to_numpy(int)


def save(filename):
    plt.tight_layout()
    plt.savefig(FIG / filename, dpi=150)
    plt.close()


def scores(y, pred):
    kw = dict(average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision (macro)": precision_score(y, pred, **kw),
            "Recall (macro)": recall_score(y, pred, **kw),
            "F1-score (macro)": f1_score(y, pred, **kw)}


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    X_train, y_train = load("mitbih_train.csv")
    X_test, y_test = load("mitbih_test.csv")
    labels = list(range(len(CLASSES)))

    # สำรวจข้อมูล
    plt.bar(CLASSES, np.bincount(y_train, minlength=5))
    plt.title("Class distribution (train)")
    plt.ylabel("Beats")
    save("class_distribution.png")

    for i, name in enumerate(CLASSES):
        plt.plot(X_train[y_train == i][0], label=name)
    plt.title("One ECG beat per class")
    plt.legend()
    save("sample_beats.png")

    # จูนพารามิเตอร์ด้วย Cross-validation บนชุดฝึกเท่านั้น
    search = GridSearchCV(
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {"criterion": ["gini", "entropy"],
         "max_depth": [10, 15, 20, None],
         "min_samples_leaf": [1, 5]},
        scoring="f1_macro",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    pred = model.predict(X_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    table = pd.DataFrame({"Baseline": scores(y_test, baseline.predict(X_test)),
                          "Decision Tree": scores(y_test, pred)})
    report = classification_report(y_test, pred, labels=labels,
                                   target_names=CLASSES, digits=4,
                                   zero_division=0)

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, labels=labels, display_labels=CLASSES,
        normalize="true", values_format=".2f", cmap="Blues")
    save("confusion_matrix.png")

    plt.figure(figsize=(18, 8))
    plot_tree(model, max_depth=3, class_names=CLASSES, filled=True, fontsize=8)
    save("decision_tree.png")

    rows = ["| ตัวชี้วัด | Baseline | Decision Tree |", "|---|---|---|"]
    rows += [f"| {k} | {r['Baseline']:.4f} | {r['Decision Tree']:.4f} |"
             for k, r in table.iterrows()]
    summary = (f"พารามิเตอร์ที่ดีที่สุด: `{search.best_params_}`\n\n"
               + "\n".join(rows) + f"\n\n```\n{report}```\n\n"
               "![Confusion matrix](figures/confusion_matrix.png)\n\n"
               "![Decision tree](figures/decision_tree.png)")
    (RES / "metrics.md").write_text(summary, encoding="utf-8")

    readme = ROOT / "README.md"
    head, rest = readme.read_text(encoding="utf-8").split("<!-- RESULTS -->")[:2]
    tail = rest.split("<!-- /RESULTS -->")[-1] if "<!-- /RESULTS -->" in rest else rest
    readme.write_text(f"{head}<!-- RESULTS -->\n{summary}\n<!-- /RESULTS -->{tail}",
                      encoding="utf-8")
    print(table.round(4))
    print(report)


if __name__ == "__main__":
    main()
