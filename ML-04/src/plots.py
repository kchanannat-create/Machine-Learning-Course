import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from .data import CLASS_NAMES

SHORT = [n.split()[0] for n in CLASS_NAMES]


def _save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def samples(X, y, path):
    fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    for c, ax in enumerate(axes):
        idx = np.flatnonzero(y == c)
        if len(idx):
            ax.plot(X[idx[0]])
        ax.set_title(CLASS_NAMES[c])
    _save(path)


def class_distribution(y, path):
    plt.figure(figsize=(6, 4))
    plt.bar(SHORT, np.bincount(y, minlength=5))
    plt.title("Class distribution (train)")
    _save(path)


def k_curve(df, path):
    plt.figure(figsize=(7, 4))
    for (w, s), g in df.groupby(["weights", "scale"]):
        plt.plot(g.k, g.macro_f1, marker="o", label=f"{w}, scale={s}")
    plt.xlabel("k")
    plt.ylabel("Validation macro F1")
    plt.legend()
    _save(path)


def confusion(y_true, y_pred, path):
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(5), display_labels=SHORT,
        normalize="true", values_format=".2f", cmap="Blues")
    _save(path)
