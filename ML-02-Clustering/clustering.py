import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

def load_real(path: str) -> pd.Series:
    df = pd.read_csv(
        path, sep=";", na_values=["?"], low_memory=False,
        usecols=["Date", "Time", "Global_active_power"],
    )
    df["dt"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                              format="%d/%m/%Y %H:%M:%S")
    s = df.set_index("dt")["Global_active_power"].astype(float)
    return s


def make_demo() -> pd.Series:
    """สร้างข้อมูลจำลอง 3 รูปแบบ: ทำงานนอกบ้าน / อยู่บ้านทั้งวัน / ใช้ไฟสูงช่วงเย็น"""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = pd.date_range("2008-01-01", periods=240 * 24 * 60, freq="min")
    days = pd.date_range("2008-01-01", periods=240, freq="D")
    hours = np.arange(24)
    patterns = [
        0.4 + 1.5 * np.exp(-((hours - 7) ** 2) / 4) + 1.8 * np.exp(-((hours - 20) ** 2) / 6),
        0.8 + 1.2 * np.exp(-((hours - 13) ** 2) / 30),
        0.3 + 3.0 * np.exp(-((hours - 19) ** 2) / 3),
    ]
    values = []
    for _ in days:
        p = patterns[rng.integers(0, 3)]
        day = np.repeat(p, 60) + rng.normal(0, 0.15, 1440)
        values.append(day)
    s = pd.Series(np.clip(np.concatenate(values), 0.05, None), index=idx)
    return s


def build_daily_profiles(s: pd.Series) -> pd.DataFrame:
    s = s.interpolate(limit=60)                
    hourly = s.resample("h").mean()
    table = pd.DataFrame({
        "date": hourly.index.date,
        "hour": hourly.index.hour,
        "kw": hourly.values,
    }).pivot(index="date", columns="hour", values="kw")
    table = table.dropna()                      
    table.columns = [f"h{h:02d}" for h in table.columns]
    return table


def evaluate_k(X, k_range, out_dir):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_),
            "davies_bouldin": davies_bouldin_score(X, km.labels_),
            "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
        })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "k_selection.csv"), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(res["k"], res["inertia"], "o-")
    ax[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
    ax[1].plot(res["k"], res["silhouette"], "o-", color="tab:green")
    ax[1].set(title="Silhouette Score", xlabel="k", ylabel="Score")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_choose_k.png"), dpi=150)
    plt.close(fig)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path ของ household_power_consumption.txt")
    ap.add_argument("--demo", action="store_true", help="ใช้ข้อมูลจำลอง")
    ap.add_argument("--out", default="results")
    ap.add_argument("--kmax", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.demo:
        series = make_demo()
    elif args.data:
        series = load_real(args.data)
    else:
        ap.error("ระบุ --data หรือ --demo")

    profiles = build_daily_profiles(series)
    print(f"จำนวนวันที่ใช้วิเคราะห์: {len(profiles)} วัน, คุณลักษณะ: {profiles.shape[1]} ชั่วโมง")

    X = StandardScaler().fit_transform(profiles.values)

    res = evaluate_k(X, range(2, args.kmax + 1), args.out)
    print(res.round(3).to_string(index=False))
    best_k = int(res.loc[res["silhouette"].idxmax(), "k"])
    print(f"เลือก k = {best_k} (Silhouette สูงสุด)")

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)
    labels = km.labels_

    agg = AgglomerativeClustering(n_clusters=best_k).fit(X)
    compare = pd.DataFrame({
        "model": ["KMeans", "Agglomerative"],
        "silhouette": [silhouette_score(X, labels), silhouette_score(X, agg.labels_)],
        "davies_bouldin": [davies_bouldin_score(X, labels), davies_bouldin_score(X, agg.labels_)],
        "calinski_harabasz": [calinski_harabasz_score(X, labels), calinski_harabasz_score(X, agg.labels_)],
    })
    compare.to_csv(os.path.join(args.out, "model_compare.csv"), index=False)
    print(compare.round(3).to_string(index=False))

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=14)
    ax.set(title=f"K-Means (k={best_k}) on PCA",
           xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(*sc.legend_elements(), title="Cluster")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "02_pca_clusters.png"), dpi=150)
    plt.close(fig)

    profiles = profiles.copy()
    profiles["cluster"] = labels
    centers = profiles.groupby("cluster").mean()
    sizes = profiles["cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in centers.index:
        ax.plot(range(24), centers.loc[c].values, marker="o", ms=3,
                label=f"Cluster {c} ({sizes[c]} days)")
    ax.set(title="Average hourly load profile per cluster",
           xlabel="Hour of day", ylabel="Global active power (kW)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "03_cluster_profiles.png"), dpi=150)
    plt.close(fig)

    centers.round(3).to_csv(os.path.join(args.out, "cluster_centers.csv"))
    profiles[["cluster"]].to_csv(os.path.join(args.out, "daily_labels.csv"))
    print("บันทึกผลลัพธ์ที่โฟลเดอร์:", args.out)


if __name__ == "__main__":
    main()