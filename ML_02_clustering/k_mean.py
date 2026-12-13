"""Step 3: elbow + silhouette, K-Means (k = n classes, k = 2), PCA -> results/elbow.csv, cluster_result.csv."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import *

def run():
    meta = load_meta(); df = pd.read_csv(f"{RES}/ecg_features.csv")
    y = df["label"].values; X = StandardScaler().fit_transform(df.drop(columns="label"))
    rows = []
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))
    pd.DataFrame(rows).to_csv(f"{RES}/elbow.csv", index=False)
    k_true = len(np.unique(y)); out = df[["label"]].copy()
    out["is_abnormal"] = (y != meta["normal"]).astype(int)
    for k in sorted({k_true, 2}):
        out[f"cluster_k{k}"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
    pca = PCA(2, random_state=SEED).fit(X); P = pca.transform(X); out["PC1"], out["PC2"] = P[:, 0], P[:, 1]
    out.to_csv(f"{RES}/cluster_result.csv", index=False)
    pd.DataFrame({"PC1_var": [pca.explained_variance_ratio_[0]], "PC2_var": [pca.explained_variance_ratio_[1]]}).to_csv(f"{RES}/pca_variance.csv", index=False)
    print(f"[k_mean] k={sorted({k_true, 2})}, PCA 2D explains {pca.explained_variance_ratio_.sum():.1%}")
