"""Step 6: read csv -> figures/*.png."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")  # บังคับให้ Matplotlib วาดกราฟแบบเบื้องหลัง (ไม่เปิดหน้าต่าง GUI) เหมาะกับรันบนเซิร์ฟเวอร์/สคริปต์
import matplotlib.pyplot as plt, seaborn as sns
from config import *  # นำเข้าค่าคงที่และพาธโฟลเดอร์ เช่น RES, FIG จาก config.py

def run():
    # อ่านไฟล์ผลลัพธ์จากขั้นตอนก่อนหน้า:
    # - elbow.csv: ค่า inertia และ silhouette ของแต่ละ k
    # - cluster_result.csv: คลาสจริง, ผลการจัดกลุ่ม K-Means, และพิกัด PC1/PC2
    # - ecg_filtered.csv: สัญญาณ ECG ที่ผ่านการกรองสัญญาณรบกวนแล้ว
    # - tuning_scaler_k.csv: ผลทดสอบการจูนค่า scaler และ k
    el = pd.read_csv(f"{RES}/elbow.csv"); cr = pd.read_csv(f"{RES}/cluster_result.csv")
    raw = pd.read_csv(f"{RES}/ecg_filtered.csv"); tun = pd.read_csv(f"{RES}/tuning_scaler_k.csv")

    # 1. กราฟตัวอย่างคลื่นของแต่ละคลาส (1_example_beats.png)
    # เรียงรายชื่อคลาสทั้งหมด แล้วสร้างกราฟย่อยแนวนอนตามจำนวนคลาส (แกน Y ร่วมกัน)
    labs = sorted(raw["label"].unique()); fig, ax = plt.subplots(1, len(labs), figsize=(3 * len(labs), 2.6), sharey=True)
    for a, l in zip(np.atleast_1d(ax), labs):
        # พล็อตตัวอย่างสัญญาณ 15 เส้นแรกของคลาส l แบบโปร่งแสง (alpha=.4)
        a.plot(raw[raw.label == l].drop(columns="label").values[:15].T, alpha=.4); a.set_title(f"class {l}")
    plt.tight_layout(); plt.savefig(f"{FIG}/1_example_beats.png", dpi=130); plt.close()

    # 2. กราฟ Elbow และ Silhouette (2_elbow_silhouette.png)
    # ซ้าย: กราฟเส้นค่า inertia ตามค่า k (ดูจุดหักศอก) | ขวา: กราฟเส้นคะแนน silhouette ตามค่า k
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(el.k, el.inertia, "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
    ax[1].plot(el.k, el.silhouette, "o-g"); ax[1].set(title="Silhouette", xlabel="k")
    plt.tight_layout(); plt.savefig(f"{FIG}/2_elbow_silhouette.png", dpi=130); plt.close()

    # 3. กราฟกระจายตัว PCA เปรียบเทียบคลาสจริงกับผล K-Means (3_cluster_pca.png)
    kcols = [c for c in cr.columns if c.startswith("cluster_k")]
    fig, ax = plt.subplots(1, 1 + len(kcols), figsize=(4.5 * (1 + len(kcols)), 4))
    # กราฟแรก: จุดสีแยกตามป้ายกำกับจริง (True label) บนระนาบ PC1-PC2
    for l in labs: m = cr.label == l; ax[0].scatter(cr.PC1[m], cr.PC2[m], s=6, label=l)
    ax[0].legend(markerscale=2); ax[0].set_title("True label")
    # กราฟถัด ๆ ไป: จุดสีแยกตามกลุ่มที่ได้จาก K-Means แต่ละค่า k
    for a, c in zip(ax[1:], kcols): a.scatter(cr.PC1, cr.PC2, c=cr[c], s=6, cmap="tab10"); a.set_title(f"K-Means {c[-2:].lstrip('k')}")
    plt.tight_layout(); plt.savefig(f"{FIG}/3_cluster_pca.png", dpi=130); plt.close()

    # 4. Heatmap สัดส่วนองค์ประกอบของแต่ละกลุ่ม (4_cluster_composition.png)
    # เลือกคอลัมน์ผลการจัดกลุ่มที่ใช้ k มากที่สุด (kcols[-1]) แล้วคำนวณ % ของแต่ละคลาสจริงในแต่ละกลุ่ม
    c = kcols[-1]; ct = pd.crosstab(cr[c], cr.label, normalize="index") * 100
    plt.figure(figsize=(6, 3.6)); sns.heatmap(ct, annot=True, fmt=".0f", cmap="Blues"); plt.title("Cluster composition (%)")
    plt.tight_layout(); plt.savefig(f"{FIG}/4_cluster_composition.png", dpi=130); plt.close()

    # 5. กราฟรูปคลื่นเฉลี่ยของแต่ละกลุ่ม (5_cluster_waveforms.png)
    # ดึงสัญญาณคลื่นทั้งหมด และเรียงลำดับหมายเลขกลุ่มจากน้อยไปมาก
    W = raw.drop(columns="label").values; ks = sorted(cr[c].unique())
    fig, ax = plt.subplots(1, len(ks), figsize=(3 * len(ks), 2.6), sharey=True)
    for a, k in zip(np.atleast_1d(ax), ks):
        seg = W[(cr[c] == k).values]
        # เส้นสีเทาบาง ๆ คือตัวอย่างสัญญาณสูงสุด 30 เส้นในกลุ่ม, เส้นสีแดงหนาคือรูปคลื่นเฉลี่ยของกลุ่มนั้น
        a.plot(seg[:30].T, c="gray", alpha=.15); a.plot(seg.mean(0), c="r", lw=2); a.set_title(f"cluster {k} (n={len(seg)})", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{FIG}/5_cluster_waveforms.png", dpi=130); plt.close()

    # 6. กราฟผลปรับจูน scaler และ k (6_tuning_scaler_k.png)
    # ซ้าย: ค่า silhouette แยกตาม scaler และ k | ขวา: ค่า ARI_all แยกตาม scaler และ k
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    sns.lineplot(data=tun, x="k", y="silhouette", hue="scaler", marker="o", ax=ax[0])
    sns.lineplot(data=tun, x="k", y="ARI_all", hue="scaler", marker="o", ax=ax[1])
    plt.tight_layout(); plt.savefig(f"{FIG}/6_tuning_scaler_k.png", dpi=130); plt.close()

    # แจ้งว่าสร้างไฟล์กราฟเสร็จแล้ว
    print("[plot_result] figures saved")
