"""Step 3: elbow + silhouette, K-Means (k = n classes, k = 2), PCA -> results/elbow.csv, cluster_result.csv."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import *  # นำเข้าค่าคงที่และฟังก์ชันช่วยจาก config.py (เช่น load_meta, RES, SEED)

def run():
    # โหลด metadata ของชุดข้อมูล และอ่านไฟล์ฟีเจอร์ที่ได้จากขั้นตอนที่ 2 (preprocess.py)
    meta = load_meta()
    df = pd.read_csv(f"{RES}/ecg_features.csv")

    # แยกป้ายกำกับจริง (label) เก็บไว้ใน y (ใช้ประเมินผลทีหลัง ไม่ใช้สอนโมเดล)
    # และนำคอลัมน์ฟีเจอร์ที่เหลือมาปรับสเกลด้วย StandardScaler (ค่าเฉลี่ย = 0, ส่วนเบี่ยงเบนมาตรฐาน = 1)
    y = df["label"].values
    X = StandardScaler().fit_transform(df.drop(columns="label"))

    # ทดสอบจำนวนกลุ่ม k ตั้งแต่ 2 ถึง 10 เพื่อเก็บค่า inertia (สำหรับทำ Elbow method) และ silhouette score
    rows = []
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))

    # บันทึกผลทดสอบค่า k ลงไฟล์ results/elbow.csv
    pd.DataFrame(rows).to_csv(f"{RES}/elbow.csv", index=False)

    # หาจำนวนคลาสจริงทั้งหมดในข้อมูล (k_true) แล้วเตรียมตารางผลลัพธ์ (out)
    # สร้างคอลัมน์ is_abnormal: 0 = จังหวะปกติ (ตรงกับ meta["normal"]), 1 = จังหวะผิดปกติ
    k_true = len(np.unique(y))
    out = df[["label"]].copy()
    out["is_abnormal"] = (y != meta["normal"]).astype(int)

    # รัน K-Means เฉพาะค่า k ที่สนใจ (ใช้ set เพื่อกันซ้ำกรณีจำนวนคลาสจริงเท่ากับ 2 อยู่แล้ว)
    # แล้วบันทึกผลการจัดกลุ่มของแต่ละแถวลงคอลัมน์ cluster_k<ค่า k>
    for k in sorted({k_true, 2}):
        out[f"cluster_k{k}"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)

    # ลดมิติฟีเจอร์ X ให้เหลือ 2 มิติ (PC1, PC2) ด้วย PCA เพื่อใช้พล็อตกราฟกระจายตัว
    pca = PCA(2, random_state=SEED).fit(X)
    P = pca.transform(X)
    out["PC1"], out["PC2"] = P[:, 0], P[:, 1]

    # บันทึกตารางผลการจัดกลุ่มและพิกัด PCA ลง results/cluster_result.csv
    out.to_csv(f"{RES}/cluster_result.csv", index=False)

    # บันทึกสัดส่วนความแปรปรวนที่อธิบายได้ของ PC1 และ PC2 ลง results/pca_variance.csv
    pd.DataFrame({
        "PC1_var": [pca.explained_variance_ratio_[0]],
        "PC2_var": [pca.explained_variance_ratio_[1]]
    }).to_csv(f"{RES}/pca_variance.csv", index=False)

    # แสดงข้อความสรุปบนหน้าจอว่าทดลองค่า k ใดบ้าง และ PCA 2 มิติอธิบายข้อมูลได้กี่เปอร์เซ็นต์
    print(f"[k_mean] k={sorted({k_true, 2})}, PCA 2D explains {pca.explained_variance_ratio_.sum():.1%}")
