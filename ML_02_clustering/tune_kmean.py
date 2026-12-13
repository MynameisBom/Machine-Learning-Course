"""Step 5: fine-tune K-Means -> results/tuning_scaler_k.csv, results/tuning_params.csv."""
import pandas as pd
from itertools import product
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from config import *  # นำเข้าค่าคงที่และฟังก์ชันช่วย เช่น load_meta, RES, SEED จาก config.py

def run():
    # โหลด metadata อ่านตารางฟีเจอร์ และแยกป้ายกำกับจริง (y) ออกจากฟีเจอร์ (F)
    meta = load_meta(); df = pd.read_csv(f"{RES}/ecg_features.csv"); y = df["label"].values
    F = df.drop(columns="label")
    # สร้างป้ายกำกับแบบไบนารี yb: 0 = ปกติ (ตรงกับ meta["normal"]), 1 = ผิดปกติ
    yb = (y != meta["normal"]).astype(int)
    ks = [2, 3, 4, 5, 6]

    # ส่วนที่ 1: ทดสอบวิธีปรับสเกล (scaler) 3 แบบ ร่วมกับจำนวนกลุ่ม k ใน [2, 3, 4, 5, 6]
    # - StandardScaler: ปรับให้ค่าเฉลี่ยเป็น 0 และส่วนเบี่ยงเบนมาตรฐานเป็น 1
    # - MinMaxScaler: ปรับช่วงค่าให้อยู่ระหว่าง 0 ถึง 1
    # - RobustScaler: ปรับด้วย median และ IQR เหมาะกับข้อมูลที่มีค่าผิดปกติ (outliers)
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
    rows = []
    # product(...) จะจับคู่ทุก (scaler, k) รวม 3 x 5 = 15 ชุดการทดลอง
    for (sn, S), k in product(scalers.items(), ks):
        X = S().fit_transform(F); c = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        # เก็บคะแนน silhouette และ ARI ทั้งแบบเทียบทุกคลาส (ARI_all) และเทียบปกติ/ผิดปกติ (ARI_abnormal)
        rows.append(dict(scaler=sn, k=k, silhouette=silhouette_score(X, c),
                         ARI_all=adjusted_rand_score(y, c), ARI_abnormal=adjusted_rand_score(yb, c)))
    # ปัดทศนิยม 3 ตำแหน่ง แล้วบันทึกลง results/tuning_scaler_k.csv (ใช้พล็อตกราฟข้อ 6 ใน plot_result.py)
    pd.DataFrame(rows).round(3).to_csv(f"{RES}/tuning_scaler_k.csv", index=False)

    # ส่วนที่ 2: ตรึง scaler เป็น StandardScaler และใช้จำนวนกลุ่ม k ตามจำนวนคลาสจริงในข้อมูล
    # เพื่อทดลองพารามิเตอร์ของ K-Means แบบทุกชุดผสม (grid/cartesian product)
    X = StandardScaler().fit_transform(F); k = df["label"].nunique(); rows = []
    # ทดสอบ:
    # - n_init: จำนวนครั้งที่สุ่มจุดเริ่มต้นแล้วเลือกผลดีที่สุด [1, 10, 20]
    # - init: วิธีเลือกจุดเริ่มต้น ["k-means++", "random"]
    # - max_iter: จำนวนรอบสูงสุดในการอัปเดตจุดศูนย์กลางต่อ 1 ครั้งที่รัน [10, 100, 300]
    # - algorithm: อัลกอริทึมคำนวณระยะห่าง ["lloyd", "elkan"]
    for ni, init, mi, algo in product([1, 10, 20], ["k-means++", "random"], [10, 100, 300], ["lloyd", "elkan"]):
        km = KMeans(k, n_init=ni, init=init, max_iter=mi, algorithm=algo, random_state=SEED).fit(X)
        # บันทึกจำนวนรอบจริงที่ใช้ (km.n_iter_), ค่า inertia, silhouette และ ARI_all ของแต่ละชุดค่าพารามิเตอร์
        rows.append(dict(n_init=ni, init=init, max_iter=mi, algorithm=algo, n_iter=km.n_iter_, inertia=km.inertia_,
                         silhouette=silhouette_score(X, km.labels_), ARI_all=adjusted_rand_score(y, km.labels_)))
    # บันทึกผลทั้งหมดลง results/tuning_params.csv
    pd.DataFrame(rows).round(3).to_csv(f"{RES}/tuning_params.csv", index=False)
    print("[tune_kmean] saved tuning_*.csv")
