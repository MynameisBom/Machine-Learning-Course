"""Step 4: metrics -> results/evaluation.csv."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from config import *  # นำเข้าค่าคงที่และเส้นทางโฟลเดอร์ เช่น RES จาก config.py

def purity(y, c):
    # สร้างตารางไขว้ (crosstab) ระหว่างกลุ่มที่ได้จากโมเดล (c) กับคลาสจริง (y)
    # ct.max(1).sum() คือผลรวมจำนวนสมาชิกคลาสหลักของแต่ละกลุ่ม แล้วหารด้วยจำนวนข้อมูลทั้งหมด
    ct = pd.crosstab(c, y)
    return ct.max(1).sum() / ct.values.sum()

def evaluate(X, c, y):
    # คำนวณตัวชี้วัด 6 ค่า:
    # - Silhouette: ความเกาะกลุ่มและแยกห่างกันของกลุ่ม (ยิ่งสูงยิ่งดี ช่วง -1 ถึง 1)
    # - Davies_Bouldin: อัตราส่วนระยะห่างในกลุ่มเทียบกับระหว่างกลุ่ม (ยิ่งต่ำยิ่งดี)
    # - Calinski_Harabasz: อัตราส่วนการกระจายระหว่างกลุ่มต่อการกระจายในกลุ่ม (ยิ่งสูงยิ่งดี)
    # - ARI (Adjusted Rand Index): ความสอดคล้องของกลุ่มกับคลาสจริงแบบปรับแก้ความบังเอิญ (ยิ่งใกล้ 1 ยิ่งตรง)
    # - NMI (Normalized Mutual Information): ข้อมูลร่วมระหว่างกลุ่มกับคลาสจริงแบบปรับสเกล (0 ถึง 1 ยิ่งสูงยิ่งตรง)
    # - Purity: สัดส่วนข้อมูลที่อยู่ในกลุ่มเดียวกับคลาสส่วนใหญ่ของกลุ่มนั้น (0 ถึง 1 ยิ่งสูงยิ่งบริสุทธิ์)
    return dict(Silhouette=silhouette_score(X, c), Davies_Bouldin=davies_bouldin_score(X, c),
                Calinski_Harabasz=calinski_harabasz_score(X, c), ARI=adjusted_rand_score(y, c),
                NMI=normalized_mutual_info_score(y, c), Purity=purity(y, c))

def run():
    # อ่านไฟล์ฟีเจอร์และไฟล์ผลการจัดกลุ่มจากขั้นตอนที่ 3
    feats = pd.read_csv(f"{RES}/ecg_features.csv")
    res = pd.read_csv(f"{RES}/cluster_result.csv")

    # ปรับสเกลฟีเจอร์ X ด้วย StandardScaler เพื่อให้หน่วยและสเกลตรงกับตอนรัน K-Means
    X = StandardScaler().fit_transform(feats.drop(columns="label"))
    rows = []

    # วนลูปทุกคอลัมน์ผลการจัดกลุ่มที่ขึ้นต้นด้วย "cluster_k" (เช่น cluster_k2, cluster_k5)
    for col in [c for c in res.columns if c.startswith("cluster_k")]:
        # ดึงตัวเลขจำนวนกลุ่ม k ออกจากชื่อคอลัมน์
        k = int(col.split("k")[-1])
        # ถ้า k == 2 ให้เทียบกับสถานะผิดปกติ (is_abnormal); ถ้าเป็นค่า k อื่นให้เทียบกับทุกคลาสจริง (label)
        ref, name = (res["is_abnormal"], "Normal vs abnormal") if k == 2 else (res["label"], "All classes")
        rows.append({"Model": f"K-Means, k = {k}", "Compared with": name, **evaluate(X, res[col], ref)})

    # ปัดทศนิยม 3 ตำแหน่ง บันทึกลง results/evaluation.csv และพิมพ์ตารางสรุปออกทางหน้าจอ
    out = pd.DataFrame(rows).round(3)
    out.to_csv(f"{RES}/evaluation.csv", index=False)
    print(out.to_string(index=False))
