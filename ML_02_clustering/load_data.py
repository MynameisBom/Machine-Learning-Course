"""Step 1: Kaggle CSV files -> results/ecg_raw.csv (balanced sample, column 'label' = class name)."""
import numpy as np, pandas as pd
from config import *  # นำเข้าค่าคงที่และฟังก์ชันช่วยจาก config.py เช่น SEED, RES, save_meta

# ตารางแปลงรหัสคลาสตัวเลข (0-4) ของชุดข้อมูล MIT-BIH เป็นชื่อคลาส
MITBIH = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}

def _balance(X, y, n_per_class):
    # สร้างตัวสุ่มแบบกำหนด seed คงที่ เพื่อให้สุ่มได้ชุดเดิมทุกครั้งที่รันซ้ำ
    rng = np.random.default_rng(SEED); idx = []
    # วนลูปตามแต่ละคลาส c ที่มีอยู่ใน y
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        # สุ่มเลือกดัชนีสูงสุดไม่เกิน n_per_class แบบไม่ซ้ำกัน (replace=False)
        idx += list(rng.choice(ci, min(n_per_class, len(ci)), replace=False))
    # เรียงลำดับดัชนีกลับให้เป็นระเบียบ แล้วคืนค่าข้อมูล X และป้ายกำกับ y เฉพาะแถวที่เลือก
    idx = np.sort(idx); return X[idx], y[idx]

def _synthetic(n=300, length=187):
    # สร้างข้อมูลคลื่นจำลอง (synthetic) สำหรับทดสอบรันระบบโดยไม่ต้องโหลดไฟล์จริง
    rng = np.random.default_rng(SEED); t = np.linspace(0, 1, length); g = lambda m, w: np.exp(-((t - m) / w) ** 2)
    # กำหนดรูปคลื่นสมมติของคลาส N, V และ S จากผลบวกของฟังก์ชันเกาส์เซียน
    shapes = {"N": g(.3, .02) + .25 * g(.6, .06), "V": g(.45, .07), "S": .6 * g(.25, .02) + .6 * g(.7, .03)}
    # เพิ่มสัญญาณรบกวนแบบ Gaussian noise ให้แต่ละรูปคลื่น แล้วซ้อนกันเป็นอาเรย์ X
    X = np.vstack([s + rng.normal(0, .03, (n, length)) for s in shapes.values()])
    # คืนค่า (สัญญาณ X, ป้ายกำกับ y, ความถี่สุ่ม 125 Hz, และชื่อคลาสปกติ "N")
    return X, np.repeat(list(shapes), n), 125, "N"

def run(dataset, paths, n_per_class=300, fs=None):
    # เลือกวิธีโหลดข้อมูลตามประเภทชุดข้อมูลที่ระบุ
    if dataset == "synthetic":
        X, y, fs, normal = _synthetic(n_per_class)
    elif dataset == "mitbih":                       # shayanfazeli/heartbeat : mitbih_train.csv
        # อ่าน CSV แบบไม่มีแถวหัวตาราง: คอลัมน์สุดท้าย [-1] คือป้ายกำกับคลาส, ที่เหลือ [:-1] คือสัญญาณ
        df = pd.read_csv(paths[0], header=None)
        X, y, fs, normal = df.iloc[:, :-1].values, df.iloc[:, -1].astype(int).map(MITBIH).values, fs or 125, "N"
    elif dataset == "ptbdb":                        # shayanfazeli/heartbeat : ptbdb_normal/abnormal.csv
        parts = []
        # วนอ่านหลายไฟล์ที่ส่งเข้ามา (เช่น ptbdb_normal.csv และ ptbdb_abnormal.csv)
        for p in paths:
            d = pd.read_csv(p, header=None)
            name = os.path.basename(p).lower()
            # ตั้งชื่อคลาสในคอลัมน์สุดท้ายตามชื่อไฟล์ ("Abnormal" หรือ "Normal")
            d.iloc[:, -1] = "Abnormal" if "abnormal" in name else "Normal"; parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        X, y, fs, normal = df.iloc[:, :-1].values, df.iloc[:, -1].values, fs or 125, "Normal"
    elif dataset == "cardiac":                      # akki2703/ecg-of-cardiac-ailments-dataset (one CSV)
        # อ่าน CSV แบบมีหัวตาราง และตัดคอลัมน์ขยะ "Unnamed" ออก
        df = pd.read_csv(paths[0]); df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed")]
        # ค้นหาคอลัมน์ป้ายกำกับอัตโนมัติ (ถ้าไม่เจอชื่อที่กำหนด ให้ใช้คอลัมน์สุดท้าย)
        lab = next((c for c in df.columns if str(c).lower() in ("target", "label", "class", "diagnosis")), df.columns[-1])
        y = df[lab].astype(str).values
        # เลือกเฉพาะคอลัมน์ที่เป็นตัวเลขมาเป็นสัญญาณฟีเจอร์ X
        X = df.drop(columns=[lab]).select_dtypes("number").values
        # หาชื่อคลาสปกติจากคำว่า "normal" ถ้าไม่พบให้ใช้คลาสแรกสุดเป็นค่าเริ่มต้น
        normal = next((c for c in np.unique(y) if "normal" in c.lower()), np.unique(y)[0])
        fs = fs or 250                              # ASSUMPTION: set --fs to the true sampling rate
    else:
        # แจ้ง error หากส่งชื่อ dataset ที่ระบบไม่รู้จักเข้ามา
        raise ValueError(dataset)

    # แปลง X เป็นทศนิยม (float) และกรองแถวที่มีค่า NaN ออกให้หมด
    X = X.astype(float); ok = ~np.isnan(X).any(1); X, y = X[ok], np.asarray(y)[ok]
    # สุ่มปรับสมดุลจำนวนตัวอย่างในแต่ละคลาสตาม n_per_class
    X, y = _balance(X, y, n_per_class)

    # จัดรูปตารางเป็นคอลัมน์ s0, s1, ... ตามความยาวสัญญาณ พร้อมคอลัมน์ 'label' แล้วบันทึกลง CSV
    out = pd.DataFrame(X, columns=[f"s{i}" for i in range(X.shape[1])]); out["label"] = y
    out.to_csv(f"{RES}/ecg_raw.csv", index=False)

    # บันทึกข้อมูลสรุปของชุดข้อมูล (จำนวนแถว, ความยาวคลื่น, fs, คลาสปกติ, จำนวนต่อคลาส) เป็น metadata
    save_meta({"dataset": dataset, "fs": fs, "normal": str(normal), "n_samples": len(out),
               "length": X.shape[1], "classes": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}})
    print(f"[load_data] {len(out)} beats, length {X.shape[1]}, fs={fs}, classes={load_meta()['classes']}")
