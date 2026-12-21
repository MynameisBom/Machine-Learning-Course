# -*- coding: utf-8 -*-
"""
load_data.py
หน้าที่: โหลดข้อมูล ECG จากไฟล์ CSV (ชุดข้อมูล Kaggle: shayanfazeli/heartbeat - MIT-BIH)
รูปแบบข้อมูล: ไม่มี header, 187 คอลัมน์แรกคือค่าสัญญาณ ECG 1 จังหวะหัวใจ (ถูก normalize แล้ว 0-1)
              คอลัมน์สุดท้าย (คอลัมน์ที่ 188) คือ label ของคลาส
"""
import os
import pandas as pd

# โฟลเดอร์เก็บข้อมูลดิบ (นำไฟล์ mitbih_train.csv, mitbih_test.csv จาก Kaggle มาวางไว้ที่นี่)
DATA_DIR = "data"

# ชื่อคลาสของ MIT-BIH ตามมาตรฐาน AAMI
CLASS_NAMES = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}


def load_mitbih(data_dir=DATA_DIR):
    """โหลดชุด train และ test ของ MIT-BIH แล้วคืนค่าเป็น DataFrame"""
    train_path = os.path.join(data_dir, "mitbih_train.csv")
    test_path = os.path.join(data_dir, "mitbih_test.csv")

    # ตรวจว่ามีไฟล์ครบหรือไม่ ถ้าไม่มีให้แจ้งผู้ใช้ชัดเจน
    for p in (train_path, test_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"ไม่พบไฟล์ {p}\n"
                "กรุณาดาวน์โหลดจาก https://www.kaggle.com/datasets/shayanfazeli/heartbeat "
                "แล้ววางไว้ในโฟลเดอร์ data/"
            )

    # header=None เพราะไฟล์ไม่มีชื่อคอลัมน์
    train_df = pd.read_csv(train_path, header=None)
    test_df = pd.read_csv(test_path, header=None)

    # ตั้งชื่อคอลัมน์: f0..f186 คือค่าสัญญาณ, label คือคลาส
    n_feat = train_df.shape[1] - 1
    cols = [f"f{i}" for i in range(n_feat)] + ["label"]
    train_df.columns = cols
    test_df.columns = cols

    # label เป็นเลขจำนวนเต็ม
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)
    return train_df, test_df


if __name__ == "__main__":
    tr, te = load_mitbih()
    print("train:", tr.shape, "| test:", te.shape)
    print(tr["label"].value_counts().sort_index())
