# -*- coding: utf-8 -*-
"""
load_data.py
หน้าที่: โหลดข้อมูล ECG จากไฟล์ CSV (ชุดข้อมูล Kaggle: shayanfazeli/heartbeat - MIT-BIH)
รูปแบบข้อมูล: ไม่มี header, 187 คอลัมน์แรกคือค่าสัญญาณ ECG 1 จังหวะหัวใจ (ถูก normalize แล้ว 0-1)
              คอลัมน์สุดท้าย (คอลัมน์ที่ 188) คือ label ของคลาส
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split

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


def _rename(df):
    """ตั้งชื่อคอลัมน์: f0..f186 คือค่าสัญญาณ, label คือคลาส"""
    cols = [f"f{i}" for i in range(df.shape[1] - 1)] + ["label"]
    df.columns = cols
    df["label"] = df["label"].astype(int)  # label เป็นเลขจำนวนเต็ม
    return df


def load_mitbih(data_dir=DATA_DIR):
    """
    โหลดข้อมูล MIT-BIH แล้วคืนค่า (train_df, test_df)
    - ถ้ามีทั้ง mitbih_train.csv และ mitbih_test.csv จะใช้ตามที่ Kaggle แบ่งไว้
    - ถ้ามีเฉพาะ mitbih_test.csv จะแบ่งเป็น train/test เอง 80/20 แบบ stratified
    """
    train_path = os.path.join(data_dir, "mitbih_train.csv")
    test_path = os.path.join(data_dir, "mitbih_test.csv")

    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"ไม่พบไฟล์ {test_path}\n"
            "กรุณาดาวน์โหลดจาก https://www.kaggle.com/datasets/shayanfazeli/heartbeat "
            "แล้ววางไว้ในโฟลเดอร์ data/"
        )

    # header=None เพราะไฟล์ไม่มีชื่อคอลัมน์
    test_df = pd.read_csv(test_path, header=None)
    if os.path.exists(train_path):
        train_df = pd.read_csv(train_path, header=None)
    else:
        print("[load] ไม่พบ mitbih_train.csv -> แบ่งจาก mitbih_test.csv แบบ 80/20")
        train_df, test_df = train_test_split(
            test_df, test_size=0.2, stratify=test_df.iloc[:, -1], random_state=42)
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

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
