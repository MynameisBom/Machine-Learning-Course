# -*- coding: utf-8 -*-
"""
preprocess.py
หน้าที่: เตรียมข้อมูลก่อนสอนโมเดล
  1) ลบแถวซ้ำและค่าที่หายไป
  2) แยก X (ฟีเจอร์) และ y (label)
  3) แบ่ง train/validation แบบ stratified (รักษาสัดส่วนคลาส)
  4) (ทางเลือก) ลดความไม่สมดุลของคลาสด้วยการสุ่มลดตัวอย่างคลาสใหญ่
หมายเหตุ: Decision Tree ไม่ต้อง scale ข้อมูล และสัญญาณถูก normalize 0-1 มาแล้ว
"""
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def clean(df):
    """ลบแถวซ้ำและแถวที่มีค่าว่าง"""
    before = len(df)
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    print(f"[clean] {before} -> {len(df)} แถว")
    return df


def split_xy(df):
    """แยกฟีเจอร์ (X) กับ label (y)"""
    X = df.drop(columns=["label"])
    y = df["label"]
    return X, y


def undersample(df, max_per_class=10000):
    """
    สุ่มลดตัวอย่างของคลาสที่ใหญ่เกินไป (เช่น คลาส N มีราว 72,000 แถว)
    เพื่อให้เทรนเร็วขึ้นและลดอคติต่อคลาสใหญ่ ไม่แตะคลาสที่มีน้อยกว่า max_per_class
    """
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=min(len(g), max_per_class), random_state=RANDOM_STATE))
    out = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return out


def prepare(train_df, test_df, val_size=0.2, balance=True, max_per_class=10000):
    """
    ทำขั้นตอนเตรียมข้อมูลทั้งหมด
    คืนค่า: X_train, X_val, y_train, y_val, X_test, y_test
    """
    train_df = clean(train_df)
    test_df = clean(test_df)

    if balance:
        train_df = undersample(train_df, max_per_class)
        print("[balance] จำนวนตัวอย่างต่อคลาสหลังสุ่มลด:")
        print(train_df["label"].value_counts().sort_index().to_string())

    X, y = split_xy(train_df)
    X_test, y_test = split_xy(test_df)

    # แบ่ง train/validation แบบ stratify เพื่อให้สัดส่วนคลาสเท่ากัน
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_val, y_train, y_val, X_test, y_test
