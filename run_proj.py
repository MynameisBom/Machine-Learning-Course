# -*- coding: utf-8 -*-
"""
run_proj.py
ไฟล์หลักสำหรับรันทั้งโปรเจกต์ตั้งแต่ต้นจนจบ:
  โหลดข้อมูล -> สำรวจ/วาดกราฟ -> เตรียมข้อมูล -> baseline -> fine-tune -> ประเมินผล
วิธีรัน:  python run_proj.py
"""
import os
import pandas as pd
import load_data as ld
import preprocess as pp
import plot_data as pl
import decision_tree as dt
import fine_tune as ft
import dt_test as ev

CSV_DIR = "result_csv"


def main():
    # 1) โหลดข้อมูล
    train_df, test_df = ld.load_mitbih()
    train_df.head(10).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    train_df.describe().T.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))

    # 2) สำรวจข้อมูล (EDA)
    pl.plot_class_distribution(train_df["label"])
    pl.plot_sample_beats(train_df)
    pl.plot_mean_by_class(train_df)
    train_df["label"].value_counts().sort_index().rename("count").to_csv(
        os.path.join(CSV_DIR, "03_class_count.csv"))

    # 3) เตรียมข้อมูล
    X_train, X_val, y_train, y_val, X_test, y_test = pp.prepare(train_df, test_df)
    pd.concat([X_train, y_train], axis=1).to_csv(os.path.join(CSV_DIR, "train_data.csv"), index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(os.path.join(CSV_DIR, "test_data.csv"), index=False)

    # 4) Baseline Decision Tree
    base = dt.train_baseline(X_train, y_train, X_val, y_val)

    # 5) ปรับจูนพารามิเตอร์
    best = ft.tune(X_train, y_train, X_val, y_val)

    # 6) ประเมินบนชุดทดสอบและเปรียบเทียบ
    ev.compare(base, best, X_test, y_test)
    print("เสร็จสิ้น! ดูผลลัพธ์ใน result_csv/ และ result_plot/")


if __name__ == "__main__":
    main()
