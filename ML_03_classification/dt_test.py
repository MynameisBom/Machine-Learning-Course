# -*- coding: utf-8 -*-
"""
dt_test.py
หน้าที่: ประเมินโมเดล baseline และโมเดลที่จูนแล้วบนชุดทดสอบ (test set) ที่โมเดลไม่เคยเห็น
         สร้าง classification report, confusion matrix, ไฟล์ผลทำนาย และตารางเปรียบเทียบ
"""
import os
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, classification_report)

import plot_data as pl

CSV_DIR = "result_csv"


def evaluate(model, X_test, y_test, tag):
    """ประเมินโมเดลเดียว แล้วบันทึกผลโดยใช้ tag = 'baseline' หรือ 'tuned'"""
    pred = model.predict(X_test)

    # รายงาน precision / recall / f1 ต่อคลาส
    rep = pd.DataFrame(classification_report(y_test, pred, output_dict=True, zero_division=0)).T
    rep.to_csv(os.path.join(CSV_DIR, f"06_report_{tag}.csv"))

    # ผลทำนายรายแถว
    pd.DataFrame({"y_true": y_test.values, "y_pred": pred}).to_csv(
        os.path.join(CSV_DIR, f"06_prediction_{tag}.csv"), index=False)

    pl.plot_confusion(y_test, pred, sorted(y_test.unique()),
                      f"06_confusion_matrix_{tag}.png", f"Confusion matrix ({tag})")

    return {
        "model": tag,
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "weighted_f1": f1_score(y_test, pred, average="weighted"),
    }


def compare(base, best, X_test, y_test):
    """ประเมินทั้งสองโมเดลและทำตารางเปรียบเทียบ"""
    rows = [evaluate(base, X_test, y_test, "baseline"),
            evaluate(best, X_test, y_test, "tuned")]
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    pl.plot_compare_models(cmp_df)
    print(cmp_df.to_string(index=False))
    return cmp_df
