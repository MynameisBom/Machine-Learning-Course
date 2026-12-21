# -*- coding: utf-8 -*-
"""
decision_tree.py
หน้าที่: สร้างและเทรนโมเดล Decision Tree แบบ baseline (ค่า default เกือบทั้งหมด)
         บันทึกโมเดลเป็น model/dt_base.pkl และผลการประเมินลง result_csv/
"""
import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

import plot_data as pl

MODEL_DIR, CSV_DIR = "model", "result_csv"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)


def train_baseline(X_train, y_train, X_val, y_val):
    """เทรน Decision Tree แบบ baseline แล้วบันทึกผล"""
    # ไม่จำกัดความลึก -> มักเกิด overfitting ใช้เป็นจุดเปรียบเทียบกับโมเดลที่จูนแล้ว
    model = DecisionTreeClassifier(criterion="gini", random_state=42)
    model.fit(X_train, y_train)

    pred = model.predict(X_val)
    result = pd.DataFrame([{
        "model": "baseline",
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_acc": accuracy_score(y_train, model.predict(X_train)),
        "val_acc": accuracy_score(y_val, pred),
        "val_macro_f1": f1_score(y_val, pred, average="macro"),
    }])
    result.to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)
    print(result.to_string(index=False))

    # ความสำคัญของฟีเจอร์
    imp = pd.DataFrame({"feature": X_train.columns, "importance": model.feature_importances_})
    imp.sort_values("importance", ascending=False).to_csv(
        os.path.join(CSV_DIR, "04_baseline_feature_importance.csv"), index=False)

    pl.plot_tree_model(model, "04_baseline_tree.png")
    pl.plot_feature_importance(model, "04_baseline_feature_importance.png")

    joblib.dump(model, os.path.join(MODEL_DIR, "dt_base.pkl"))
    return model
