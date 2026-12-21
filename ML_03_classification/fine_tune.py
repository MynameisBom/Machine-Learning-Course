# -*- coding: utf-8 -*-
"""
fine_tune.py
หน้าที่: ปรับจูน hyperparameter ของ Decision Tree ด้วย GridSearchCV (Stratified K-Fold)
         ใช้ macro-F1 เป็นเกณฑ์ เพราะข้อมูลแต่ละคลาสมีจำนวนไม่เท่ากัน
         บันทึกโมเดลที่ดีที่สุดเป็น model/dt_best.pkl
"""
import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score

import plot_data as pl

MODEL_DIR, CSV_DIR = "model", "result_csv"

# พื้นที่ค้นหาพารามิเตอร์
PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [5, 8, 10, 15, 20, None],
    "min_samples_split": [2, 10, 30],
    "min_samples_leaf": [1, 5, 10],
    "class_weight": [None, "balanced"],
}


def depth_curve(X_train, y_train, X_val, y_val, depths=range(2, 31, 2)):
    """ทดลองเปลี่ยน max_depth ทีละค่า เพื่อดูจุดที่เริ่ม overfitting"""
    rows = []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
        rows.append({
            "max_depth": d,
            "train_acc": accuracy_score(y_train, m.predict(X_train)),
            "val_acc": accuracy_score(y_val, m.predict(X_val)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)
    pl.plot_depth_curve(df)
    return df


def tune(X_train, y_train, X_val, y_val, cv=3):
    """ค้นหาพารามิเตอร์ที่ดีที่สุด แล้วบันทึกโมเดล"""
    depth_curve(X_train, y_train, X_val, y_val)

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        PARAM_GRID, scoring="f1_macro", cv=skf, n_jobs=-1, verbose=1,
    )
    grid.fit(X_train, y_train)

    # บันทึกผลทุกชุดพารามิเตอร์
    gdf = pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    gdf.sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)
    pl.plot_top_params(gdf)

    # บันทึกพารามิเตอร์ที่ดีที่สุด
    pd.DataFrame([{**grid.best_params_, "cv_macro_f1": grid.best_score_}]).to_csv(
        os.path.join(CSV_DIR, "05_best_params.csv"), index=False)
    print("Best params:", grid.best_params_, "| CV macro-F1 = %.4f" % grid.best_score_)

    best = grid.best_estimator_
    imp = pd.DataFrame({"feature": X_train.columns, "importance": best.feature_importances_})
    imp.sort_values("importance", ascending=False).to_csv(
        os.path.join(CSV_DIR, "05_best_feature_importance.csv"), index=False)
    pl.plot_tree_model(best, "05_best_tree.png")
    pl.plot_feature_importance(best, "05_best_feature_importance.png")

    joblib.dump(best, os.path.join(MODEL_DIR, "dt_best.pkl"))
    return best
