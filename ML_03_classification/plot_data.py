# -*- coding: utf-8 -*-
"""
plot_data.py
หน้าที่: รวมฟังก์ชันวาดกราฟทั้งหมดของโปรเจกต์ และบันทึกลงโฟลเดอร์ result_plot/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ไม่ต้องเปิดหน้าต่างกราฟ บันทึกเป็นไฟล์อย่างเดียว
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
from sklearn.metrics import ConfusionMatrixDisplay

from load_data import CLASS_NAMES

PLOT_DIR = "result_plot"
os.makedirs(PLOT_DIR, exist_ok=True)


def _save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=150)
    plt.close()


def plot_class_distribution(y, name="02_class_distribution.png"):
    """กราฟแท่งแสดงจำนวนตัวอย่างในแต่ละคลาส"""
    counts = y.value_counts().sort_index()
    plt.figure(figsize=(7, 4))
    plt.bar([CLASS_NAMES[i] for i in counts.index], counts.values, color="steelblue")
    plt.xticks(rotation=20)
    plt.ylabel("จำนวนตัวอย่าง (Count)")
    plt.title("Class distribution")
    _save(name)


def plot_sample_beats(df, name="02_sample_beats.png"):
    """วาดสัญญาณ ECG ตัวอย่าง 1 จังหวะต่อคลาส"""
    feat = [c for c in df.columns if c != "label"]
    plt.figure(figsize=(10, 6))
    for k, cls in enumerate(sorted(df["label"].unique())):
        row = df[df["label"] == cls].iloc[0][feat].values
        plt.subplot(3, 2, k + 1)
        plt.plot(row)
        plt.title(CLASS_NAMES[cls], fontsize=9)
    _save(name)


def plot_mean_by_class(df, name="02_mean_by_class.png"):
    """สัญญาณ ECG เฉลี่ยของแต่ละคลาส เพื่อดูความต่างของรูปคลื่น"""
    feat = [c for c in df.columns if c != "label"]
    plt.figure(figsize=(9, 5))
    for cls in sorted(df["label"].unique()):
        plt.plot(df[df["label"] == cls][feat].mean().values, label=CLASS_NAMES[cls])
    plt.xlabel("Time step")
    plt.ylabel("Amplitude (normalized)")
    plt.legend()
    plt.title("Mean ECG beat per class")
    _save(name)


def plot_tree_model(model, name, max_depth=3):
    """วาดต้นไม้ตัดสินใจ (แสดงเฉพาะ max_depth ชั้นแรกเพื่อให้อ่านง่าย)"""
    plt.figure(figsize=(20, 9))
    plot_tree(model, max_depth=max_depth, filled=True, fontsize=7,
              class_names=[CLASS_NAMES[i] for i in model.classes_])
    _save(name)


def plot_feature_importance(model, name, top=20):
    """กราฟแท่งแสดงฟีเจอร์ (time step) ที่สำคัญที่สุดต่อการตัดสินใจ"""
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:top]
    plt.figure(figsize=(9, 5))
    sns.barplot(x=imp[idx], y=[f"f{i}" for i in idx], color="darkorange")
    plt.xlabel("Importance")
    plt.title(f"Top {top} feature importance")
    _save(name)


def plot_depth_curve(depth_df, name="05_depth_curve.png"):
    """กราฟเปรียบเทียบความแม่นยำ train/validation เมื่อเปลี่ยน max_depth (ดู overfitting)"""
    plt.figure(figsize=(7, 4))
    plt.plot(depth_df["max_depth"], depth_df["train_acc"], marker="o", label="Train")
    plt.plot(depth_df["max_depth"], depth_df["val_acc"], marker="o", label="Validation")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy vs max_depth")
    _save(name)


def plot_top_params(grid_df, name="05_top_params.png", top=10):
    """กราฟแท่งแสดงชุดพารามิเตอร์ที่ได้คะแนน CV ดีที่สุด"""
    d = grid_df.sort_values("mean_test_score", ascending=False).head(top)
    labels = [str(p) for p in d["params"]]
    plt.figure(figsize=(10, 5))
    plt.barh(range(len(d)), d["mean_test_score"].values, color="seagreen")
    plt.yticks(range(len(d)), labels, fontsize=6)
    plt.gca().invert_yaxis()
    plt.xlabel("CV macro-F1")
    plt.title(f"Top {top} parameter sets")
    _save(name)


def plot_confusion(y_true, y_pred, labels, name, title):
    """Confusion matrix แบบ normalize ตามแถว (แสดงเป็นสัดส่วนของคลาสจริง)"""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, normalize="true",
        display_labels=[CLASS_NAMES[i].split()[0] for i in labels],
        cmap="Blues", ax=ax, values_format=".2f")
    ax.set_title(title)
    _save(name)


def plot_compare_models(cmp_df, name="06_compare_models.png"):
    """กราฟเปรียบเทียบ baseline กับโมเดลที่ปรับจูนแล้ว"""
    cmp_df.set_index("model")[["accuracy", "macro_f1", "weighted_f1"]].plot(
        kind="bar", figsize=(7, 4))
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.title("Baseline vs Tuned")
    _save(name)
