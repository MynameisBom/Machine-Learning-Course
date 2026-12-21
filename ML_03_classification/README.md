# ML-03-Classification

โปรเจกต์จำแนกประเภทของจังหวะการเต้นหัวใจ (Heartbeat Classification) จากสัญญาณไฟฟ้าหัวใจ (Electrocardiogram: ECG) ด้วยโมเดล **Decision Tree**
โดยจำแนกเป็น 5 คลาสตามมาตรฐาน AAMI ได้แก่ N (ปกติ), S, V, F และ Q โปรเจกต์ประกอบด้วยการโหลดข้อมูล การสำรวจข้อมูลด้วยกราฟ การเตรียมข้อมูล
การสร้างโมเดล การปรับจูนพารามิเตอร์ และการทดสอบ ผลลัพธ์ถูกบันทึกเป็นไฟล์ `.csv` และแสดงด้วยกราฟ

### ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| --- | --- |
| ชุดข้อมูล | [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| ข้อมูลดิบที่ใช้ | `mitbih_test.csv` จำนวน 21,892 แถว (1 แถว = 1 จังหวะหัวใจ), ไม่มี header |
| ค่าว่าง / แถวซ้ำ | ไม่พบค่าว่างและแถวซ้ำ (0 แถว) |
| ฟีเจอร์ | 187 ฟีเจอร์ (`f0`–`f186`) คือแอมพลิจูดของสัญญาณ ECG ตามลำดับเวลา normalize เป็นช่วง 0–1 แล้ว |
| คลาส (label) | 0 = N (ปกติ) · 1 = S (Supraventricular) · 2 = V (Ventricular) · 3 = F (Fusion) · 4 = Q (Unknown) |
| ความไม่สมดุลของคลาส | N 18,118 · S 556 · V 1,448 · F 162 · Q 1,608 (คลาส N คิดเป็น 82.8%) |
| การแบ่งข้อมูล | Train 80% / Test 20% แบบ stratified, `random_state=42` (17,513 / 4,379 แถว) |
| การเตรียมข้อมูล | สุ่มลดคลาส N ให้เหลือ 10,000 แถว (ชุด Train) → 13,019 แถว แล้วแบ่ง Train / Validation = 80 / 20 แบบ stratified (10,415 / 2,604 แถว) |
| อัลกอริทึม | `DecisionTreeClassifier`, `random_state=42` |
| โมเดล | Baseline (ค่า default) และ Tuned (GridSearchCV) |
| การปรับจูน | GridSearchCV, Stratified 3-fold CV, 80 ชุดพารามิเตอร์ (240 fits), เกณฑ์ = macro-F1 |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1-score (macro), Confusion Matrix |

> **หมายเหตุ:** ถ้ามีไฟล์ `mitbih_train.csv` วางไว้ใน `data/` ด้วย โปรแกรมจะใช้การแบ่ง train/test เดิมของ Kaggle แทนการแบ่งเอง
> ซึ่งตัวเลขผลลัพธ์ด้านล่างจะเปลี่ยนไปเมื่อรันใหม่
>
> ชุดข้อมูลที่สอง (`ECGCvdata-selected-columns.csv`) มีเฉพาะค่าความยาวช่วงคลื่นและ**ไม่มีคอลัมน์ label** จึงไม่ได้นำมาใช้จำแนกในโปรเจกต์นี้

## ผังงาน (Flowchart)

```mermaid
flowchart TD
    A([เริ่มต้น]) --> B[load_data.py<br/>โหลดข้อมูล ECG 187 ฟีเจอร์ + label]
    B --> C[plot_data.py<br/>สำรวจข้อมูล: การกระจายคลาส, รูปคลื่นตัวอย่าง]
    C --> D[preprocess.py<br/>ลบซ้ำ/ค่าว่าง, สุ่มลดคลาส N, แบ่ง Train/Val]
    D --> E[decision_tree.py<br/>Baseline Decision Tree]
    D --> F[fine_tune.py<br/>GridSearchCV 3-fold, macro-F1]
    E --> G[(model/dt_base.pkl)]
    F --> H[(model/dt_best.pkl)]
    G --> I[dt_test.py<br/>ทดสอบบน Test set]
    H --> I
    I --> J[Accuracy, Precision, Recall, F1, Confusion Matrix]
    J --> K[บันทึกผลลง result_csv/ และ result_plot/]
    K --> L([จบ])
```

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── run_proj.py           # รันทั้งโปรเจกต์
├── load_data.py          # ขั้นที่ 1: โหลดข้อมูล -> result_csv/01_*.csv
├── plot_data.py          # ขั้นที่ 2: กราฟสำรวจข้อมูล -> result_plot/02_*.png (และกราฟอื่นๆ ของโปรเจกต์)
├── preprocess.py         # ขั้นที่ 3: เตรียมข้อมูล -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py      # ขั้นที่ 4: Baseline -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py          # ขั้นที่ 5: GridSearchCV -> result_csv/05_*.csv, model/dt_best.pkl
├── dt_test.py            # ขั้นที่ 6: ทดสอบและเปรียบเทียบโมเดล -> result_csv/06_*.csv, result_plot/06_*.png
├── requirements.txt      # รายชื่อแพ็กเกจ Python
├── data/                 # ข้อมูลดิบ: mitbih_test.csv (และ mitbih_train.csv ถ้ามี)
├── result_csv/           # ผลลัพธ์ทั้งหมดแบบ .csv
├── result_plot/          # กราฟทั้งหมดแบบ .png
└── model/                # โมเดลที่บันทึกไว้ (.pkl)
```

## ข้อมูลนำเข้า การเตรียมข้อมูล และกระบวนการเรียนรู้

**ข้อมูลนำเข้า:** 1 แถว = สัญญาณ ECG 1 จังหวะหัวใจ ความยาว 187 จุดเวลา คอลัมน์สุดท้ายคือ label ของคลาส

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_class_distribution.png" alt="การกระจายของคลาส"></td>
    <td align="center" width="50%"><img src="result_plot/02_mean_by_class.png" alt="รูปคลื่นเฉลี่ยของแต่ละคลาส"></td>
  </tr>
  <tr>
    <td align="center"><b>การกระจายของคลาส</b><br/>คลาส N มีมากที่สุด คลาสอื่นมีน้อยกว่ามาก (ข้อมูลไม่สมดุล)</td>
    <td align="center"><b>รูปคลื่นเฉลี่ยของแต่ละคลาส</b><br/>รูปร่างคลื่นของแต่ละคลาสแตกต่างกัน โมเดลจึงมีสิ่งให้เรียนรู้</td>
  </tr>
</table>

**ขั้นตอนการเตรียมข้อมูล**
1. ลบแถวซ้ำและแถวที่มีค่าว่าง
2. แยกฟีเจอร์ X (187 คอลัมน์) และ label y
3. สุ่มลดจำนวนตัวอย่างของคลาสที่ใหญ่เกินไปให้ไม่เกิน 10,000 แถวต่อคลาส (มีผลกับคลาส N เท่านั้น)
4. แบ่ง Train / Validation = 80 / 20 แบบ stratified ส่วน Test set แยกไว้ใช้ประเมินผลครั้งสุดท้าย
5. ไม่ต้อง scale เพิ่ม เพราะ Decision Tree ไม่ไวต่อสเกลของข้อมูล และสัญญาณถูก normalize มาแล้ว

**กระบวนการเรียนรู้:** Decision Tree สร้างต้นไม้ตัดสินใจโดยเลือกเงื่อนไข "ค่าที่จุดเวลา t มากกว่าเกณฑ์หรือไม่" ที่แบ่งข้อมูลได้บริสุทธิ์ที่สุด
(วัดด้วย Gini หรือ Entropy) แล้วแตกกิ่งต่อไปจนถึงใบที่ระบุคลาส โมเดล Baseline ไม่จำกัดความลึก ส่วนโมเดล Tuned ปรับพารามิเตอร์ด้วย GridSearchCV

---

### ผลการจำแนก (Classification Performance)

ผลบน **Test set** (4,379 จังหวะ) ที่โมเดลไม่เคยเห็นมาก่อน

| โมเดล | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ความลึก | จำนวนใบ |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, Baseline | 0.920 | 0.669 | 0.726 | 0.694 | 39 | 532 |
| Decision Tree, Tuned | **0.939** | **0.737** | 0.713 | **0.723** | **15** | **297** |

| คลาส (Tuned) | Precision | Recall | F1 | จำนวนใน Test |
|---|---:|---:|---:|---:|
| N (ปกติ) | 0.967 | 0.969 | 0.968 | 3,624 |
| S | 0.590 | 0.559 | 0.574 | 111 |
| V | 0.822 | 0.810 | 0.816 | 290 |
| F | 0.417 | 0.312 | 0.357 | 32 |
| Q | 0.889 | 0.916 | 0.902 | 322 |

**สรุป:** โมเดล Tuned ได้ Accuracy 93.9% สูงกว่า Baseline 1.9 จุดเปอร์เซ็นต์ และ Macro-F1 สูงขึ้น 3.0 จุด (0.694 → 0.723) ด้วยต้นไม้ที่เล็กลงเกือบครึ่ง (532 → 297 ใบ)
Baseline เกิด overfitting (Train accuracy = 1.000 แต่ Validation = 0.920)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion matrix ของโมเดล Tuned"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="ความสำคัญของฟีเจอร์ของโมเดล Tuned"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (Tuned)</b><br/>คลาส N, Q และ V ถูกทายถูกสูง (0.97, 0.92, 0.81) ส่วนคลาส S และ F ถูกทายผิดเป็น N บ่อย (0.39 และ 0.34)</td>
    <td align="center"><b>ความสำคัญของฟีเจอร์ (Tuned)</b><br/>ฟีเจอร์ที่สำคัญที่สุดคือ f3 (0.21) และ f0 (0.15) ซึ่งอยู่ช่วงต้นของสัญญาณ 10 ฟีเจอร์แรกรวมกันได้ 0.69</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_sample_beats.png" alt="รูปคลื่น ECG ตัวอย่างของแต่ละคลาส"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_tree.png" alt="ต้นไม้ตัดสินใจของโมเดล Tuned"></td>
  </tr>
  <tr>
    <td align="center"><b>รูปคลื่น ECG ตัวอย่าง</b><br/>จังหวะ 1 ครั้งต่อคลาส</td>
    <td align="center"><b>ต้นไม้ตัดสินใจ (Tuned)</b><br/>แสดง 3 ชั้นแรกของต้นไม้</td>
  </tr>
</table>

---

### การปรับจูนพารามิเตอร์ของ Decision Tree (Fine-Tuning)

ค่าในตารางคือค่าเฉลี่ยของ CV macro-F1 (และค่าสูงสุดในวงเล็บ) ของทุกชุดพารามิเตอร์ที่ใช้ค่านั้น

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลต่อผลลัพธ์ |
|---|---|---|
| `max_depth` | 5, 10, 15, 20, 25 | **มีผลมากที่สุด** depth 5 ได้ 0.596 (0.613) ส่วน depth 15–25 ได้ราว 0.70 (0.735–0.736) ความลึกที่มากกว่า 15 ไม่ช่วยเพิ่มแล้ว |
| `min_samples_split` | 2, 20 | ค่า 2 ได้ 0.682 ส่วนค่า 20 ได้ 0.663 |
| `min_samples_leaf` | 1, 5 | ต่างกันน้อย: 0.679 (0.735) กับ 0.666 (0.736) |
| `criterion` | gini, entropy | entropy ได้ 0.676 (0.736) สูงกว่า gini 0.669 (0.733) เล็กน้อย |
| `class_weight` | None, balanced | None ได้ 0.690 ส่วน balanced ได้ 0.654 ในการทดลองนี้ `balanced` ไม่ช่วย เพราะได้สุ่มลดคลาส N ไปก่อนแล้ว |

**พารามิเตอร์ที่ดีที่สุด:** `criterion=entropy`, `max_depth=15`, `min_samples_leaf=5`, `min_samples_split=2`, `class_weight=None` (CV macro-F1 = 0.736)

**ข้อสรุป:** การจำกัดขนาดของต้นไม้คือส่วนสำคัญที่สุดของการจูน กราฟ Validation accuracy ขึ้นสูงสุดราว 0.933 ที่ depth ประมาณ 8–10
หลังจากนั้นไม่ดีขึ้น ขณะที่ Train accuracy เพิ่มจาก 0.96 ไปเกือบ 1.00 (overfitting)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy เทียบกับ max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="เปรียบเทียบ Baseline กับ Tuned"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy เทียบกับ max_depth</b><br/>Validation accuracy หยุดเพิ่มที่ depth ราว 8–10 ขณะที่ช่องว่างกับ Train accuracy กว้างขึ้นเรื่อยๆ</td>
    <td align="center"><b>Baseline เทียบกับ Tuned</b><br/>โมเดล Tuned ดีกว่าทั้ง Accuracy, Macro-F1 และ Weighted-F1 บน Test set</td>
  </tr>
</table>

---

## เทคโนโลยีที่ใช้

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## วิธีติดตั้งบน Windows

รันคำสั่ง PowerShell ต่อไปนี้ที่โฟลเดอร์หลักของโปรเจกต์ แนะนำให้ใช้ **Python 3.10 ขึ้นไป (64-bit)**

### 1. ตั้งค่า Environment

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งแพ็กเกจ

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ชุดข้อมูล

ดาวน์โหลดข้อมูลจาก [Kaggle: ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แตกไฟล์ แล้ววางไว้ที่:

```text
data/mitbih_test.csv
data/mitbih_train.csv   (ถ้ามี)
```

ไฟล์ข้อมูลดิบมีขนาดใหญ่ (`mitbih_test.csv` ประมาณ 100 MB) จึงไม่ได้รวมไว้ใน repository นี้

### 4. รันโปรเจกต์

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

หรือรันทีละขั้น เช่น

```powershell
.\.venv\Scripts\python.exe decision_tree.py
.\.venv\Scripts\python.exe fine_tune.py
```

> **หมายเหตุ:** ในเครื่องที่ใช้ทดลอง (CPU 1 คอร์) การรันทั้งโปรเจกต์ใช้เวลาประมาณ 3 นาที โดยขั้น GridSearchCV ใช้เวลามากที่สุด

## สรุปผลการทดลอง

Decision Tree จำแนกจังหวะหัวใจเป็น 5 คลาสได้ Accuracy 93.9% และ Macro-F1 0.723 หลังปรับจูน คลาส N, Q และ V แยกได้ดี (F1 = 0.968, 0.902 และ 0.816)
ส่วนคลาส S และ F แยกยากที่สุด (F1 = 0.574 และ 0.357) เพราะมีตัวอย่างน้อยมาก (F มีเพียง 32 จังหวะใน Test set) และรูปคลื่นคล้ายกับคลาส N
ค่า Accuracy จึงสูงกว่า Macro-F1 อย่างชัดเจน เพราะคลาส N ที่มีจำนวนมากดึงค่าเฉลี่ยขึ้น ควรใช้ Macro-F1 และ Recall รายคลาสประกอบการประเมิน
สำหรับงานทางการแพทย์ที่ต้องตรวจจับจังหวะผิดปกติให้ได้

**ข้อจำกัด:** (1) Decision Tree ตัดสินจากค่าเดี่ยวทีละจุดเวลา จึงไม่ได้เรียนรู้รูปร่างคลื่นทั้งลูก (2) ผลมาจากการแบ่งข้อมูลหนึ่งรอบ (`random_state=42`)
และคลาส S, F มีตัวอย่างน้อย ตัวเลขของสองคลาสนี้จึงไม่นิ่ง (3) ใช้ข้อมูลจากไฟล์ `mitbih_test.csv` ไฟล์เดียวที่แบ่งเอง ไม่ใช่การแบ่ง train/test เดิมของ Kaggle

**แนวทางพัฒนาต่อ:** ใช้โมเดลรวม (ensemble) เช่น Random Forest, ใช้ CNN 1 มิติที่เรียนรู้รูปคลื่นโดยตรง หรือใช้เทคนิคจัดการข้อมูลไม่สมดุล เช่น SMOTE และทดสอบด้วย cross-validation หลายรอบ

## เอกสารอ้างอิง

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. *IEEE International Conference on Healthcare Informatics (ICHI)*.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.
