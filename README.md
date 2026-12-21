# ML-03-Classification: จำแนกสัญญาณ ECG ด้วย Decision Tree

โปรเจกต์นี้ใช้โมเดล **Decision Tree** จำแนกประเภทของจังหวะการเต้นหัวใจ (heartbeat) จากสัญญาณไฟฟ้าหัวใจ (Electrocardiogram: ECG)
โดยใช้ชุดข้อมูล **MIT-BIH Arrhythmia** จาก Kaggle: <https://www.kaggle.com/datasets/shayanfazeli/heartbeat>

> **หมายเหตุเรื่องข้อมูลที่ใช้:** การทดลองนี้ใช้ไฟล์ `mitbih_test.csv` (21,892 จังหวะ) ไฟล์เดียว
> โดยแบ่งเป็น Train 80% (17,513 แถว) / Test 20% (4,379 แถว) แบบ stratified (`random_state=42`)
> ถ้ามี `mitbih_train.csv` วางไว้ใน `data/` ด้วย โปรแกรมจะใช้การแบ่งเดิมของ Kaggle แทนโดยอัตโนมัติ
>
> ชุดข้อมูลที่สอง (`ECGCvdata-selected-columns.csv` ของ akki2703) มีเฉพาะค่าความยาวช่วงคลื่น (hbpermin, Pseg, PQseg, QRSseg ฯลฯ)
> **ไม่มีคอลัมน์ label** จึงนำมาจำแนก (supervised) ไม่ได้ ในงานนี้จึงไม่ได้ใช้

## 1. ข้อมูลนำเข้า (Input)
| รายการ | รายละเอียด |
|---|---|
| ไฟล์ | `mitbih_train.csv`, `mitbih_test.csv` |
| ฟีเจอร์ | 187 ค่า/แถว = แอมพลิจูดของสัญญาณ ECG 1 จังหวะ (normalize 0-1 แล้ว) |
| Label | คอลัมน์ที่ 188: 0 = N (ปกติ), 1 = S (Supraventricular), 2 = V (Ventricular), 3 = F (Fusion), 4 = Q (ไม่ทราบ/Unknown) |
| ปัญหา | Multi-class classification, คลาสไม่สมดุล (คลาส N มากที่สุด) |

## 2. ผังงาน (Flowchart)
```mermaid
flowchart TD
    A[เริ่มต้น] --> B[load_data.py<br/>โหลด mitbih_train / mitbih_test]
    B --> C[plot_data.py<br/>สำรวจข้อมูล: การกระจายคลาส, รูปคลื่นตัวอย่าง]
    C --> D[preprocess.py<br/>ลบซ้ำ/ค่าว่าง, สุ่มลดคลาสใหญ่, แบ่ง Train/Val แบบ stratified]
    D --> E[decision_tree.py<br/>เทรน Decision Tree Baseline]
    D --> F[fine_tune.py<br/>GridSearchCV + Stratified 3-Fold, เกณฑ์ macro-F1]
    E --> G[(model/dt_base.pkl)]
    F --> H[(model/dt_best.pkl)]
    G --> I[dt_test.py<br/>ประเมินบน Test set]
    H --> I
    I --> J[Accuracy, Macro-F1, Confusion Matrix, Report]
    J --> K[บันทึกผลที่ result_csv/ และ result_plot/]
    K --> L[จบ]
```

## 3. ขั้นตอนการเตรียมข้อมูล
1. ลบแถวซ้ำและค่าที่หายไป
2. แยก X (187 ฟีเจอร์) และ y (label)
3. สุ่มลดจำนวนตัวอย่างของคลาสใหญ่ให้ไม่เกิน 10,000 แถว/คลาส (ลดอคติและลดเวลาเทรน)
4. แบ่ง Train/Validation = 80/20 แบบ stratified; ใช้ไฟล์ test เดิมเป็น Test set
5. ไม่ต้อง scale เพิ่ม เพราะ Decision Tree ไม่ไวต่อสเกล และข้อมูลถูก normalize มาแล้ว

## 4. กระบวนการเรียนรู้
- **Baseline**: `DecisionTreeClassifier(criterion="gini")` ไม่จำกัดความลึก
- **Fine-tune**: ค้นหา `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`
  ด้วย GridSearchCV (3-fold) โดยใช้ **macro-F1** เพราะคลาสไม่สมดุล
- ดูกราฟ Accuracy เทียบ `max_depth` เพื่อตรวจ overfitting

## 5. การประเมินผล
Accuracy, Macro-F1, Weighted-F1, Precision/Recall ต่อคลาส และ Confusion Matrix บนชุด **Test**
(Accuracy อย่างเดียวหลอกได้เมื่อคลาสไม่สมดุล จึงดู Macro-F1 และ Recall ของคลาสผิดปกติเป็นหลัก)

## 6. โครงสร้างโปรเจกต์
```
ML-03-Classification/
├── data/              # วางไฟล์ CSV จาก Kaggle ที่นี่
├── model/             # dt_base.pkl, dt_best.pkl
├── result_csv/        # ผลลัพธ์ตาราง
├── result_plot/       # กราฟ
├── load_data.py       # โหลดข้อมูล
├── preprocess.py      # เตรียมข้อมูล
├── plot_data.py       # วาดกราฟ
├── decision_tree.py   # Baseline
├── fine_tune.py       # ปรับจูนพารามิเตอร์
├── dt_test.py         # ประเมินผล
├── run_proj.py        # รันทั้งหมด
└── requirements.txt
```

## 7. วิธีใช้งาน (Windows)
```bash
git clone <URL ของ repository คุณ>
cd ML-03-Classification
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# ดาวน์โหลด mitbih_test.csv (และ mitbih_train.csv ถ้ามี) จาก Kaggle แล้ววางใน data/
python run_proj.py
```

## 8. สรุปผลการทดลอง
จำนวนตัวอย่างหลังสุ่มลดคลาสใหญ่ (Train ก่อนแบ่ง validation): N=10,000, S=445, V=1,158, F=130, Q=1,286

**ผลบน Test set (4,379 จังหวะ)**

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Baseline (ไม่จำกัดความลึก, depth=39) | 0.9203 | 0.6937 | 0.9231 |
| Tuned (entropy, max_depth=15, min_samples_leaf=5) | 0.9395 | 0.7235 | 0.9387 |

**F1 รายคลาสของโมเดล Tuned:** N = 0.968, S = 0.574, V = 0.816, F = 0.357, Q = 0.902

**พารามิเตอร์ที่ดีที่สุด (GridSearchCV, CV macro-F1 = 0.736):**
`criterion=entropy, max_depth=15, min_samples_split=2, min_samples_leaf=5, class_weight=None`

**ข้อสังเกต**
1. Baseline มี train accuracy = 1.00 แต่ validation เพียง 0.92 (depth 39, 532 ใบ) แสดงว่า overfitting
2. กราฟ `05_depth_curve.png` ชี้ว่า validation accuracy ขึ้นสูงสุดราว 0.93 ที่ depth ประมาณ 8-10 หลังจากนั้นแทบไม่ดีขึ้นขณะที่ train accuracy ยังสูงขึ้นเรื่อยๆ
3. การจูนช่วยให้ทั่วไปได้ดีขึ้น: Accuracy +1.9 จุด และ Macro-F1 +3.0 จุด
4. คลาสที่มีตัวอย่างน้อยยังแยกยาก โดยเฉพาะ **F (Fusion)** ที่ทดสอบมีเพียง 32 จังหวะ ถูกทายถูก 10 จังหวะ ส่วนที่เหลือถูกทายเป็น N, V ฯลฯ
   และ **S** ถูกทายสลับกับ N บ่อย (ดู `06_confusion_matrix_tuned.png`)
5. ฟีเจอร์ที่สำคัญที่สุดของโมเดล Tuned คือช่วงต้นของสัญญาณ (f0, f3) และ f100 ซึ่งสัมพันธ์กับตำแหน่งที่รูปคลื่นของแต่ละคลาสต่างกัน

**ข้อจำกัด:** Decision Tree ตัดสินจากค่าเดี่ยวทีละจุดเวลา จึงสู้โมเดลที่เรียนรู้รูปคลื่น (เช่น CNN, Random Forest) ไม่ได้
และผลของคลาส F, S มีความไม่แน่นอนสูงเพราะตัวอย่างน้อย ผลนี้มาจากการแบ่งข้อมูลหนึ่งรอบ (random_state=42)
