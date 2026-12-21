# ML-03-Classification: จำแนกสัญญาณ ECG ด้วย Decision Tree

โปรเจกต์นี้ใช้โมเดล **Decision Tree** จำแนกประเภทของจังหวะการเต้นหัวใจ (heartbeat) จากสัญญาณไฟฟ้าหัวใจ (Electrocardiogram: ECG)
โดยใช้ชุดข้อมูล **MIT-BIH Arrhythmia** จาก Kaggle: <https://www.kaggle.com/datasets/shayanfazeli/heartbeat>

> ชุดข้อมูลที่สอง (<https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset>) ใช้ขั้นตอนเดียวกันได้
> เพียงปรับ `load_data.py` ให้อ่านไฟล์และชื่อคอลัมน์ของชุดนั้น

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
# ดาวน์โหลด mitbih_train.csv และ mitbih_test.csv จาก Kaggle แล้ววางใน data/
python run_proj.py
```

## 8. สรุปผลการทดลอง
> รัน `python run_proj.py` แล้วนำตัวเลขจาก `result_csv/06_compare_models.csv` มาใส่ตารางนี้

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Baseline | _ใส่ค่า_ | _ใส่ค่า_ | _ใส่ค่า_ |
| Tuned | _ใส่ค่า_ | _ใส่ค่า_ | _ใส่ค่า_ |

**ผลลัพธ์ที่คาดว่าจะได้:** Baseline มักได้ train accuracy ใกล้ 100% แต่ต่ำกว่าบน test (overfitting);
โมเดลที่จูนแล้วควรทั่วไปได้ดีขึ้น คลาสที่เห็นน้อย (S, F) มักแยกยากกว่าคลาส N และ V
(ตรวจได้จาก `06_confusion_matrix_tuned.png`)

**ข้อจำกัด:** Decision Tree ตัดสินจากค่าเดี่ยวทีละจุดเวลา จึงสู้โมเดลที่เรียนรู้รูปคลื่น (เช่น CNN, Random Forest) ไม่ได้
