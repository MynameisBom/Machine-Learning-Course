# ML-02-Clustering

**ECG Clustering** คือโปรเจกต์ภาษา Python ที่ใช้อัลกอริทึม **K-Means** จัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ตามพฤติกรรมของรูปคลื่น ครอบคลุมตั้งแต่การโหลดข้อมูล กรองสัญญาณ สกัดคุณลักษณะ (Feature Extraction) จัดกลุ่ม ประเมินผล ไปจนถึงการปรับจูนพารามิเตอร์ ผลลัพธ์จะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลผ่านกราฟต่าง ๆ โดย**ไม่นำป้ายกำกับคลาส (Class Labels) มาใช้สอนโมเดล** แต่ใช้สำหรับประเมินผลลัพธ์เท่านั้น

## ขั้นตอนการทำงาน (Workflow)

# ML-02-Clustering

**ECG Clustering** คือโปรเจกต์ภาษา Python ที่ใช้อัลกอริทึม **K-Means** จัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ตามพฤติกรรมของรูปคลื่น ครอบคลุมตั้งแต่การโหลดข้อมูล กรองสัญญาณ สกัดคุณลักษณะ จัดกลุ่ม ประเมินผล ไปจนถึงการปรับจูนพารามิเตอร์ ผลลัพธ์จะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลผ่านกราฟต่าง ๆ โดย**ไม่นำป้ายกำกับคลาส (Class Labels) มาใช้สอนโมเดล** แต่ใช้สำหรับประเมินผลลัพธ์เท่านั้น

## ขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A["ชุดข้อมูล ECG จาก Kaggle"] --> B["load_data.py<br/>อ่าน CSV, ลบค่าว่าง NaN, สุ่มแบบสมดุล<br/>results/ecg_raw.csv"]
    B --> C["preprocess.py<br/>ตัวกรองความถี่ต่ำ Butterworth<br/>สกัด 17 คุณลักษณะต่อจังหวะหัวใจ<br/>results/ecg_features.csv"]
    C --> D["k_mean.py<br/>ปรับสเกล StandardScaler, หาค่า k ด้วย Elbow + Silhouette k = 2-10<br/>จัดกลุ่ม K-Means, ลดมิติด้วย PCA เหลือ 2D<br/>results/cluster_result.csv"]
    D --> E["evaluation.py<br/>คำนวณ Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>ARI, NMI, Purity<br/>results/evaluation.csv"]
    D --> F["tune_kmean.py<br/>จูนค่า scaler, k, n_init, init, max_iter, algorithm<br/>results/tuning_*.csv"]
    E --> G["plot_result.py<br/>สร้างกราฟ figures/*.png"]
    F --> G
    G --> H["สรุปผลการจัดกลุ่มและพฤติกรรมคลื่น"]
```

## Project Structure

clustering/
├── k_cluster_run.py      # ไฟล์หลักสำหรับรันทั้งโปรเจกต์ตั้งแต่ต้นจนจบ
├── config.py             # รวมค่าคงที่และตั้งค่ากลาง (seed, ตัวกรอง, ย่านความถี่)
├── load_data.py          # ขั้นตอนที่ 1: โหลด csv จาก Kaggle -> บันทึกเป็น results/ecg_raw.csv
├── preprocess.py         # ขั้นตอนที่ 2: กรองสัญญาณ + สกัดฟีเจอร์ -> results/ecg_features.csv
├── k_mean.py             # ขั้นตอนที่ 3: หาค่า k + รัน K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # ขั้นตอนที่ 4: คำนวณตัวชี้วัดผลลัพธ์ -> results/evaluation.csv
├── tune_kmean.py         # ขั้นตอนที่ 5: ปรับจูนพารามิเตอร์ของ K-Means -> results/tuning_*.csv
├── plot_result.py        # ขั้นตอนที่ 6: อ่านไฟล์ csv แล้ววาดกราฟ -> figures/*.png
├── requirements.txt      # รายชื่อไลบรารี Python ที่ต้องติดตั้ง
├── ECG-Dataset/          # โฟลเดอร์เก็บไฟล์ข้อมูลดิบจาก Kaggle (ไม่ได้อัปโหลดขึ้น Git)
├── results/              # โฟลเดอร์เก็บไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # โฟลเดอร์เก็บไฟล์กราฟ .png ทั้งหมด
    
### 1. Set Up 

'''powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
'''
### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
### 3. Dataset

Download the datasets from Kaggle ([heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [ecg-of-cardiac-ailments](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset)) and put the csv files in `ECG-Dataset/`.

### 4. Run

# ชุดข้อมูล MIT-BIH (5 คลาส)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset mitbih --path ECG-Dataset/mitbih_train.csv
# ชุดข้อมูล PTB-DB (ปกติ vs ผิดปกติ)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset ptbdb --path ECG-Dataset/ptbdb_normal.csv ECG-Dataset/ptbdb_abnormal.csv
# ชุดข้อมูล Cardiac ailments (ระบุ --fs ให้ตรงกับความถี่สุ่มสัญญาณของชุดข้อมูลนั้น)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset cardiac --path ECG-Dataset/<file>.csv --fs 250
# ทดสอบรันแบบเร็วโดยไม่ต้องดาวน์โหลดข้อมูลจริง
.\.venv\Scripts\python.exe k_cluster_run.py --dataset synthetic

## Summary

TBD after running the experiment: describe which beat types form separate clusters, which are mixed with normal beats, and the limits of the method.
<!-- รอเติมผลหลังรันการทดลอง: อธิบายว่าจังหวะการเต้นของหัวใจชนิดใดที่แยกออกมาเป็นกลุ่มได้ชัดเจน ชนิดใดที่ยังปะปนอยู่กับจังหวะปกติ และข้อจำกัดของวิธีนี้มีอะไรบ้าง -->

## References

[1] Fazeli, S. *ECG Heartbeat Categorization Dataset*. Kaggle.
<!-- แหล่งชุดข้อมูล CSV ที่ใช้รันจริงในโปรเจกต์ (MIT-BIH และ PTB-DB) -->

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45-50.
<!-- งานอ้างอิงฐานข้อมูลจังหวะหัวใจผิดจังหวะ MIT-BIH มาตรฐานที่ใช้ในงานวิจัย ECG -->

[3] Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik, 40*(S1), 317.
<!-- งานอ้างอิงฐานข้อมูล PTB ECG ที่ใช้เปรียบเทียบกลุ่มปกติกับกลุ่มผิดปกติ -->

