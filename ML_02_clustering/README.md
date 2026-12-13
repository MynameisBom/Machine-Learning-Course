# ML-02-Clustering

**ECG Clustering** คือโปรเจกต์ภาษา Python ที่ใช้อัลกอริทึม **K-Means** จัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (ECG) ตามพฤติกรรมของรูปคลื่น ครอบคลุมตั้งแต่การโหลดข้อมูล กรองสัญญาณ สกัดคุณลักษณะ (Feature Extraction) จัดกลุ่ม ประเมินผล ไปจนถึงการปรับจูนพารามิเตอร์ ผลลัพธ์จะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลผ่านกราฟต่าง ๆ โดย**ไม่นำป้ายกำกับคลาส (Class Labels) มาใช้สอนโมเดล** แต่ใช้สำหรับประเมินผลลัพธ์เท่านั้น

## ขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A["ชุดข้อมูล ECG จาก Kaggle"] --> B["load_data.py<br/>อ่าน CSV, ลบค่าว่าง NaN, สุ่มแบบสมดุล<br/>results/ecg_raw.csv"]
    B --> C["preprocess.py<br/>ตัวกรองความถี่ต่ำ Butterworth<br/>สกัด 17 คุณลักษณะต่อจังหวะหัวใจ<br/>results/ecg_features.csv"]
    C --> D["k_mean.py<br/>StandardScaler, Elbow + Silhouette<br/>K-Means, PCA 2D<br/>results/cluster_result.csv"]
    D --> E["evaluation.py<br/>Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>ARI, NMI, Purity<br/>results/evaluation.csv"]
    D --> F["tune_kmean.py<br/>จูน scaler, k, n_init, init, max_iter, algorithm<br/>results/tuning_scaler_k.csv และ tuning_params.csv"]
    E --> G["plot_result.py<br/>สร้างกราฟลงโฟลเดอร์ figures"]
    F --> G
    G --> H["สรุปผลการจัดกลุ่มและพฤติกรรมคลื่น"]
```

## ชุดข้อมูลและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| หัวข้อ | รายละเอียด |
| --- | --- |
| ชุดข้อมูลที่ 1 | [ECG Heartbeat Categorization (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat): `mitbih_train.csv`, `ptbdb_normal.csv`, `ptbdb_abnormal.csv` |
| ชุดข้อมูลที่ 2 | [ECG of Cardiac Ailments (Kaggle)](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) |
| ตัวอย่างข้อมูล | สุ่มแบบสมดุล สูงสุด 300 จังหวะต่อคลาส (`--n-per-class`) |
| ความยาวสัญญาณ | MIT-BIH / PTB-DB: 187 จุดต่อจังหวะ, 125 Hz |
| คลาส (MIT-BIH) | N ปกติ · S supraventricular · V ventricular · F fusion · Q ไม่ทราบชนิด |
| คลาส (PTB-DB) | Normal · Abnormal (กล้ามเนื้อหัวใจตายเฉียบพลัน) |
| การกรองสัญญาณ | Butterworth low-pass 40 Hz (zero-phase) |
| คุณลักษณะ | 17 ตัว: std, min, max, range, skewness, kurtosis, line length, zero crossing, ตำแหน่งยอด R + log และสัดส่วนกำลังงานใน 4 ย่านความถี่ (0.5-5, 5-15, 15-30, 30-40 Hz ด้วย Welch PSD) |
| การปรับสเกล | StandardScaler (mean 0, std 1) |
| อัลกอริทึม | K-Means, n_init=10, random_state=42 |
| โมเดล | k = จำนวนคลาส และ k = 2 (ปกติ vs ผิดปกติ) |
| การเลือก k | Elbow (inertia) + Silhouette, k = 2-10 |
| การแสดงผล | PCA ลดเหลือ 2 มิติ |

## Project Structure

```text
clustering/
├── k_cluster_run.py      # ไฟล์หลักสำหรับรันทั้งโปรเจกต์ตั้งแต่ต้นจนจบ
├── config.py             # รวมค่าคงที่และตั้งค่ากลาง (seed, ตัวกรอง, ย่านความถี่)
├── load_data.py          # ขั้นตอนที่ 1: โหลด csv จาก Kaggle -> results/ecg_raw.csv
├── preprocess.py         # ขั้นตอนที่ 2: กรองสัญญาณ + สกัดฟีเจอร์ -> results/ecg_features.csv
├── k_mean.py             # ขั้นตอนที่ 3: หาค่า k + รัน K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # ขั้นตอนที่ 4: คำนวณตัวชี้วัดผลลัพธ์ -> results/evaluation.csv
├── tune_kmean.py         # ขั้นตอนที่ 5: ปรับจูนพารามิเตอร์ K-Means -> results/tuning_*.csv
├── plot_result.py        # ขั้นตอนที่ 6: อ่านไฟล์ csv แล้ววาดกราฟ -> figures/*.png
├── requirements.txt      # รายชื่อไลบรารี Python ที่ต้องติดตั้ง
├── ECG-Dataset/          # ข้อมูลดิบจาก Kaggle (ไม่ได้อัปโหลดขึ้น Git)
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # ไฟล์กราฟ .png ทั้งหมด
```

### ประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

### ประสิทธิภาพการจัดกลุ่ม (Clustering Performance)

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 4 | NSR, ARR, AFF, CHF | 0.356 | 1.160 | **0.199** | **0.383** | 0.556 |
| K-Means, k = 2 | ปกติ vs ผิดปกติ | 0.355 | 1.161 | 0.040 | 0.227 | 0.750 |

**สรุป:** K-Means แยกคลาสได้เพียงบางส่วน (ARI = 0.199 ที่ k = 4) ค่า Purity 0.750 ของ k = 2 ไม่ได้บ่งชี้ว่าแยกได้ดี เพราะกลุ่มผิดปกติมีสัดส่วน 75% อยู่แล้ว (ทำนายทุกตัวเป็น "ผิดปกติ" ก็ได้ 0.750) และ ARI ที่ 0.040 ใกล้เคียงการสุ่ม

| | |
|---|---|
| ![PCA](figures/3_cluster_pca.png) | ![Composition](figures/4_cluster_composition.png) |
| **PCA: ป้ายจริง vs กลุ่มจาก K-Means** | **สัดส่วนคลาสในแต่ละกลุ่ม (k = 4)** |

**พฤติกรรมของแต่ละกลุ่ม (k = 4):** กลุ่ม 2 มี ARR ล้วน 186 ตัว (62% ของ ARR) และกลุ่ม 3 มี NSR ล้วน 146 ตัว (49% ของ NSR) ส่วนกลุ่ม 0 และ 1 เป็นกลุ่มผสมที่มี AFF กับ CHF ปนกัน และกลุ่ม 0 มี NSR อีก 154 ตัวรวมอยู่ด้วย แปลว่า AFF กับ CHF มีคุณลักษณะคล้ายกันจน K-Means แยกไม่ออก

---

### การปรับจูนพารามิเตอร์ K-Means (Fine-Tuning)

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลต่อการจัดกลุ่ม |
|---|---|---|
| `scaler` | standard, minmax, robust | Silhouette ต่างกันมาก (k = 2: standard 0.355, minmax 0.438, robust 0.605) แต่ robust ที่ k = 2 มี ARI ต่อ 4 คลาสเพียง 0.067 จึงไม่สัมพันธ์กับป้ายกำกับ |
| `n_clusters` | 2, 3, 4, 5, 6 | ARI ต่อ 4 คลาสสูงสุดที่ k = 5-6 (standard: 0.347 และ 0.342) สูงกว่า k = 4 (0.199) |
| `n_init` | 1, 10, 20 | n_init = 1 อาจได้ inertia สูงกว่า (25,857 เทียบกับ 25,065) ค่ามากขึ้นให้ผลเสถียรกว่า |
| `init` | k-means++, random | k-means++ ได้ inertia เท่ากันทุกครั้ง (25,065) ส่วน random ผันแปรตามการสุ่ม |
| `max_iter` | 10, 100, 300 | 100 รอบเพียงพอ (ใช้จริงไม่เกิน 24 รอบ) 10 รอบบางครั้งหยุดก่อนลู่เข้า |
| `algorithm` | lloyd, elkan | ให้ผลเท่ากัน |

**ข้อสรุป:** ตั้งค่า `n_init` ≥ 10 และ `init = k-means++` ได้ผลเสถียรที่สุด ส่วนการเปลี่ยน scaler และ k มีผลต่อการจัดกลุ่มมากกว่าพารามิเตอร์อื่น แต่ค่า Silhouette ที่สูงขึ้นไม่ได้แปลว่ากลุ่มตรงกับคลาสจริงมากขึ้น

![Tuning](figures/6_tuning_scaler_k.png)

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์หลักของโปรเจกต์ ใช้ **Python 3.10 แบบ 64-bit**

### 1. Set Up

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

ดาวน์โหลดชุดข้อมูลจาก Kaggle ([heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [ecg-of-cardiac-ailments](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset)) แล้ววางไฟล์ csv ไว้ในโฟลเดอร์ `ECG-Dataset/`

### 4. Run

```powershell
# ชุดข้อมูล MIT-BIH (5 คลาส)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset mitbih --path ECG-Dataset/mitbih_train.csv
# ชุดข้อมูล PTB-DB (ปกติ vs ผิดปกติ)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset ptbdb --path ECG-Dataset/ptbdb_normal.csv ECG-Dataset/ptbdb_abnormal.csv
# ชุดข้อมูล Cardiac ailments (ระบุ --fs ให้ตรงกับความถี่สุ่มสัญญาณของชุดข้อมูลนั้น)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset cardiac --path ECG-Dataset/<file>.csv --fs 250
# ทดสอบรันแบบเร็วโดยไม่ต้องดาวน์โหลดข้อมูลจริง
.\.venv\Scripts\python.exe k_cluster_run.py --dataset synthetic
```

## Summary

TBD: อธิบายว่าจังหวะการเต้นของหัวใจชนิดใดแยกเป็นกลุ่มได้ชัดเจน ชนิดใดยังปะปนกับจังหวะปกติ และข้อจำกัดของวิธีนี้

## References

[1] Fazeli, S. *ECG Heartbeat Categorization Dataset*. Kaggle.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45-50.

[3] Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik, 40*(S1), 317.
