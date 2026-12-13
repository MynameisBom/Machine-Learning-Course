# ML-02-Clustering

**ECG Clustering** คือโปรเจกต์ภาษา Python ที่ใช้อัลกอริทึม **K-Means** จัดกลุ่มข้อมูลคลื่นไฟฟ้าหัวใจ (ECG) ตามพฤติกรรมของลักษณะคลื่น ครอบคลุมตั้งแต่การโหลดข้อมูล เตรียมข้อมูล จัดกลุ่ม ประเมินผล ไปจนถึงการปรับจูนพารามิเตอร์ ผลลัพธ์จะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลผ่านกราฟต่าง ๆ โดย**ไม่นำป้ายกำกับคลาส (Class Labels) มาใช้สอนโมเดล** แต่ใช้สำหรับประเมินผลลัพธ์เท่านั้น

## ขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A["ชุดข้อมูล ECG จาก Kaggle"] --> B["load_data.py<br/>อ่าน CSV, ตัดคอลัมน์ RECORD, สุ่มแบบสมดุล<br/>results/ecg_raw.csv"]
    B --> C["preprocess.py<br/>เติมค่าว่างด้วยค่ามัธยฐาน<br/>ชุดสัญญาณดิบ: กรอง Butterworth และสกัดฟีเจอร์<br/>results/ecg_features.csv"]
    C --> D["k_mean.py<br/>StandardScaler, Elbow + Silhouette<br/>K-Means, PCA 2D<br/>results/cluster_result.csv"]
    D --> E["evaluation.py<br/>Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>ARI, NMI, Purity<br/>results/evaluation.csv"]
    D --> F["tune_kmean.py<br/>จูน scaler, k, n_init, init, max_iter, algorithm<br/>results/tuning_scaler_k.csv และ tuning_params.csv"]
    E --> G["plot_result.py<br/>สร้างกราฟลงโฟลเดอร์ figures"]
    F --> G
    G --> H["สรุปผลการจัดกลุ่มและพฤติกรรมคลื่น"]
```

## กลุ่มตัวอย่างและการทดลอง

### กลุ่มตัวอย่าง (Sample)

ใช้ไฟล์ `ECGCvdata.csv` จาก [ECG of Cardiac Ailments (Kaggle)](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) ซึ่งหนึ่งแถวคือหนึ่งบันทึก ECG และมีคุณลักษณะที่สกัดไว้แล้ว 54 ตัว

| รายการ | รายละเอียด |
| --- | --- |
| จำนวนตัวอย่าง | 1,200 บันทึก (ไม่มีแถวซ้ำ) |
| จำนวนคุณลักษณะ | 54 ตัว (จาก 56 คอลัมน์ ตัด `RECORD` และ `ECG_signal` ออก) |
| กลุ่มของคุณลักษณะ | ระยะเวลาของช่วงคลื่น (Pseg, PQseg, QRSseg, QTseg ฯลฯ), ระยะห่างระหว่างจุดคลื่น (PQdis, QTdis ฯลฯ), มุมของคลื่น (PQRang, QRSang ฯลฯ), ความแปรปรวนของอัตราการเต้น (RRmean, SDRR, RMSSD, NN50, pNN50), พื้นที่/เส้นรอบรูป QRS และความชัน (slope) |
| ป้ายกำกับ (ใช้ประเมินผลเท่านั้น) | คอลัมน์ `ECG_signal` |
| ค่าที่หายไป | 6,364 ช่อง (ราว 9.8% ของข้อมูลทั้งหมด) อยู่ใน 9 คอลัมน์ และกระทบ 1,004 จาก 1,200 แถว จึงไม่ตัดแถวทิ้ง แต่เติมด้วยค่ามัธยฐานของแต่ละคอลัมน์ |

| คลาส | ความหมาย | จำนวน | สัดส่วน |
| --- | --- | ---: | ---: |
| NSR | จังหวะไซนัสปกติ (Normal Sinus Rhythm) | 300 | 25% |
| ARR | หัวใจเต้นผิดจังหวะ (Arrhythmia) | 300 | 25% |
| AFF | หัวใจห้องบนสั่นพลิ้ว (Atrial Fibrillation/Flutter) | 300 | 25% |
| CHF | หัวใจล้มเหลวเรื้อรัง (Congestive Heart Failure) | 300 | 25% |

> **ข้อควรระวัง:** คอลัมน์ `RECORD` เรียงตามคลาส (1-300 = ARR, 301-600 = AFF, 601-900 = CHF, 901-1200 = NSR) หากนำมาใช้จะรั่วไหลป้ายกำกับเข้าโมเดล จึงตัดออกก่อนจัดกลุ่ม

### การทดลอง (Experiment)

| ขั้นตอน | การตั้งค่า |
| --- | --- |
| เตรียมข้อมูล | ตัดคอลัมน์ `RECORD`, เติมค่าว่างด้วยค่ามัธยฐาน, ปรับสเกลด้วย StandardScaler (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1) |
| เลือกจำนวนกลุ่ม | Elbow (inertia) และ Silhouette ที่ k = 2-10 |
| อัลกอริทึม | K-Means, `n_init=10`, `random_state=42` |
| การทดลองที่ 1 | k = 4 เทียบกับ 4 คลาส (NSR, ARR, AFF, CHF) |
| การทดลองที่ 2 | k = 2 เทียบกับ ปกติ (NSR) vs ผิดปกติ (ARR, AFF, CHF) |
| การทดลองที่ 3 | ปรับจูนพารามิเตอร์ K-Means (ตารางด้านล่าง) |
| ตัวชี้วัด | ภายใน (ไม่ใช้ป้ายกำกับ): Silhouette, Davies-Bouldin, Calinski-Harabasz · ภายนอก (เทียบป้ายกำกับ): ARI, NMI, Purity |
| การแสดงผล | PCA ลดเหลือ 2 มิติ (PC1 อธิบาย 48.6% และ PC2 อธิบาย 22.0% รวม 70.5%) |

> โค้ดรองรับชุดข้อมูลสัญญาณดิบ (MIT-BIH, PTB-DB จาก [Kaggle heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)) ด้วย ซึ่งจะกรองสัญญาณ Butterworth 40 Hz และสกัดฟีเจอร์ 17 ตัวก่อนจัดกลุ่ม ผลในเอกสารนี้ใช้ `ECGCvdata.csv`

## Project Structure

```text
clustering/
├── k_cluster_run.py      # ไฟล์หลักสำหรับรันทั้งโปรเจกต์ตั้งแต่ต้นจนจบ
├── config.py             # รวมค่าคงที่และตั้งค่ากลาง (seed, ตัวกรอง, ย่านความถี่)
├── load_data.py          # ขั้นตอนที่ 1: โหลด csv จาก Kaggle -> results/ecg_raw.csv
├── preprocess.py         # ขั้นตอนที่ 2: เติมค่าว่าง (หรือกรองสัญญาณ + สกัดฟีเจอร์) -> results/ecg_features.csv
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

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 4 | NSR, ARR, AFF, CHF | 0.356 | 1.160 | **0.199** | **0.383** | 0.556 |
| K-Means, k = 2 | ปกติ vs ผิดปกติ | 0.355 | 1.161 | 0.040 | 0.227 | 0.750 |

**สรุป:** K-Means แยกคลาสได้เพียงบางส่วน (ARI = 0.199 ที่ k = 4) ค่า Purity 0.750 ของ k = 2 ไม่ได้บ่งชี้ว่าแยกได้ดี เพราะกลุ่มผิดปกติมีสัดส่วน 75% อยู่แล้ว (ทำนายทุกตัวเป็น "ผิดปกติ" ก็ได้ 0.750) และ ARI ที่ 0.040 ใกล้เคียงการสุ่ม

![PCA](figures/3_cluster_pca.png)

![Composition](figures/4_cluster_composition.png)

![Feature profile](figures/5_cluster_feature_profile.png)

**พฤติกรรมของแต่ละกลุ่ม (k = 4):** กลุ่ม 2 มี ARR ล้วน 186 ตัว (62% ของ ARR) และกลุ่ม 3 มี NSR ล้วน 146 ตัว (49% ของ NSR) สองกลุ่มนี้บริสุทธิ์ 100% ส่วนกลุ่ม 0 และ 1 เป็นกลุ่มผสมที่มี AFF กับ CHF ปนกัน และกลุ่ม 0 มี NSR อีก 154 ตัวรวมอยู่ด้วย แปลว่า AFF กับ CHF มีลักษณะคุณลักษณะคล้ายกันจน K-Means แยกไม่ออก

![Elbow](figures/2_elbow_silhouette.png)

ค่า Silhouette สูงสุดที่ k = 3 (0.412) และกราฟ Elbow ไม่มีจุดหักศอกชัดเจน จำนวนกลุ่มที่เหมาะจึงไม่ตรงกับจำนวนคลาสจริงพอดี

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

![Tuning scaler and k](figures/6_tuning_scaler_k.png)

![Tuning n_init, init, max_iter, algorithm](figures/7_tuning_params.png)

---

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

ดาวน์โหลดชุดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset) แล้ววางไฟล์ `ECGCvdata.csv` ไว้ในโฟลเดอร์ `ECG-Dataset/`

### 4. Run

```powershell
# ชุดข้อมูลหลัก: ECG of Cardiac Ailments (4 คลาส)
.\.venv\Scripts\python.exe k_cluster_run.py --dataset ecgcv --path ECG-Dataset/ECGCvdata.csv
# (ทางเลือก) สัญญาณดิบ MIT-BIH 5 คลาส
.\.venv\Scripts\python.exe k_cluster_run.py --dataset mitbih --path ECG-Dataset/mitbih_train.csv
# (ทางเลือก) สัญญาณดิบ PTB-DB ปกติ vs ผิดปกติ
.\.venv\Scripts\python.exe k_cluster_run.py --dataset ptbdb --path ECG-Dataset/ptbdb_normal.csv ECG-Dataset/ptbdb_abnormal.csv
# ทดสอบรันแบบเร็วโดยไม่ต้องดาวน์โหลดข้อมูลจริง
.\.venv\Scripts\python.exe k_cluster_run.py --dataset synthetic
```

## Summary

K-Means จัดกลุ่ม ECG จากคุณลักษณะ 54 ตัวได้ 2 กลุ่มที่ชัดเจน คือกลุ่มที่มี ARR ล้วน (62% ของ ARR) และกลุ่มที่มี NSR ล้วน (49% ของ NSR) ส่วน AFF กับ CHF ปะปนกันและปนกับ NSR บางส่วน ภาพรวม ARI เท่ากับ 0.199 และ NMI เท่ากับ 0.383 ที่ k = 4 การแยก "ปกติ vs ผิดปกติ" ที่ k = 2 ทำได้ไม่ดีนัก (ARI = 0.040) ข้อจำกัดคือค่าที่หายไปราว 9.8% ถูกเติมด้วยค่ามัธยฐาน, K-Means สมมติกลุ่มทรงกลม และผลเป็นการเทียบกับป้ายกำกับของชุดข้อมูลเท่านั้น ไม่ใช่การวินิจฉัยทางการแพทย์

## References

[1] Fazeli, S. *ECG Heartbeat Categorization Dataset*. Kaggle.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45-50.

[3] Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik, 40*(S1), 317.
