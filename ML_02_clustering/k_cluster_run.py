"""Run the whole project.
python k_cluster_run.py --dataset mitbih  --path ECG-Dataset/mitbih_train.csv
python k_cluster_run.py --dataset ptbdb   --path ECG-Dataset/ptbdb_normal.csv ECG-Dataset/ptbdb_abnormal.csv
python k_cluster_run.py --dataset cardiac --path ECG-Dataset/<file>.csv --fs 250
python k_cluster_run.py --dataset synthetic      # smoke test, no download
"""
# นำเข้าไลบรารีรับอาร์กิวเมนต์จากบรรทัดคำสั่ง และโมดูลของทั้ง 6 ขั้นตอนหลัก
import argparse, load_data, preprocess, k_mean, evaluation, tune_kmean, plot_result

if __name__ == "__main__":
    # สร้างตัวรับพารามิเตอร์ (CLI arguments) เมื่อรันไฟล์นี้โดยตรง
    ap = argparse.ArgumentParser()

    # เลือกชุดข้อมูล (ค่าเริ่มต้นคือ "synthetic" เพื่อทดสอบระบบแบบไม่ต้องโหลดไฟล์จริง)
    ap.add_argument("--dataset", choices=["mitbih", "ptbdb", "cardiac", "synthetic"], default="synthetic")

    # รับพาธของไฟล์ข้อมูล (nargs="+" รองรับได้ 1 ไฟล์หรือหลายไฟล์คั่นด้วยช่องว่าง)
    ap.add_argument("--path", nargs="+", default=[])

    # จำนวนตัวอย่างสูงสุดต่อคลาส (ค่าเริ่มต้น 300 จังหวะต่อคลาส)
    ap.add_argument("--n-per-class", type=int, default=300)

    # ความถี่สุ่มสัญญาณ (Hz) เช่น 250 Hz (ถ้าไม่ระบุ จะใช้ค่าเริ่มต้นตามชุดข้อมูล เช่น 125 Hz)
    ap.add_argument("--fs", type=float, default=None, help="sampling rate in Hz (default 125 for heartbeat data)")

    # แปลงค่าที่ผู้ใช้พิมพ์ในคำสั่งให้เป็นออบเจกต์ a
    a = ap.parse_args()

    # เรียกทำงานเรียงตามลำดับตั้งแต่ขั้นตอนที่ 1 ถึงขั้นตอนที่ 6:
    load_data.run(a.dataset, a.path, a.n_per_class, a.fs)  # 1. โหลดและเตรียมข้อมูลดิบ -> results/ecg_raw.csv
    preprocess.run()                                        # 2. กรองสัญญาณและสกัดฟีเจอร์ -> results/ecg_features.csv
    k_mean.run()                                            # 3. หาค่า k, จัดกลุ่ม K-Means และทำ PCA -> results/cluster_result.csv
    evaluation.run()                                        # 4. คำนวณค่าประเมินผล -> results/evaluation.csv
    tune_kmean.run()                                        # 5. ปรับจูนพารามิเตอร์ K-Means -> results/tuning_*.csv
    plot_result.run()                                       # 6. สร้างกราฟทั้งหมด -> figures/*.png
