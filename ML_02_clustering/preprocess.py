"""Step 2: low-pass filter + feature extraction -> results/ecg_features.csv."""
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis
from config import *  # นำเข้าค่าคงที่และฟังก์ชันช่วย เช่น LOWPASS_HZ, BANDS, RES, load_meta

def _features(x, fs):
    # คำนวณฟีเจอร์เชิงสถิติและรูปร่างของสัญญาณ x (1 จังหวะหัวใจที่กรองแล้ว) ในโดเมนเวลา:
    # - std, min, max, range (np.ptp): การกระจายตัว ค่าต่ำสุด ค่าสูงสุด และพิสัยแอมพลิจูด
    # - skew, kurtosis: ความเบ้และความโด่งของการกระจายค่าสัญญาณ
    # - line_length: ผลรวมความยาวเส้นของผลต่างระหว่างจุดติดกัน (วัดความหยัก/ความเปลี่ยนแปลงของคลื่น)
    # - zero_crossing: จำนวนครั้งที่สัญญาณตัดผ่านเส้นค่าเฉลี่ย (x.mean())
    # - r_peak_pos: ตำแหน่งสัมพัทธ์ของจุดสูงสุด (ยอดคลื่น R) เทียบกับความยาวสัญญาณ (0.0 ถึง 1.0)
    f = dict(std=x.std(), min=x.min(), max=x.max(), range=np.ptp(x), skew=skew(x), kurtosis=kurtosis(x),
             line_length=np.abs(np.diff(x)).sum(), zero_crossing=int(((x[:-1] - x.mean()) * (x[1:] - x.mean()) < 0).sum()),
             r_peak_pos=np.argmax(x) / len(x))

    # คำนวณกำลังสัญญาณตามความถี่ (Power Spectral Density) ด้วยวิธี Welch
    # แล้วรวมกำลังสัญญาณทั้งหมดในช่วง 0.5 Hz ถึงความถี่ตัด/Nyquist เพื่อใช้เป็นตัวหารคำนวณสัดส่วนพลังงาน
    fr, p = welch(x, fs=fs, nperseg=min(len(x), 128)); tot = p[(fr >= .5) & (fr <= min(LOWPASS_HZ, fs / 2))].sum() + 1e-12

    # วนลูปตามแต่ละย่านความถี่ b ใน BANDS (เช่น low, qrs, mid, high)
    for b, (lo, hi) in BANDS.items():
        bp = p[(fr >= lo) & (fr < min(hi, fs / 2))].sum()
        # บันทึกทั้งค่าลอการิทึมของกำลังสัญญาณ (log_...) และสัดส่วนพลังงานเทียบกับรวม (rel_...)
        f[f"log_{b}"], f[f"rel_{b}"] = np.log10(bp + 1e-12), bp / tot
    return f

def run():
    # อ่าน metadata เพื่อเอาความถี่สุ่มสัญญาณ (fs) และอ่านข้อมูลดิบจากขั้นตอนที่ 1
    meta = load_meta(); fs = meta["fs"]; df = pd.read_csv(f"{RES}/ecg_raw.csv")

    # แยกเฉพาะคอลัมน์สัญญาณ X แล้วกำหนดความถี่ตัด (cutoff) ไม่ให้เกิน 0.45 * fs เพื่อป้องกัน Nyquist aliasing
    X = df.drop(columns="label").values; cut = min(LOWPASS_HZ, 0.45 * fs)

    # สร้างตัวกรองความถี่ต่ำแบบ Butterworth อันดับ 4 แล้วกรองแบบเดินหน้า-ถอยหลัง (filtfilt) เพื่อไม่ให้เฟสคลื่นเลื่อน
    b, a = butter(4, cut / (fs / 2), "low"); Xf = filtfilt(b, a, X, axis=1)

    # สกัดฟีเจอร์ของทุกจังหวะหัวใจ แนบคอลัมน์ label กลับเข้าไป แล้วบันทึกลง results/ecg_features.csv
    feats = pd.DataFrame([_features(x, fs) for x in Xf]); feats["label"] = df["label"].values
    feats.to_csv(f"{RES}/ecg_features.csv", index=False)

    # บันทึกสัญญาณ ECG ที่ผ่านการกรองแล้วลง results/ecg_filtered.csv สำหรับใช้พล็อตกราฟในขั้นตอนที่ 6
    pd.DataFrame(Xf).assign(label=df["label"].values).to_csv(f"{RES}/ecg_filtered.csv", index=False)
    print(f"[preprocess] low-pass {cut:.0f} Hz, {feats.shape[1]-1} features")
