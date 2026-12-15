import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. โหลดไฟล์ CSV (แต่ละแถวมี 188 ค่า: คอลัมน์สุดท้ายคือ class)
df = pd.read_csv("mitbh_train.csv", header = None)      # dataFrame อ่านข้อมูลจากcsv มาtrain
X = df.iloc[:, :-1]                                     #  ดึงข้อมูลทุกแถว และทุกคอลัมน์ ยกเว้นคอลัมน์สุดท้าย มาเก็บไว้ในตัวแปร X
y = df.iloc[:, -1].astype(int)                          #  ดึงข้อมูลทุกแถว และcolume สุดท้ายมา แปลงdata type เป็นจำนวนเต็ม

# 2. แบ่ง Train / Test (กรณีใช้ไฟล์เดียว; หากมีไฟล์ train/test แยกอยู่แล้วสามารถโหลดแยกได้เลย)
X_train, X_test, y_train, y_test = train_test_split(
  X, y , test_size = 0.2, random_state = 56, stratify = y      #  test20% train80%  randomตัวอย่าง
)
