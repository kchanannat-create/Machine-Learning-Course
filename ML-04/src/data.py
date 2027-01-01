from pathlib import Path
import numpy as np
import pandas as pd

CLASS_NAMES = ["N (Normal)", "S (Supraventricular)", "V (Ventricular)",
               "F (Fusion)", "Q (Unknown)"]


def load_csv(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"ไม่พบไฟล์ {path} กรุณาดาวน์โหลดจาก Kaggle ตาม README")
    df = pd.read_csv(path, header=None)
    df = df.dropna()
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)   
    y = df.iloc[:, -1].to_numpy().astype(int)        
    return X, y
