import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, time
import apply_oasis as A
cl = pd.read_csv(RESEARCH + "/eda/oasis1_mr1.csv"); fs = pd.read_csv(RESEARCH + "/fs/fs_aseg_volumes.csv")
d = cl.merge(fs, on="ID"); d = d[(d.Age >= 60) & d.CDR.notna()]
subs = list(zip(d.ID, d.disc)); t = time.time()
models = A.load_models()
FLIP = {"L": False, "R": True}   # 데이터로 검증: 우측을 반전해야 MSD 방향과 일치 (Dice 0.78 vs 0.52)
df = A.run(subs, FLIP, models, out_csv="oasis_unet_oracle.csv")
print(len(df), "subjects in", round(time.time() - t), "s | clipped crops:", int(df.clip_L.sum() + df.clip_R.sum()))
print(df[["dice_L", "dice_R"]].describe().round(3))
