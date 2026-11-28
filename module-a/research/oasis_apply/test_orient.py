import glob, pandas as pd, numpy as np, time
import apply_oasis as A
subs = sorted({(p.split("/")[-3], p.split("/")[-4]) for p in glob.glob(f"{A.FS_ROOT}/disc*/OAS1_*/mri/orig.mgz")})
subs = [(s, d) for s, d in subs if s != "OAS1_0001_MR1" or True]
print(len(subs), "subjects available")
models = A.load_models(); t = time.time()
res = {}
for name, flip in [("flipL", {"L": True, "R": False}), ("flipR", {"L": False, "R": True})]:
    df = A.run(subs[:12], flip, models); res[name] = df
    print(f"{name}: Dice L {df.dice_L.mean():.3f}  R {df.dice_R.mean():.3f} | vol ratio unet/fs L {(df.unet_L/df.fs_L).mean():.2f} R {(df.unet_R/df.fs_R).mean():.2f} | clipped {df.clip_L.sum()+df.clip_R.sum()} | {time.time()-t:.0f}s")
print(res["flipL"][["ID","crop_L","crop_R","dice_L","dice_R","unet_L","fs_L","unet_R","fs_R"]].round(3).to_string(index=False))
