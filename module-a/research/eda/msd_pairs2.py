import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
root = RESEARCH + "/data/Task04_Hippocampus"
df = pd.read_csv("msd_inventory.csv").set_index("id")
df["tot"] = df.vol_ant + df.vol_post
df["pair"] = (df.index + 1)//2
tr = df[df.split=="train"]
both = tr.groupby("pair").filter(lambda x: len(x)==2)
A = both[both.index%2==1].sort_values("pair"); B = both[both.index%2==0].sort_values("pair")
r = np.corrcoef(A.tot.values, B.tot.values)[0,1]
rng = np.random.default_rng(0)
rs = [np.corrcoef(A.tot.values, rng.permutation(B.tot.values))[0,1] for _ in range(2000)]
print(f"within-pair total-volume r = {r:.3f} (n={len(A)}), shuffled 95th pct = {np.quantile(rs,.95):.3f}")

def load_lab(i):
    return nib.load(f"{root}/labelsTr/hippocampus_{i:03d}.nii.gz").get_fdata().astype(np.uint8)
def center(lab, size=64):
    out = np.zeros((size,)*3, np.uint8)
    c = np.round(ndi.center_of_mass(lab>0)).astype(int)
    sl_src, sl_dst = [], []
    for d in range(3):
        s0 = c[d]-size//2; s1 = s0+size
        src0, src1 = max(s0,0), min(s1, lab.shape[d])
        sl_src.append(slice(src0, src1)); sl_dst.append(slice(src0-s0, src1-s0))
    out[tuple(sl_dst)] = lab[tuple(sl_src)]
    return out
def dice(a,b):
    a=a>0; b=b>0; return 2*(a&b).sum()/(a.sum()+b.sum())
res=[]
for p in A.pair.values[:90]:
    a = center(load_lab(2*p-1)); b = center(load_lab(2*p))
    res.append((dice(a,b), dice(a, center(load_lab(2*p)[::-1]))))
res=np.array(res)
print("pair shape overlap, as-is vs x-flipped: median", np.median(res,0).round(3), " frac as-is better:", (res[:,0]>res[:,1]).mean().round(3))
# unrelated pairs for reference
ref=[]
ps=A.pair.values
for k in range(60):
    p,q = rng.choice(ps,2,replace=False)
    a=center(load_lab(2*p-1)); b=center(load_lab(2*q)); ref.append((dice(a,b), dice(a,center(load_lab(2*q)[::-1]))))
print("unrelated odd-even, as-is vs flipped: median", np.median(np.array(ref),0).round(3))
ref2=[]
for k in range(60):
    p,q = rng.choice(ps,2,replace=False)
    a=center(load_lab(2*p-1)); b=center(load_lab(2*q-1)); ref2.append((dice(a,b), dice(a,center(load_lab(2*q-1)[::-1]))))
print("unrelated odd-odd, as-is vs flipped: median", np.median(np.array(ref2),0).round(3))
