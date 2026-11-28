import numpy as np, pandas as pd, nibabel as nib
df = pd.read_csv("msd_inventory.csv").set_index("id")
df["ap_dx"] = df.ant_minus_post.str.split(",").str[0].astype(float)
df["pair"] = (df.index + 1) // 2          # (1,2)->1, (3,4)->2 ...
g = df.groupby("pair")
print("pairs with 2 members:", (g.size()==2).sum(), " singletons:", (g.size()==1).sum())
# 1) laterality: sign of anterior-posterior centroid x-difference (train only, labels needed)
tr = df[df.split=="train"].dropna(subset=["ap_dx"])
tr_odd = tr[tr.index % 2 == 1].ap_dx; tr_even = tr[tr.index % 2 == 0].ap_dx
print("odd id ap_dx>0 frac:", (tr_odd>0).mean().round(3), "n", len(tr_odd), "| even id ap_dx>0 frac:", (tr_even>0).mean().round(3), "n", len(tr_even))
# 2) same-scan signal: dtype & intensity max within pair vs random pairs
full = g.filter(lambda x: len(x)==2)
pa = full.groupby("pair")
same_dtype = pa.dtype.nunique().eq(1).mean()
ratio = pa.imax.agg(lambda s: max(s)/min(s))
rng = np.random.default_rng(0)
ids = df.index.values
rand_ratio = []
for _ in range(2000):
    a, b = rng.choice(ids, 2, replace=False)
    rand_ratio.append(max(df.imax[a], df.imax[b]) / min(df.imax[a], df.imax[b]))
rand_ratio = np.array(rand_ratio)
print("within-pair same dtype:", round(same_dtype,3))
print("within-pair max-intensity ratio: median", ratio.median().round(3), " 90%", ratio.quantile(.9).round(3))
print("random-pair max-intensity ratio: median", np.median(rand_ratio).round(3), " 90%", np.quantile(rand_ratio,.9).round(3))
# 3) official split: are pairs split across train/test?
sp = full.groupby("pair").split.agg(lambda s: "/".join(sorted(s)))
print("official split composition of pairs:", sp.value_counts().to_dict())
# 4) singletons
print("singleton ids:", g.filter(lambda x: len(x)==1).index.tolist())
# 5) shapes within pair vs random (crop box sizes)
