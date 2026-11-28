import glob, os, re, json
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, nibabel as nib, pandas as pd
root = RESEARCH + "/data/Task04_Hippocampus"
rows = []
for split in ["imagesTr", "imagesTs"]:
    for f in sorted(glob.glob(f"{root}/{split}/hippocampus_*.nii.gz")):
        if os.path.basename(f).startswith("._"): continue
        img = nib.load(f)
        a = img.get_fdata()
        idx = int(re.search(r"_(\d+)\.nii", f).group(1))
        r = dict(id=idx, split="train" if split=="imagesTr" else "test",
                 sx=a.shape[0], sy=a.shape[1], sz=a.shape[2],
                 zx=img.header.get_zooms()[0], zy=img.header.get_zooms()[1], zz=img.header.get_zooms()[2],
                 ox=img.affine[0,3], oy=img.affine[1,3], oz=img.affine[2,3],
                 axcodes="".join(nib.aff2axcodes(img.affine)),
                 dtype=str(img.get_data_dtype()), imin=a.min(), imax=a.max(), imean=a.mean(),
                 qform=int(img.header['qform_code']), sform=int(img.header['sform_code']),
                 descrip=img.header['descrip'].tobytes().decode(errors='ignore').strip('\x00'))
        if split == "imagesTr":
            lab = nib.load(f.replace("imagesTr", "labelsTr")).get_fdata().astype(int)
            r["labels"] = ",".join(map(str, np.unique(lab)))
            vox = np.prod(img.header.get_zooms()[:3])
            r["vol_ant"] = (lab==1).sum()*vox; r["vol_post"] = (lab==2).sum()*vox
            # centroid of hippocampus in voxel coords (for orientation check)
            cz = np.argwhere(lab>0).mean(0)
            r["cx"], r["cy"], r["cz"] = cz
            ca = np.argwhere(lab==1).mean(0); cp = np.argwhere(lab==2).mean(0)
            r["ant_minus_post"] = ",".join(f"{v:.1f}" for v in (ca-cp))
        rows.append(r)
df = pd.DataFrame(rows).sort_values("id")
df.to_csv(RESEARCH + "/eda/msd_inventory.csv", index=False)
print(df.shape, df.split.value_counts().to_dict())
ids = set(df.id); print("id range", min(ids), max(ids), "missing:", sorted(set(range(1, max(ids)+1)) - ids))
for c in ["sx","sy","sz"]: print(c, df[c].describe()[["min","50%","max"]].to_dict())
print("zooms unique:", df[["zx","zy","zz"]].round(3).drop_duplicates().values.tolist()[:10])
print("axcodes:", df.axcodes.value_counts().to_dict())
print("qform/sform:", df[["qform","sform"]].value_counts().to_dict())
print("dtype:", df.dtype.value_counts().to_dict())
print("descrip sample:", df.descrip.value_counts().head(5).to_dict())
print("origin unique count:", df[["ox","oy","oz"]].round(2).drop_duplicates().shape[0])
print(df[["ox","oy","oz"]].describe().round(2))
print("intensity max range:", df.imax.min(), df.imax.max(), "min:", df.imin.min(), df.imin.max())
tr = df[df.split=="train"]
print("labels:", tr.labels.value_counts().to_dict())
print(tr[["vol_ant","vol_post"]].describe().round(0))
print("ant-post centroid diff samples:", tr.ant_minus_post.head(10).tolist())
