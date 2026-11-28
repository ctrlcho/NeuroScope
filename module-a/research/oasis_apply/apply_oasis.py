"""MSD로 학습한 U-Net을 OASIS(FreeSurfer orig.mgz)에 적용: 1단계: FreeSurfer 해마 위치로 자르기(oracle 위치)

- orig.mgz를 RAS로 맞춤 → FreeSurfer 해마 라벨(좌 17 / 우 53)의 외접 상자 + MSD와 같은 여백으로 자름
- 방향: MSD는 좌우 해마를 한 방향으로 통일해 둠. 어느 쪽을 반전해야 하는지는 FLIP 설정으로 받고, 데이터로 검증
- 영상별 1~99 백분위 정규화 → 48×64×48 가운데 패딩 → 5-fold 모델 앙상블(softmax 평균)
- 출력: 쪽별 예측 부피, FreeSurfer 부피(같은 상자 안 voxel 수), Dice(예측 전체 vs FreeSurfer 해마)
"""
import os, glob, sys, json, numpy as np, nibabel as nib, torch, pandas as pd
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from monai.networks.nets import UNet

PAD = (48, 64, 48)
M_LO = np.array([6, 5, 5]); M_HI = np.array([7, 6, 5])   # MSD 라벨 외접상자 바깥 여백 중앙값 (x,y,z)
LABEL = {"L": 17, "R": 53}
FS_ROOT = RESEARCH + "/data/OASIS/OASIS-1/FreeSurfer"
W_DIR = RESEARCH + "/unet/results"
torch.set_num_threads(2)

def load_models(pattern=W_DIR + "/unet_fold{}.pt"):
    ms = []
    for f in range(5):
        m = UNet(3, 1, 3, (16, 32, 64, 128), (2, 2, 2), num_res_units=2)
        m.load_state_dict(torch.load(pattern.format(f), map_location="cpu")); m.eval(); ms.append(m)
    return ms

def crop_side(img, seg, lab, flip_x):
    """img, seg: RAS 배열. flip_x=True면 x축을 뒤집어 MSD 방향으로."""
    idx = np.argwhere(seg == lab)
    mn, mx = idx.min(0), idx.max(0)
    lo = np.maximum(mn - (M_HI if flip_x else M_LO) * np.array([1, 0, 0]) - M_LO * np.array([0, 1, 1]), 0)
    hi = np.minimum(mx + (M_LO if flip_x else M_HI) * np.array([1, 0, 0]) + M_HI * np.array([0, 1, 1]) + 1, np.array(img.shape))
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    ci, cs = img[sl].astype(np.float32), (seg[sl] == lab)
    if flip_x: ci, cs = ci[::-1].copy(), cs[::-1].copy()
    return ci, cs

def prep(ci):
    lo, hi = np.percentile(ci, [1, 99]); ci = np.clip((ci - lo) / (hi - lo + 1e-8), 0, 1)
    out = np.zeros(PAD, np.float32); src, dst = [], []
    for s, P in zip(ci.shape, PAD):
        if s <= P: o = (P - s) // 2; src.append(slice(0, s)); dst.append(slice(o, o + s))
        else: o = (s - P) // 2; src.append(slice(o, o + P)); dst.append(slice(0, P))
    out[tuple(dst)] = ci[tuple(src)]
    return out, tuple(src), tuple(dst)

@torch.no_grad()
def predict(models, ci):
    x, src, dst = prep(ci)
    t = torch.from_numpy(x)[None, None]
    prob = sum(torch.softmax(m(t), 1) for m in models) / len(models)
    p = prob.argmax(1)[0].numpy()
    full = np.zeros(ci.shape, np.int64); full[src] = p[dst]
    return full, any(s > P for s, P in zip(ci.shape, PAD))

def dice(a, b):
    s = a.sum() + b.sum(); return 2 * (a & b).sum() / s if s else np.nan

def run(subjects, flip, models, out_csv=None):
    rows = []
    for sid, disc in subjects:
        d = f"{FS_ROOT}/{disc}/{sid}/mri"
        if not (os.path.exists(f"{d}/orig.mgz") and os.path.exists(f"{d}/aseg.mgz")): continue
        img = nib.as_closest_canonical(nib.load(f"{d}/orig.mgz")); seg = nib.as_closest_canonical(nib.load(f"{d}/aseg.mgz"))
        assert np.allclose(img.affine, seg.affine)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        I = np.asanyarray(img.dataobj); S = np.asanyarray(seg.dataobj)
        r = {"ID": sid}
        for side, lab in LABEL.items():
            ci, cs = crop_side(I, S, lab, flip[side])
            p, clipped = predict(models, ci)
            r[f"unet_{side}"] = (p > 0).sum() * vox; r[f"unet_ant_{side}"] = (p == 1).sum() * vox; r[f"unet_post_{side}"] = (p == 2).sum() * vox
            r[f"fs_{side}"] = cs.sum() * vox; r[f"dice_{side}"] = dice(p > 0, cs); r[f"clip_{side}"] = clipped
            r[f"crop_{side}"] = "x".join(map(str, ci.shape))
        rows.append(r)
    df = pd.DataFrame(rows)
    if out_csv: df.to_csv(out_csv, index=False)
    return df
