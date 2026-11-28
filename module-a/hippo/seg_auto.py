"""해마 상자 고르기 + 분할: 추정 중심 주변 후보 3개 중 U-Net이 해마를 가장 크게 잡은 중심을 고르고 44×60×44 고정 상자로 자름"""
import numpy as np, torch
from scipy import ndimage as ndi
from . import apply_oasis as A
from .loc_cache import LABEL

BOX1, BOX2 = (48, 64, 48), (44, 60, 44)
torch.set_num_threads(2)


def box_slices(shape, c, size):
    lo = np.clip(np.round(c).astype(int) - np.array(size) // 2, 0, np.array(shape) - np.array(size))
    return lo, tuple(slice(a, a + s) for a, s in zip(lo, size))


def cut(I, sl, flip):
    ci = I[sl].astype(np.float32); return ci[::-1].copy() if flip else ci


def unflip(m, flip): return m[::-1] if flip else m


def lcc(m):
    lab, n = ndi.label(m)
    if n == 0: return m
    sz = ndi.sum(m, lab, range(1, n + 1)); return lab == (np.argmax(sz) + 1)


def seg_side(I, c0, side, models, S=None):
    """후보 중심 [추정, 보정1, 보정2] 중 48×64×48 상자의 가장 큰 연결 성분이 가장 큰 중심을 고름 → 그 중심에 44×60×44 상자
    오른쪽 해마는 좌우 반전(MSD가 왼쪽 방향으로 통일). S(FreeSurfer aseg)를 주면 평가용 Dice도 계산"""
    flip = side == "R"; c = np.asarray(c0, float); cands, lvs = [], []
    for it in range(3):
        lo, sl = box_slices(I.shape, c, BOX1)
        p, _ = A.predict(models, cut(I, sl, flip)); m = unflip(lcc(p > 0), flip)
        cands.append(c.copy()); lvs.append(int(m.sum()))
        if m.sum() == 0: break
        idx = np.argwhere(m); c = (lo + idx.min(0) + lo + idx.max(0)) / 2
    j = int(np.argmax(lvs)); cc = cands[j]
    out = {"pick": j, "lcc_vol": lvs[j], "shift": float(np.linalg.norm(cc - np.asarray(c0)))}
    for name, center in (("fix", cc), ("c0", np.asarray(c0))):
        if name == "c0" and j == 0: out.update({k.replace("fix_", "c0_"): v for k, v in out.items() if k.startswith("fix_")}); continue
        sl2 = box_slices(I.shape, center, BOX2)[1]
        p2, _ = A.predict(models, cut(I, sl2, flip)); pr = unflip(p2 > 0, flip)
        out[f"{name}_vol"] = int(pr.sum()); out[f"{name}_ant"] = int(unflip(p2 == 1, flip).sum())
        out[f"{name}_touch"] = int(pr[0].any() or pr[-1].any() or pr[:, 0].any() or pr[:, -1].any() or pr[:, :, 0].any() or pr[:, :, -1].any())
        if S is not None:
            cs = S[sl2] == LABEL[side]
            out[f"{name}_dice"] = A.dice(pr, cs); out[f"{name}_fs_in"] = float(cs.sum() / (S == LABEL[side]).sum())
    if S is not None:
        idx = np.argwhere(S == LABEL[side]); tb = (idx.min(0) + idx.max(0)) / 2
        out["err_loc"] = float(np.linalg.norm(np.asarray(c0) - tb)); out["err_pick"] = float(np.linalg.norm(cc - tb))
    return out, cc
