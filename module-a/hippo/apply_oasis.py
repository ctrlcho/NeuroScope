"""U-Net 불러오기, 입력 준비, 예측 (MONAI 3D U-Net, 5개 앙상블 = softmax 평균)"""
import numpy as np, torch
from monai.networks.nets import UNet
from . import config

PAD = (48, 64, 48)
torch.set_num_threads(2)


def load_models(pattern=None):
    ms = []
    for f in range(5):
        m = UNet(3, 1, 3, (16, 32, 64, 128), (2, 2, 2), num_res_units=2)
        m.load_state_dict(torch.load((pattern or config.WEIGHTS).format(f), map_location="cpu")); m.eval(); ms.append(m)
    return ms


def prep(ci):
    """영상별 1~99 백분위 정규화 → 48×64×48 가운데 패딩(크면 가운데 자르기)"""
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
