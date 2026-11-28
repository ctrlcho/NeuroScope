"""성능 개선: MSD U-Net을 OASIS 노인 189명의 FreeSurfer 해마 라벨로 추가 학습: 사람 단위 5-fold

- 각 사람은 자기를 학습에 쓰지 않은 fold 모델로만 평가 (ft_eval.py)
- 정답: aseg 해마(17/53). FS에는 앞, 뒤 구분이 없어서, 기존 MSD 앙상블의 앞/뒤 판정을 FS 해마 안에 그대로 붙임
- 자르기: FS 해마 중심 + 무작위 이동(σ 3mm, 자동 위치 오차 흉내), 상자 48×64×48(후보 선택용) 또는 44×60×44(최종),
  오른쪽은 좌우 반전(MSD 방향). 정규화, 패딩, 증강, 손실은 원래 Colab 학습과 같음
- MSD 260개 중 매 epoch 100개를 섞음 (원래 능력, 앞뒤 구분 유지)
- fold k 모델은 MSD fold k 가중치에서 시작, 학습용 사람의 10%(내부 검증)로 가장 좋은 epoch 선택
"""
import os, sys, json, time
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, nibabel as nib
sys.path[:0] = [RESEARCH + "/oasis_apply"]
import apply_oasis as A
from loc_cache import load_ras, FS, LABEL
from seg_auto import box_slices, cut, BOX1, BOX2
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedKFold
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from monai.transforms import Compose, RandAffined, RandScaleIntensityd, RandShiftIntensityd, RandGaussianNoised

D = RESEARCH + "/finetune"; MSD = RESEARCH + "/data/Task04_Hippocampus"
J = 8; BIG = tuple(s + 2 * J for s in BOX1)  # 무작위 이동 여유를 둔 저장용 상자
EPOCHS, BS, N_MSD, LR = 30, 8, 100, 1e-4
torch.set_num_threads(2); torch.manual_seed(0); rng = np.random.default_rng(0)
AUG = Compose([RandAffined(keys=["img", "lbl"], prob=0.7, rotate_range=(0.17,) * 3, scale_range=(0.1,) * 3,
                           translate_range=(3,) * 3, mode=("bilinear", "nearest"), padding_mode="zeros"),
               RandScaleIntensityd(keys="img", factors=0.1, prob=0.5), RandShiftIntensityd(keys="img", offsets=0.1, prob=0.5),
               RandGaussianNoised(keys="img", std=0.02, prob=0.3)])
AUG.set_random_state(0)

def build_cache():
    """사람×좌우마다 FS 해마 중심 주변 큰 상자(영상 uint8, 라벨 0/1앞/2뒤)와 상자 안 중심 좌표"""
    f = f"{D}/oasis_crops.npz"
    if os.path.exists(f): return dict(np.load(f))
    ms = A.load_models(); d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv")
    out = {k: [] for k in ("ID", "side", "img", "lab", "cl")}
    for n, (sid, disc) in enumerate(zip(d.ID, d.disc)):
        I = load_ras(f"{FS}/{disc}/{sid}/mri/orig.mgz"); S = load_ras(f"{FS}/{disc}/{sid}/mri/aseg.mgz")
        for s, lab in LABEL.items():
            flip = s == "R"; idx = np.argwhere(S == lab); c = (idx.min(0) + idx.max(0)) / 2
            lo, sl = box_slices(I.shape, c, BIG)
            ci = cut(I, sl, flip); cm = cut(S == lab, sl, flip) > 0.5
            cl = c - lo
            if flip: cl[0] = BIG[0] - 1 - cl[0]
            _, sb = box_slices(BIG, cl, BOX1); x, src, dst = A.prep(ci[sb])
            with torch.no_grad():
                p = np.mean([torch.softmax(m(torch.from_numpy(x)[None, None]), 1)[0].numpy() for m in ms], 0)
            split = np.zeros(BIG, np.int8); tmp = np.zeros(BOX1, np.int8); tmp[src] = (1 + p[1:].argmax(0))[dst]; split[sb] = tmp
            ii = ndi.distance_transform_edt(split == 0, return_distances=False, return_indices=True)  # 상자 밖 FS 해마(드묾)는 가장 가까운 판정
            out["ID"].append(sid); out["side"].append(s); out["img"].append(ci.astype(np.uint8))
            out["lab"].append(np.where(cm, split[tuple(ii)], 0).astype(np.int8)); out["cl"].append(cl)
        if n % 20 == 0: print(f"cache {n}/{len(d)}", flush=True)
    out = {k: np.array(v) for k, v in out.items()}; np.savez(f, **out); return out

def load_msd():
    ids = [int(f[12:15]) for f in sorted(os.listdir(f"{MSD}/imagesTr")) if f.endswith(".nii.gz") and not f.startswith(".")]
    return [(nib.load(f"{MSD}/imagesTr/hippocampus_{i:03d}.nii.gz").get_fdata().astype(np.float32),
             nib.load(f"{MSD}/labelsTr/hippocampus_{i:03d}.nii.gz").get_fdata().astype(np.int64)) for i in ids]

def oasis_item(C, i, aug):
    size = BOX2 if (not aug or rng.random() < 0.5) else BOX1
    c = C["cl"][i] + (np.clip(rng.normal(0, 3, 3), -J, J) if aug else 0)
    _, sb = box_slices(BIG, c, size)
    x, src, dst = A.prep(C["img"][i][sb].astype(np.float32)); y = np.zeros(A.PAD, np.int64); y[dst] = C["lab"][i][sb][src]
    return x, y

def msd_item(im, lb):
    x, src, dst = A.prep(im); y = np.zeros(A.PAD, np.int64); y[dst] = lb[src]; return x, y

def batch(items, aug):
    xs, ys = [], []
    for x, y in items:
        if aug:
            o = AUG({"img": x[None], "lbl": y[None].astype(np.float32)}); x, y = np.asarray(o["img"])[0], np.asarray(o["lbl"])[0].round()
        xs.append(torch.as_tensor(x, dtype=torch.float32)[None]); ys.append(torch.as_tensor(y, dtype=torch.int64)[None])
    return torch.stack(xs), torch.stack(ys)

@torch.no_grad()
def val_dice(m, C, idx):
    m.eval(); r = []
    for i in idx:
        x, y = oasis_item(C, i, False); p = m(torch.from_numpy(x)[None, None]).argmax(1)[0].numpy()
        r.append(A.dice(p > 0, y > 0))
    m.train(); return float(np.mean(r))

if __name__ == "__main__":
    os.makedirs(D, exist_ok=True); t0 = time.time()
    C = build_cache(); msd = load_msd(); print(f"캐시 {len(C['ID'])}개, MSD {len(msd)}개, {time.time()-t0:.0f}s", flush=True)
    d = pd.read_csv(RESEARCH + "/oasis_apply/oasis_merged.csv")
    grp = np.where(d.CDR == 0, 0, np.where(d.CDR == 0.5, 1, 2))
    fold = np.zeros(len(d), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(d.ID, grp)): fold[te] = k
    json.dump(dict(zip(d.ID, map(int, fold))), open(f"{D}/folds.json", "w"), indent=0)
    fold_of = dict(zip(d.ID, fold)); item_fold = np.array([fold_of[s] for s in C["ID"]])
    lossf = DiceCELoss(to_onehot_y=True, softmax=True)
    for k in range(5):
        out = f"{D}/ft_fold{k}.pt"
        if os.path.exists(out): continue
        subs = d.ID[fold != k].to_numpy(); vsubs = set(np.random.default_rng(k).choice(subs, len(subs) // 10, replace=False))
        tr = [i for i in range(len(C["ID"])) if item_fold[i] != k and C["ID"][i] not in vsubs]
        va = [i for i in range(len(C["ID"])) if C["ID"][i] in vsubs]
        m = UNet(3, 1, 3, (16, 32, 64, 128), (2, 2, 2), num_res_units=2)
        m.load_state_dict(torch.load(f"{A.W_DIR}/unet_fold{k}.pt", map_location="cpu")); m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        best = val_dice(m, C, va); torch.save(m.state_dict(), out + ".tmp"); best_ep = 0
        print(f"[fold {k}] 학습 {len(tr)} / 내부검증 {len(va)} (반구) | 시작 Dice {best:.3f}", flush=True)
        for ep in range(1, EPOCHS + 1):
            items = [("o", i) for i in tr] + [("m", j) for j in rng.choice(len(msd), N_MSD, replace=False)]
            rng.shuffle(items); tl = []
            for b in range(0, len(items) - BS + 1, BS):
                x, y = batch([oasis_item(C, i, True) if t == "o" else msd_item(*msd[i]) for t, i in items[b:b + BS]], True)
                loss = lossf(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
            sched.step(); v = val_dice(m, C, va)
            if v > best: best, best_ep = v, ep; torch.save(m.state_dict(), out + ".tmp")
            print(f"[fold {k}] ep {ep} loss {np.mean(tl):.3f} val Dice {v:.3f} (최고 {best:.3f} @ {best_ep}) {time.time()-t0:.0f}s", flush=True)
        os.replace(out + ".tmp", out)
    print("학습 끝", flush=True)
