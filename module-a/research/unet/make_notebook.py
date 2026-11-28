"""Colab 노트북 생성: 모듈 A 경량 3D U-Net (MSD Task04, 쌍 단위 5-fold)"""
import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, nbformat as nbf

folds = json.load(open(RESEARCH + "/baseline/folds_pairgrouped_seed0.json"))
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 모듈 A: 경량 3D U-Net 해마 분할 (MSD Task04)

**목적**: 아틀라스 정합 베이스라인과 **똑같은 데이터 분할**에서 Dice를 비교한다.

- 데이터: MSD Task04_Hippocampus 학습 260개 (테스트 130개는 정답 없음 → 사용 안 함)
- 분할: **쌍(= 같은 사람의 좌/우 해마, 연속 ID 2k-1, 2k) 단위 5-fold**. 베이스라인과 fold 배정이 100% 동일 (아래 `FOLDS`)
- 라벨: 0 배경 / 1 앞부분 / 2 뒷부분
- 주 지표: 앞, 뒤 Dice 평균 (MSD 관례), 보조: 해마 전체 Dice, 부피 오차
- 출력: `unet_grouped.csv` (베이스라인 `mas_grouped_k15_c40_s0.csv`와 같은 열 구성)

런타임 → 런타임 유형 변경 → **T4 GPU** 로 설정 후 위에서부터 실행.""")

code("""!pip -q install monai nibabel
import torch, monai, numpy as np, nibabel as nib, pandas as pd, os, json, time, random
print('torch', torch.__version__, '| monai', monai.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음 (런타임 유형을 GPU로 바꾸세요)')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'""")

code("""# MSD Task04 다운로드 (약 28MB, 신청 불필요)
if not os.path.exists('Task04_Hippocampus'):
    !wget -q https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar
    !tar -xf Task04_Hippocampus.tar
R = 'Task04_Hippocampus'
ids = sorted(int(f[12:15]) for f in os.listdir(f'{R}/labelsTr') if f.startswith('hippocampus_'))
print(len(ids), '개 (260이어야 함)')""")

code("FOLDS = " + json.dumps({str(k): v for k, v in folds.items()}) + """
FOLDS = {int(k): v for k, v in FOLDS.items()}
assert set(FOLDS) == set(ids), 'ID 목록이 베이스라인과 다름'
assert all(FOLDS[i] == FOLDS[i+1] for i in ids if i % 2 == 1 and i+1 in FOLDS), '쌍이 서로 다른 fold에 있음'
print({f: sum(v == f for v in FOLDS.values()) for f in range(5)})""")

code("""# 전처리: 영상별 1~99 백분위 정규화 (베이스라인과 동일) → 48×64×48로 가운데 패딩
PAD = (48, 64, 48)
def load(i):
    im = nib.load(f'{R}/imagesTr/hippocampus_{i:03d}.nii.gz').get_fdata().astype(np.float32)
    lb = nib.load(f'{R}/labelsTr/hippocampus_{i:03d}.nii.gz').get_fdata().astype(np.int64)
    lo, hi = np.percentile(im, [1, 99]); im = np.clip((im - lo) / (hi - lo + 1e-8), 0, 1)
    return im, lb
def pad(a, fill=0):
    out = np.full(PAD, fill, a.dtype); off = [(P - s) // 2 for P, s in zip(PAD, a.shape)]
    out[off[0]:off[0]+a.shape[0], off[1]:off[1]+a.shape[1], off[2]:off[2]+a.shape[2]] = a
    return out, off
DATA = {}
for i in ids:
    im, lb = load(i); assert all(s <= P for s, P in zip(im.shape, PAD)), (i, im.shape)
    pim, off = pad(im); plb, _ = pad(lb)
    DATA[i] = dict(img=pim[None], lbl=plb[None], off=off, shape=im.shape)
print('로드 완료', len(DATA))""")

code("""from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.transforms import Compose, RandAffined, RandGaussianNoised, RandScaleIntensityd, RandShiftIntensityd
from torch.utils.data import Dataset, DataLoader

# 좌우 반전 증강은 쓰지 않는다: MSD는 좌/우 해마를 한 방향으로 통일해 둔 상태라, 반전하면 없는 방향의 해마를 만들게 됨
AUG = Compose([
    RandAffined(keys=['img', 'lbl'], prob=0.7, rotate_range=(0.17, 0.17, 0.17), scale_range=(0.1, 0.1, 0.1),
                translate_range=(3, 3, 3), mode=('bilinear', 'nearest'), padding_mode='zeros'),
    RandScaleIntensityd(keys='img', factors=0.1, prob=0.5),
    RandShiftIntensityd(keys='img', offsets=0.1, prob=0.5),
    RandGaussianNoised(keys='img', std=0.02, prob=0.3),
])
class DS(Dataset):
    def __init__(s, idx, aug): s.idx, s.aug = idx, aug
    def __len__(s): return len(s.idx)
    def __getitem__(s, k):
        d = {'img': DATA[s.idx[k]]['img'].copy(), 'lbl': DATA[s.idx[k]]['lbl'].copy()}
        if s.aug: d = AUG(d)
        return torch.as_tensor(np.asarray(d['img']), dtype=torch.float32), torch.as_tensor(np.asarray(d['lbl']), dtype=torch.long)

def make_model():
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128), strides=(2, 2, 2), num_res_units=2).to(DEV)
print('파라미터 수:', sum(p.numel() for p in make_model().parameters()))

def dice(a, b, k=None):
    a, b = ((a > 0), (b > 0)) if k is None else ((a == k), (b == k))
    s = a.sum() + b.sum(); return 2 * (a & b).sum() / s if s else np.nan

@torch.no_grad()
def predict(model, i):
    model.eval(); x = torch.as_tensor(DATA[i]['img'][None], dtype=torch.float32, device=DEV)
    p = model(x).argmax(1)[0].cpu().numpy(); o, s = DATA[i]['off'], DATA[i]['shape']
    return p[o[0]:o[0]+s[0], o[1]:o[1]+s[1], o[2]:o[2]+s[2]]""")

code("""EPOCHS, BS, LR, SEED = 300, 16, 1e-3, 0

def run_fold(f, folds=FOLDS):
    torch.manual_seed(SEED + f); np.random.seed(SEED + f); random.seed(SEED + f)
    test = [i for i in ids if folds[i] == f]
    train_all = [i for i in ids if folds[i] != f]
    # 모델 선택용 내부 검증: 학습 fold의 쌍 10%를 떼어냄 (테스트 fold는 끝까지 안 봄)
    tp = sorted({(i + 1) // 2 for i in train_all}); rng = np.random.default_rng(100 + f)
    vpairs = set(rng.choice(tp, size=max(1, len(tp) // 10), replace=False))
    val = [i for i in train_all if (i + 1) // 2 in vpairs]; train = [i for i in train_all if (i + 1) // 2 not in vpairs]
    model = make_model(); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS); lossf = DiceCELoss(to_onehot_y=True, softmax=True)
    dl = DataLoader(DS(train, True), batch_size=BS, shuffle=True, num_workers=2, drop_last=True)
    best, best_ep, t0 = -1, -1, time.time()
    for ep in range(EPOCHS):
        model.train()
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(); loss = lossf(model(x), y); loss.backward(); opt.step()
        sched.step()
        if ep % 10 == 9 or ep == EPOCHS - 1:
            vs = []
            for i in val:
                pr = predict(model, i); gt = DATA[i]['lbl'][0][tuple(slice(o, o + s) for o, s in zip(DATA[i]['off'], DATA[i]['shape']))]
                vs.append((dice(pr, gt, 1) + dice(pr, gt, 2)) / 2)
            vd = float(np.mean(vs))
            if vd > best: best, best_ep = vd, ep; torch.save(model.state_dict(), f'unet_fold{f}.pt')
            if ep % 50 == 49: print(f'  fold{f} ep{ep+1} loss {loss.item():.3f} val {vd:.4f} (best {best:.4f}@{best_ep+1}) {time.time()-t0:.0f}s')
    model.load_state_dict(torch.load(f'unet_fold{f}.pt')); rows = []
    for i in test:
        pr = predict(model, i); gt = load(i)[1]
        rows.append(dict(id=i, fold=f, d_ant=dice(pr, gt, 1), d_post=dice(pr, gt, 2), d_whole=dice(pr, gt),
                         vol_gt=int((gt > 0).sum()), vol_pred=int((pr > 0).sum()), best_ep=best_ep + 1, val_dice=best))
    return rows

ALL = []
for f in range(5):
    print(f'=== fold {f} ==='); ALL += run_fold(f)
    df = pd.DataFrame(ALL); df.to_csv('unet_grouped.csv', index=False)
    print(f'누적 {len(df)}개: Dice(앞/뒤 평균) {((df.d_ant + df.d_post) / 2).mean():.4f} | 전체 {df.d_whole.mean():.4f}')""")

code("""df = pd.read_csv('unet_grouped.csv'); df['d_mean'] = (df.d_ant + df.d_post) / 2
df['vol_err_pct'] = (df.vol_pred - df.vol_gt) / df.vol_gt * 100
print(df[['d_ant', 'd_post', 'd_mean', 'd_whole', 'vol_err_pct']].describe().round(4))
print('\\nfold별 Dice(앞/뒤 평균):', df.groupby('fold').d_mean.mean().round(4).to_dict())
print('부피 상관 r =', np.corrcoef(df.vol_gt, df.vol_pred)[0, 1].round(4))""")

md("""## 결과 저장
`unet_grouped.csv`와 `unet_fold*.pt`를 내려받아 공유 폴더에 넣어 주세요 (왼쪽 파일 탭 → 우클릭 → 다운로드).
구글 드라이브에 바로 저장하려면 아래 셀을 실행하세요.""")

code("""from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/moduleA && cp unet_grouped.csv unet_fold*.pt /content/drive/MyDrive/moduleA/ && ls -la /content/drive/MyDrive/moduleA""")

nb["cells"] = C
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, RESEARCH + "/unet/moduleA_unet_msd.ipynb")
print("written")
