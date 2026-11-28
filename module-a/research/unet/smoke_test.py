import torch, monai, numpy as np, nibabel as nib, pandas as pd, os, json, time, random
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print('torch', torch.__version__, '| monai', monai.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음 (런타임 유형을 GPU로 바꾸세요)')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

R = RESEARCH + '/data/Task04_Hippocampus'
ids = sorted(int(f[12:15]) for f in os.listdir(f'{R}/labelsTr') if f.startswith('hippocampus_'))
print(len(ids))

FOLDS = {"1": 0, "3": 0, "4": 0, "6": 2, "7": 3, "8": 3, "11": 4, "14": 3, "15": 4, "17": 3, "19": 2, "20": 2, "23": 3, "24": 3, "25": 1, "26": 1, "33": 2, "34": 2, "35": 4, "36": 4, "37": 1, "38": 1, "39": 4, "40": 4, "41": 1, "42": 1, "44": 2, "45": 0, "46": 0, "48": 3, "49": 3, "50": 3, "51": 2, "52": 2, "53": 3, "56": 2, "57": 1, "58": 1, "60": 4, "64": 4, "65": 1, "67": 1, "68": 1, "70": 1, "74": 2, "75": 3, "77": 4, "83": 0, "84": 0, "87": 3, "88": 3, "89": 4, "90": 4, "91": 0, "92": 0, "93": 3, "94": 3, "95": 1, "96": 1, "97": 4, "98": 4, "99": 4, "101": 3, "102": 3, "104": 2, "105": 3, "106": 3, "107": 0, "108": 0, "109": 3, "114": 2, "123": 2, "124": 2, "125": 0, "126": 0, "127": 0, "130": 4, "132": 0, "133": 2, "135": 2, "136": 2, "138": 4, "141": 4, "142": 4, "143": 3, "144": 3, "145": 1, "146": 1, "148": 2, "149": 3, "150": 3, "152": 1, "154": 2, "155": 3, "156": 3, "157": 1, "158": 1, "160": 4, "161": 2, "162": 2, "163": 1, "164": 1, "165": 4, "166": 4, "169": 0, "170": 0, "171": 2, "172": 2, "173": 0, "174": 0, "175": 1, "176": 1, "177": 0, "178": 0, "180": 3, "181": 0, "184": 0, "185": 0, "188": 2, "189": 1, "190": 1, "193": 4, "194": 4, "195": 2, "197": 4, "199": 4, "203": 2, "204": 2, "205": 1, "207": 1, "210": 1, "212": 3, "215": 4, "216": 4, "217": 3, "219": 0, "220": 0, "221": 1, "222": 1, "223": 4, "224": 4, "225": 2, "226": 2, "227": 2, "228": 2, "229": 0, "230": 0, "231": 4, "232": 4, "233": 1, "234": 1, "235": 2, "236": 2, "238": 1, "242": 3, "243": 1, "244": 1, "245": 3, "248": 4, "249": 1, "250": 1, "251": 0, "252": 0, "253": 1, "257": 4, "259": 3, "260": 3, "261": 3, "263": 2, "264": 2, "265": 4, "268": 4, "269": 3, "274": 1, "276": 1, "277": 3, "279": 3, "280": 3, "282": 3, "286": 2, "287": 0, "288": 0, "289": 0, "290": 0, "292": 3, "294": 0, "295": 3, "296": 3, "297": 2, "298": 2, "299": 0, "300": 0, "301": 3, "302": 3, "303": 2, "304": 2, "305": 0, "308": 0, "309": 4, "310": 4, "311": 4, "314": 1, "316": 2, "317": 3, "318": 3, "319": 2, "320": 2, "321": 0, "322": 0, "325": 3, "326": 3, "327": 1, "328": 1, "329": 0, "330": 0, "331": 0, "332": 0, "333": 4, "334": 4, "335": 0, "336": 0, "337": 3, "338": 3, "340": 4, "341": 2, "343": 4, "345": 1, "349": 0, "350": 0, "351": 2, "352": 2, "353": 4, "354": 4, "355": 0, "356": 0, "358": 0, "359": 1, "360": 1, "361": 0, "363": 2, "366": 4, "367": 0, "368": 0, "370": 1, "372": 1, "373": 4, "374": 4, "375": 0, "376": 0, "378": 2, "380": 2, "381": 1, "383": 3, "385": 1, "386": 1, "387": 2, "389": 1, "390": 1, "393": 4, "394": 4}
FOLDS = {int(k): v for k, v in FOLDS.items()}
assert set(FOLDS) == set(ids), 'ID 목록이 베이스라인과 다름'
assert all(FOLDS[i] == FOLDS[i+1] for i in ids if i % 2 == 1 and i+1 in FOLDS), '쌍이 서로 다른 fold에 있음'
print({f: sum(v == f for v in FOLDS.values()) for f in range(5)})

# 전처리: 영상별 1~99 백분위 정규화 (베이스라인과 동일) → 48×64×48로 가운데 패딩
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
print('로드 완료', len(DATA))

from monai.networks.nets import UNet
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
    return p[o[0]:o[0]+s[0], o[1]:o[1]+s[1], o[2]:o[2]+s[2]]

EPOCHS, BS, LR, SEED = 10, 16, 1e-3, 0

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
    dl = DataLoader(DS(train, True), batch_size=BS, shuffle=True, num_workers=0, drop_last=True)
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
for f in range(1):
    print(f'=== fold {f} ==='); ALL += run_fold(f)
    df = pd.DataFrame(ALL); df.to_csv('unet_grouped.csv', index=False)
    print(f'누적 {len(df)}개: Dice(앞/뒤 평균) {((df.d_ant + df.d_post) / 2).mean():.4f} | 전체 {df.d_whole.mean():.4f}')

df = pd.read_csv('unet_grouped.csv'); df['d_mean'] = (df.d_ant + df.d_post) / 2
df['vol_err_pct'] = (df.vol_pred - df.vol_gt) / df.vol_gt * 100
print(df[['d_ant', 'd_post', 'd_mean', 'd_whole', 'vol_err_pct']].describe().round(4))
print('\nfold별 Dice(앞/뒤 평균):', df.groupby('fold').d_mean.mean().round(4).to_dict())
print('부피 상관 r =', np.corrcoef(df.vol_gt, df.vol_pred)[0, 1].round(4))