"""모듈 A 베이스라인: MSD Task04 다중 아틀라스 정합 분할 (Multi-Atlas Segmentation)

- 대상(target) 1개마다: 학습 fold에서 후보 아틀라스 CAND개를 뽑아 affine 정합 → 상관(NCC)이 높은 K개 선택
  → SyN 비선형 정합 → 라벨을 대상 공간으로 옮김 → 다수결 융합
- 교차검증은 쌍(= 같은 사람의 좌/우 해마) 단위로 묶어서 나눈다 (MSD의 연속 ID 2k-1, 2k)
- mode=grouped    : 정상 평가 (짝은 항상 같은 fold → 아틀라스 후보에 절대 안 들어감)
- mode=partner    : 누수 측정용. 짝이 학습 쪽에 있는 대상만 골라, 짝을 후보에 '강제로 포함' vs '제외'를 짝지어 비교
"""
import os, sys, json, time, argparse
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
import numpy as np, pandas as pd, ants
from multiprocessing import Pool

R = RESEARCH + "/data/Task04_Hippocampus"
TRAIN_IDS = sorted(int(f[12:15]) for f in os.listdir(f"{R}/labelsTr") if f.startswith("hippocampus_"))

def pair_of(i):  # (1,2)->1, (3,4)->2 ...
    return (i + 1) // 2

def partner(i):
    return i + 1 if i % 2 == 1 else i - 1

def load(i):
    im = ants.image_read(f"{R}/imagesTr/hippocampus_{i:03d}.nii.gz")
    lb = ants.image_read(f"{R}/labelsTr/hippocampus_{i:03d}.nii.gz")
    a = im.numpy()
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip((a - lo) / (hi - lo + 1e-8), 0, 1).astype("float32")
    im = ants.from_numpy(a, origin=im.origin, spacing=im.spacing, direction=im.direction)
    return im, lb

CACHE = {}
def get(i):
    if i not in CACHE:
        CACHE[i] = load(i)
    return CACHE[i]

def ncc(a, b):
    a = a.numpy().ravel(); b = b.numpy().ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8))

def dice(a, b, k=None):
    if k is None:
        a = a > 0; b = b > 0
    else:
        a = a == k; b = b == k
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan

def segment(target, pool, K, cand, seed):
    fi, fl = get(target)
    rng = np.random.default_rng(seed * 100003 + target)
    cands = list(rng.choice(pool, size=min(cand, len(pool)), replace=False))
    scored = []
    for a in cands:
        mi, _ = get(a)
        r = ants.registration(fixed=fi, moving=mi, type_of_transform="Affine")
        scored.append((ncc(fi, r["warpedmovout"]), a))
    scored.sort(reverse=True)
    chosen = [a for _, a in scored[:K]]
    votes = np.zeros((3,) + fi.shape, dtype=np.int16)
    for a in chosen:
        mi, ml = get(a)
        r = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN")
        w = ants.apply_transforms(fixed=fi, moving=ml, transformlist=r["fwdtransforms"],
                                  interpolator="genericLabel").numpy().astype(int)
        for k in range(3):
            votes[k] += (w == k)
    pred = votes.argmax(0)
    gt = fl.numpy().astype(int)
    vox = float(np.prod(fi.spacing))
    return dict(id=target, d_ant=dice(pred, gt, 1), d_post=dice(pred, gt, 2), d_whole=dice(pred, gt),
                vol_gt=(gt > 0).sum() * vox, vol_pred=(pred > 0).sum() * vox,
                top_atlas=chosen[0], top_ncc=scored[0][0], chosen=json.dumps([int(c) for c in chosen]))

def job(args):
    target, pool, K, cand, seed, tag = args
    t = time.time()
    r = segment(target, pool, K, cand, seed)
    r.update(tag=tag, sec=round(time.time() - t, 1))
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="grouped", choices=["grouped", "partner"])
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--cand", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ids = np.array(TRAIN_IDS)
    pairs = np.array([pair_of(i) for i in ids])
    upairs = np.unique(pairs)
    rng = np.random.default_rng(a.seed)
    fold_of_pair = dict(zip(rng.permutation(upairs), np.arange(len(upairs)) % a.folds))
    fold = np.array([fold_of_pair[p] for p in pairs])

    jobs = []
    if a.mode == "grouped":
        for f in range(a.folds):
            pool = [int(i) for i in ids[fold != f]]
            for t in ids[fold == f]:
                jobs.append((int(t), pool, a.k, a.cand, a.seed, f"fold{f}"))
    else:
        # 짝이 학습 풀에 들어올 수 있는 대상: 짝도 라벨이 있는 90쌍. 한 쌍당 한쪽(홀수 ID)만 대상으로.
        idset = set(ids.tolist())
        targets = [int(i) for i in ids if i % 2 == 1 and partner(i) in idset]
        for t in targets:
            base_pool = [int(i) for i in ids if pair_of(i) != pair_of(t)]
            # 제외: 같은 후보 수에서 짝 없이 / 포함: 후보 중 하나를 짝으로 교체
            jobs.append((t, base_pool, a.k, a.cand, a.seed, "excluded"))
            jobs.append((t, base_pool + [partner(t)], a.k, a.cand, a.seed, "included_forced"))
    if a.limit:
        jobs = jobs[: a.limit]

    if a.mode == "partner":
        # included_forced: 짝을 반드시 후보에 넣기 위해 segment 호출 전에 후보 샘플링을 우회
        pass

    out = a.out or f"mas_{a.mode}_k{a.k}_c{a.cand}_s{a.seed}.csv"
    rows = []
    t0 = time.time()
    with Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(job_wrapper if a.mode == "partner" else job, jobs), 1):
            rows.append(r)
            if n % 20 == 0 or n == len(jobs):
                df = pd.DataFrame(rows); df.to_csv(out, index=False)
                dm = (df.d_ant + df.d_post) / 2
                print(f"[{n}/{len(jobs)}] {time.time()-t0:.0f}s  mean Dice(ant/post avg) {dm.mean():.4f}  whole {df.d_whole.mean():.4f}", flush=True)
    print("saved", out)

def job_wrapper(args):
    """partner 모드: included_forced는 후보에 짝을 반드시 포함시킨다."""
    target, pool, K, cand, seed, tag = args
    t = time.time()
    if tag == "included_forced":
        p = partner(target)
        rest = [x for x in pool if x != p]
        rng = np.random.default_rng(seed * 100003 + target)
        cands = list(rng.choice(rest, size=min(cand, len(rest)), replace=False))
        cands[-1] = p  # 후보 수는 같게, 마지막 하나만 짝으로 교체
        r = segment_fixed(target, cands, K)
    else:
        r = segment(target, pool, K, cand, seed)
    r.update(tag=tag, sec=round(time.time() - t, 1), partner_chosen=int(partner(target) in json.loads(r["chosen"])),
             partner_top=int(r["top_atlas"] == partner(target)))
    return r

def segment_fixed(target, cands, K):
    fi, fl = get(target)
    scored = []
    for a in cands:
        mi, _ = get(a)
        r = ants.registration(fixed=fi, moving=mi, type_of_transform="Affine")
        scored.append((ncc(fi, r["warpedmovout"]), a))
    scored.sort(reverse=True)
    chosen = [a for _, a in scored[:K]]
    votes = np.zeros((3,) + fi.shape, dtype=np.int16)
    for a in chosen:
        mi, ml = get(a)
        r = ants.registration(fixed=fi, moving=mi, type_of_transform="SyN")
        w = ants.apply_transforms(fixed=fi, moving=ml, transformlist=r["fwdtransforms"],
                                  interpolator="genericLabel").numpy().astype(int)
        for k in range(3):
            votes[k] += (w == k)
    pred = votes.argmax(0); gt = fl.numpy().astype(int); vox = float(np.prod(fi.spacing))
    return dict(id=target, d_ant=dice(pred, gt, 1), d_post=dice(pred, gt, 2), d_whole=dice(pred, gt),
                vol_gt=(gt > 0).sum() * vox, vol_pred=(pred > 0).sum() * vox,
                top_atlas=chosen[0], top_ncc=scored[0][0], chosen=json.dumps([int(c) for c in chosen]))

if __name__ == "__main__":
    main()
