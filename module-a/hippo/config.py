"""모듈 A 경로 설정. OASIS 데이터 위치는 환경변수로 바꿀 수 있음 (README '데이터 준비')"""
import os, glob

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

OASIS1_FS = os.environ.get("OASIS1_FS", os.path.join(ROOT, "oasis_data", "FreeSurfer"))
OASIS1_TABLE = os.environ.get("OASIS1_TABLE", os.path.join(ROOT, "oasis_data", "oasis_cross-sectional.csv"))
WEIGHTS = os.environ.get("HIPPO_WEIGHTS", os.path.join(ROOT, "weights", "ft_fold{}.pt"))
NORM_PATH = os.path.join(HERE, "norm_model_o3.json")
QC_PATH = os.path.join(HERE, "qc_rules.json")


def fs_dir(sid):
    """아틀라스 한 명의 FreeSurfer mri 폴더 (OASIS1_FS/<ID> 또는 OASIS1_FS/disc*/<ID>)"""
    for p in [os.path.join(OASIS1_FS, sid)] + sorted(glob.glob(os.path.join(OASIS1_FS, "*", sid))):
        if os.path.isfile(os.path.join(p, "mri", "orig.mgz")):
            return os.path.join(p, "mri")
    raise FileNotFoundError(f"OASIS-1 FreeSurfer에서 {sid}를 찾을 수 없음 (OASIS1_FS={OASIS1_FS}), README '데이터 준비' 참고")


def etiv(sids):
    """아틀라스들의 eTIV(cm³), OASIS-1 임상표에서 읽음"""
    import pandas as pd
    p = OASIS1_TABLE
    if not os.path.isfile(p):
        raise FileNotFoundError(f"OASIS-1 임상표가 없음 (OASIS1_TABLE={p}), README '데이터 준비' 참고")
    t = (pd.read_csv(p) if p.lower().endswith(".csv") else pd.read_excel(p)).set_index("ID")
    return {s: float(t.loc[s, "eTIV"]) for s in sids}
