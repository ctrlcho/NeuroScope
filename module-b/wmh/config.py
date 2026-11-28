from dataclasses import dataclass, asdict


@dataclass
class Config:
    """파이프라인 설정. 모달리티를 바꿔도 같은 코드가 돌도록 설계했다."""

    # --- 모달리티 ---
    modality: str = "t1"
    polarity: str = "dark"        # t1 -> 병변이 어둡다, flair -> 밝다

    # --- 강도 정규화 방식 ---
    #  "tissue_anchor" : GM 피크=0, WM 피크=1 로 놓는 2조직 앵커 정규화 (T1)
    #                    -> 점수 = 1 - I_norm, 즉 "정상 백질에서 회백질 쪽으로 얼마나 내려왔나"
    #  "nawm_z_upper"  : NAWM 피크 기준, 정상쪽(밝은쪽) 절반으로만 추정한 robust sigma (FLAIR)
    norm: str = "tissue_anchor"
    ref_ratio: float = 0.0
    ref_sigma: float = 0.0

    # --- 공간 평활 (아핀 정합 오차 흡수) ---
    score_smooth_mm: float = 2.5

    # --- 정상 기준 지도(normative map) 대비 편차를 쓸 것인가 ---
    use_normative: bool = True
    normative_floor: float = 0.06   # sigma 하한 (대비 단위)
    min_cover: float = 0.80         # 대조군 중 이 비율 이상에서 백질 영역이어야 평가

    # --- hysteresis 임계화 ---
    # use_normative=True  -> 단위는 "젊은 대조군 대비 sigma"
    # use_normative=False -> 단위는 "GM-WM 대비 비율"
    # 작동점 (seed_t, grow_t) = (5.0, 3.5) 은 눈대중이 아니라 합성 병변 정답 기준
    # 평균 Dice 를 최대화해 고른 값이다. scripts/synth_eval.py 참고.
    seed_t: float = 5.0
    grow_t: float = 3.5
    max_t: float = 1.30           # 원점수 기준: 이보다 어두우면 병변이 아니라 CSF/부분용적

    # --- 백질 영역 정의 ---
    p_wm_min: float = 0.80        # 젊은 대조군에서 백질일 확률 (하한)
    p_gm_max: float = 0.15        # 젊은 대조군에서 회백질일 확률 (상한) -> 심부 회백질 배제
    wm_closing_mm: float = 3.0    # 피험자 자신의 WM 을 닫아 병변을 회수
    # 닫힘만으로는 부족한 경우: 백질 영역의 '구멍'을 슬라이스별로 메운다.
    # T1 조직분할은 병변을 GM/CSF 로 돌려버리기 때문에 (측정: 정답의 41% 만 WM 라벨)
    # 병변은 백질 안의 구멍으로 남는다. 2D 로 메우면 피질을 끌어오지 않으면서
    # 그 구멍만 회수한다 (60명 중 6명 표본에서 정답 포함률 0.64 -> 0.93).
    # 3D 로 메우면 뇌실에 닿은 병변은 구멍이 아니어서 회수되지 않는다.
    fill_holes_2d: bool = False
    erode_ventricle_mm: float = 3.0   # 뇌실 경계 부분용적 배제 폭
    erode_csf_mm: float = 1.5         # 그 밖의 CSF(뇌구, 측두각) 경계 배제 폭
    exclude_cortex_mm: float = 2.0

    # --- 정리 / 지표 ---
    min_lesion_mm3: float = 50.0
    periventricular_mm: float = 10.0
    grade_cuts_pct: tuple = (2.0, 6.0, 12.0)   # 병변부하(%) 기준 유사등급 경계

    seed: int = 20260913

    def as_dict(self):
        d = asdict(self)
        d["grade_cuts_pct"] = list(d["grade_cuts_pct"])
        return d

    @staticmethod
    def for_modality(m: str, **kw):
        m = m.lower()
        if m == "t1":
            c = Config(modality="t1", polarity="dark", norm="tissue_anchor",
                       use_normative=True, seed_t=5.0, grow_t=3.5, max_t=1.30)
        elif m == "flair":
            # FLAIR: 병변이 밝고 대비가 커서 NAWM 기준 z 로 임계한다.
            # FLAIR 는 병변 대비가 커서 정상 기준 지도 없이 NAWM 기준 z 만으로 충분하다.
            # FLAIR 에서는 뇌실 주변을 깎지 않는다. T1 에서 그것이 필요했던 이유는
            # 뇌척수액 부분용적이 복셀을 어둡게 만들어 '병변처럼' 보였기 때문인데,
            # FLAIR 는 뇌척수액이 눌려 있어 부분용적이 오히려 어둡게 만든다.
            # 게다가 WMH 의 대부분이 뇌실주위에 있어 깎으면 정답을 잃는다
            # (표본에서 3mm 깎으면 정답 포함률 0.86 -> 0.66).
            # 작동점 (seed_t, grow_t) = (5.0, 3.0) 은 WMH 챌린지 2017 학습셋 60명의
            # **전문가 정답** 기준으로 고른 값이다. 사이트(스캐너) 하나를 떼고
            # 나머지 두 곳에서 고르는 leave-one-site-out 을 세 번 돌렸을 때
            # 세 폴드가 모두 seed 5.0 / grow 3.0~3.4 를 골랐다. scripts/eval_wmh.py 참고.
            #
            # score_smooth_mm=0: OASIS-1 에서 2.5mm 평활이 필요했던 이유는 아핀 정합만
            # 된 아틀라스 공간에서 조직 경계가 피험자마다 어긋났기 때문이다. 여기서는
            # FLAIR 와 정답이 같은 원본 격자에 있어 정합 오차가 없고, 평활은 병변
            # 경계만 흐려 Dice 를 깎았다 (측정: 2.5mm 0.555 -> 0mm 0.598).
            c = Config(modality="flair", polarity="bright", norm="nawm_z_upper",
                       use_normative=False, seed_t=5.0, grow_t=3.0,
                       max_t=1e9, min_lesion_mm3=15.0, score_smooth_mm=0.0,
                       erode_ventricle_mm=0.0, fill_holes_2d=True)
        else:
            raise ValueError(f"unknown modality: {m}")
        for k, v in kw.items():
            if not hasattr(c, k):
                raise AttributeError(k)
            setattr(c, k, v)
        return c

    # 두꺼운 슬라이스 FLAIR (OASIS-3: 5 mm / 6 mm 간격) 용 작동점.
    # 근거: WMH 챌린지 60명의 FLAIR 를 이웃 두 장 평균으로 6 mm 로 두껍게 만든 뒤
    # 정답 기준으로 다시 고르면, 사이트 하나를 떼는 세 폴드가 모두 grow 2.5 를 골랐다
    # (뗀 사이트 평균 Dice 0.558 -> 0.588). 부분용적 때문에 병변 가장자리 대비가
    # 줄어 성장 문턱을 낮춰야 한다. 씨앗 문턱(5.0)은 그대로다.
    # 이 보정 없이 5.0/3.0 을 쓰면 부피를 중앙값 21% 과소추정한다.
    # scripts/thick_slice_wmh.py, out/thick_slice_summary.json 참고.
    THICK_SLICE_MM = 4.5

    @staticmethod
    def for_fixed_ref(ratio: float, sigma: float, slice_mm: float = float("nan"), **kw) -> "Config":
        kw.setdefault("seed_t", 6.0)
        if "grow_t" not in kw:
            thick = slice_mm == slice_mm and slice_mm >= Config.THICK_SLICE_MM
            kw["grow_t"] = 3.0 if thick else 3.5
        return Config.for_modality("flair", norm="fixed_ref", ref_ratio=ratio, ref_sigma=sigma, **kw)

    @staticmethod
    def for_flair_slices(slice_mm: float, **kw):
        c = Config.for_modality("flair", **kw)
        if slice_mm == slice_mm and slice_mm >= Config.THICK_SLICE_MM and "grow_t" not in kw:
            c.grow_t = 2.5
        return c
