from __future__ import annotations

import os
import time

import numpy as np

from .io_wmh import gmm3_labels

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(HERE, "templates", "MNI152_T1_1mm.nii.gz")
TPL_MASK = os.path.join(HERE, "templates", "MNI152_T1_1mm_Brain_Mask.nii.gz")

_TPL: tuple | None = None


def templates(ants) -> tuple:
    global _TPL
    if _TPL is None:
        _TPL = (ants.image_read(TPL), ants.image_read(TPL_MASK))
    return _TPL


def prepare(t1_path: str, flair_path: str, ventricle_mask: str | None = None) -> dict:
    import ants
    t0 = time.time()
    tpl, tmask = templates(ants)
    t1 = ants.image_read(t1_path)
    fl = ants.image_read(flair_path)

    reg = ants.registration(fixed=t1, moving=tpl, type_of_transform="SyNRA",
                            aff_metric="mattes", verbose=False)
    bm = ants.apply_transforms(fixed=t1, moving=tmask, transformlist=reg["fwdtransforms"],
                               interpolator="nearestNeighbor")
    brain_t1 = bm.numpy() > 0.5
    bimg = bm.new_image_like(brain_t1.astype("float32"))

    t1n = ants.n4_bias_field_correction(t1, mask=bimg)

    a = ants.atropos(a=t1n, x=bimg, i="kmeans[3]", m="[0.2,1x1x1]", c="[5,0]")
    seg_a = a["segmentation"].numpy().astype(np.uint8)
    seg_a[~brain_t1] = 0
    seg_g = gmm3_labels(t1n.numpy(), brain_t1)
    vox1 = float(np.prod(t1.spacing))

    def ml1(m: np.ndarray) -> float:
        return float(m.sum() * vox1 / 1000.0)

    t1b = t1n * bimg
    rig = ants.registration(fixed=fl, moving=t1b, type_of_transform="Rigid",
                            aff_metric="mattes", verbose=False)
    tf = rig["fwdtransforms"]

    def to_fl(img, interp: str):
        return ants.apply_transforms(fixed=fl, moving=img, transformlist=tf, interpolator=interp)

    brain = to_fl(bimg, "linear").numpy() > 0.5
    seg_a_fl = to_fl(t1n.new_image_like(seg_a.astype("float32")), "genericLabel").numpy().astype(np.uint8)
    seg_g_fl = to_fl(t1n.new_image_like(seg_g.astype("float32")), "genericLabel").numpy().astype(np.uint8)
    seg_a_fl[~brain] = 0
    seg_g_fl[~brain] = 0
    t1_on_fl = to_fl(t1n, "linear")
    mi = float(ants.image_mutual_information(fl, t1_on_fl))

    vent = None
    if ventricle_mask is not None:
        vm = ants.image_read(ventricle_mask)
        vm = ants.resample_image_to_target(vm, t1, interp_type="nearestNeighbor")
        vent = to_fl(vm, "linear").numpy() > 0.5

    fln = ants.n4_bias_field_correction(fl, mask=fl.new_image_like(brain.astype("float32")))

    vox = float(np.prod(fl.spacing))
    meta = dict(brain_ml=ml1(brain_t1),
                a_csf=ml1(seg_a == 1), a_gm=ml1(seg_a == 2), a_wm=ml1(seg_a == 3),
                g_csf=ml1(seg_g == 1), g_gm=ml1(seg_g == 2), g_wm=ml1(seg_g == 3),
                brain_ml_flair=float(brain.sum() * vox / 1000.0),
                reg_mi=mi, zooms=np.array(fl.spacing, float), secs=time.time() - t0)
    return dict(flair_n4=fln.numpy().astype(np.float32),
                t1_on_flair=t1_on_fl.numpy().astype(np.float16),
                brain=brain, seg_atropos=seg_a_fl, seg_gmm=seg_g_fl, ventricles=vent, **meta)
