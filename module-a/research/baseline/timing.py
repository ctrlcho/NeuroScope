import os
RESEARCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import ants, time, numpy as np
R=RESEARCH + '/data/Task04_Hippocampus'
def load(i):
    im = ants.image_read(f'{R}/imagesTr/hippocampus_{i:03d}.nii.gz'); lb = ants.image_read(f'{R}/labelsTr/hippocampus_{i:03d}.nii.gz')
    a = im.numpy(); lo, hi = np.percentile(a, [1, 99]); im = ants.from_numpy(np.clip((a-lo)/(hi-lo),0,1).astype('float32'), origin=im.origin, spacing=im.spacing, direction=im.direction)
    return im, lb
fi, fl = load(3); mi, ml = load(7)
for tt in ['Affine','SyN','SyNRA','antsRegistrationSyNQuick[s]']:
    t=time.time(); r = ants.registration(fixed=fi, moving=mi, type_of_transform=tt)
    w = ants.apply_transforms(fixed=fi, moving=ml, transformlist=r['fwdtransforms'], interpolator='genericLabel')
    a=w.numpy(); b=fl.numpy()
    d=[2*((a==k)&(b==k)).sum()/((a==k).sum()+(b==k).sum()) for k in (1,2)]
    print(tt, f'{time.time()-t:.1f}s', 'dice ant/post', np.round(d,3))
