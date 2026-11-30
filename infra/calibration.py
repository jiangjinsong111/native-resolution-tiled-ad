"""Calibration accepts normal support features only, never query images/labels."""
from dataclasses import dataclass
import numpy as np
import torch
import cv2
from .fusion import FLOOR_QUANTILES


@dataclass(frozen=True)
class SupportView:
    image_id: int
    view_id: int
    start: int
    stop: int
    grid: tuple
    shape: tuple
    mask: np.ndarray


def exclusion_filter(view,views,mode,radius,query_indices,device):
    """Multi-shot uses other images exclusively; one-shot B keeps distant self patches."""
    n_images=len({v.image_id for v in views})
    if n_images>=2:
        exclude=[(v.start,v.stop) for v in views if v.image_id==view.image_id]
    elif mode=='A':exclude=[(view.start,view.stop)]
    else:exclude=[]
    neighbours=None
    if n_images==1 and mode=='B':
        q=np.asarray(query_indices,dtype=np.int64);h,w=view.grid
        dy,dx=np.meshgrid(np.arange(-radius,radius+1),np.arange(-radius,radius+1),indexing='ij')
        yy=q[:,None]//w+dy.ravel();xx=q[:,None]%w+dx.ravel()
        valid=(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
        indices=np.where(valid,view.start+yy*w+xx,-1)
        neighbours=torch.as_tensor(indices,device=device)
    def apply(scores,query_offset,bank_offset):
        for begin,end in exclude:
            left=max(begin-bank_offset,0);right=min(end-bank_offset,scores.shape[1])
            if left<right:scores[:,left:right]=-torch.inf
        if neighbours is not None:
            selected=neighbours[query_offset:query_offset+len(scores)]
            local=selected-bank_offset
            valid=(selected>=0)&(local>=0)&(local<scores.shape[1])
            rows=torch.arange(len(scores),device=scores.device)[:,None].expand_as(local)
            scores[rows[valid],local[valid]]=-torch.inf
    return apply


def estimate_support_statistics(index,bank,views,mode,radius,postprocess):
    """Use the exact same resize/sigma=4 operation as the query path."""
    distributions=[];nonzero=0;patch_count=0;per_view=[]
    for view in views:
        selected=np.flatnonzero(view.mask)
        patch=np.zeros(view.stop-view.start,dtype=np.float64)
        if selected.size:
            filter_scores=exclusion_filter(view,views,mode,radius,selected,index.device)
            distance,_=index.search(bank[view.start:view.stop][selected],1,score_filter=filter_scores)
            if not np.isfinite(distance).all():raise ValueError('No admissible support neighbour after exclusion')
            patch[selected]=distance[:,0]/2.
        aligned=postprocess(patch.reshape(view.grid),view.shape)
        if mode=='B':
            valid=cv2.resize(view.mask.reshape(view.grid).astype(np.uint8),
                             (view.shape[1],view.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
            distributions.append(aligned[valid])
        else:distributions.append(aligned.ravel())
        count=int(np.count_nonzero(patch>0));nonzero+=count;patch_count+=patch.size
        per_view.append({'image_id':view.image_id,'view_id':view.view_id,
                         'scored_patches':int(selected.size),'positive_distances':count,
                         'reference_max':float(aligned.max())})
    values=np.concatenate(distributions)
    if not values.size:raise ValueError('No valid foreground support pixels for calibration')
    q=np.quantile(values,[.25,.5,.75,.9],method='linear')
    median=float(q[1]);mad=float(np.median(np.abs(values-median)))
    return {'mode':mode,'radius':radius,'source':'normal support images only',
            'multi_shot_rule':'other support images exclusively',
            'quantiles':{'0.0':0.,**{str(x):float(y) for x,y in zip(FLOOR_QUANTILES[1:],q)}},
            'median':median,'m_r':median,'mad_raw':mad,'s_r':(1.4826 if mode=='B' else 1.)*mad,
            'mad_definition':('1.4826 * MAD on valid foreground' if mode=='B' else 'unscaled MAD on all support pixels'),
            'distribution':('valid foreground of aligned sigma=4-smoothed support maps' if mode=='B'
                            else 'all aligned sigma=4-smoothed support pixels, including mask zeros'),
            'n_values':int(values.size),'n_patches':patch_count,'positive_patch_distances':nonzero,
            'zero_fraction':float(np.mean(values==0)),'all_zero_degenerate':bool(not nonzero),
            'views':per_view}
