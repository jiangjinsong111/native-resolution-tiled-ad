"""Support-only background floors and generalized-mean magnitude fusion."""
from dataclasses import dataclass,asdict
import numpy as np

FLOOR_QUANTILES=(0.,.25,.5,.75,.9)
LP_POWERS=(1.,1.5,2.,3.,4.)


@dataclass(frozen=True)
class FusionOptions:
    floor_mode: str = 'A'
    floor_q: float = 0.
    lp_p: float = 1.
    use_mad_scale: bool = False
    radius: int = 2
    mad_epsilon: float = 1e-6

    def __post_init__(self):
        if self.floor_mode not in ('A','B'):raise ValueError('floor_mode must be A or B')
        if self.floor_q not in FLOOR_QUANTILES:raise ValueError('Unsupported floor quantile')
        if self.lp_p not in LP_POWERS:raise ValueError('Unsupported L_p power')
        if self.radius<0 or self.mad_epsilon<=0:raise ValueError('Invalid radius or MAD epsilon')

    @property
    def needs_statistics(self):return self.floor_q>0 or self.use_mad_scale

    @property
    def is_identity(self):return self.floor_q==0 and self.lp_p==1 and not self.use_mad_scale

    def to_dict(self):return asdict(self)


def constants(statistics,options):
    if not options.needs_statistics:return 0.,1.
    if statistics is None:raise ValueError('Support calibration is required before querying')
    b=0. if options.floor_q==0 else float(statistics['quantiles'][str(options.floor_q)])
    s=max(float(statistics.get('s_r',statistics['mad_raw'])),options.mad_epsilon) if options.use_mad_scale else 1.
    return b,s


def fuse_maps(maps,options=FusionOptions(),statistics=None):
    """No query-dependent calibration. The disabled path retains old FP32 order."""
    if not maps:raise ValueError('At least one scale is required')
    weight=1./len(maps)
    if options.is_identity:
        result=maps[0]*weight
        for m in maps[1:]:result=result+m*weight
        return result
    stats=statistics or [None]*len(maps)
    if len(stats)!=len(maps):raise ValueError('One calibration record per resolution is required')
    result=None
    for m,record in zip(maps,stats):
        b,s=constants(record,options)
        excess=np.maximum(np.asarray(m,dtype=np.float32)-b,0.)/s
        term=(excess if options.lp_p==1 else np.power(excess,options.lp_p))*weight
        result=term if result is None else result+term
    return result if options.lp_p==1 else np.power(result,1./options.lp_p)


def fuse_tensors(maps,options=FusionOptions(),statistics=None):
    """Same formula on cached CUDA tensors; no fitted quantities enter here."""
    weight=1./len(maps)
    if options.is_identity:
        result=maps[0]*weight
        for m in maps[1:]:result=result+m*weight
        return result
    result=None
    for m,record in zip(maps,statistics or [None]*len(maps)):
        b,s=constants(record,options)
        excess=(m-b).clamp_min(0)/s
        term=(excess if options.lp_p==1 else excess.pow(options.lp_p))*weight
        result=term if result is None else result+term
    return result if options.lp_p==1 else result.pow(1./options.lp_p)
