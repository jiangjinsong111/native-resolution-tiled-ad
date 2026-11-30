"""Exact CUDA sorting backend for the shared evaluator; no histogram bins."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.ndimage import label


@dataclass
class CachedEvaluation:
    cache: object
    predictions: object


class ExactMetricCache:
    """Ground truth is cached only inside evaluation, never exposed to calibration."""
    def __init__(self,labels,masks,device='cuda:0'):
        self.labels=list(map(int,labels));self.shapes=[];self.offsets=[0]
        truth=[];weights=[];self.regions=0
        if len(labels)!=len(masks):raise ValueError('Mismatched labels and masks')
        for image_label,mask in zip(labels,masks):
            g=np.asarray(mask,dtype=bool)
            if g.ndim!=2 or image_label not in (0,1) or (image_label==0 and g.any()):raise ValueError('Invalid evaluation labels')
            connected,n=label(g,structure=np.ones((3,3),int))
            sizes=np.bincount(connected.ravel());inverse=np.zeros(len(sizes),np.float64)
            inverse[1:]=1./sizes[1:]
            truth.append(g.ravel());weights.append(inverse[connected].ravel());self.regions+=n
            self.shapes.append(g.shape);self.offsets.append(self.offsets[-1]+g.size)
        self.device=torch.device(device)
        self.truth=torch.as_tensor(np.concatenate(truth),device=self.device)
        self.weights=torch.as_tensor(np.concatenate(weights),device=self.device)
        self.positives=int(self.truth.sum().item());self.n_pixels=self.truth.numel()
        self.negatives=self.n_pixels-self.positives

    def input(self,predictions):return CachedEvaluation(self,predictions)

    def image_scores(self,predictions):
        from .metrics import top1pct_mean
        # Retain the existing NumPy partition/FP32 mean, including its exact
        # rounding and tied image scores; GPU top-k reductions are not substituted.
        a=predictions.detach().cpu().numpy() if torch.is_tensor(predictions) else np.asarray(predictions)
        if a.ndim!=1 or len(a)!=self.n_pixels:raise ValueError('Cached map length mismatch')
        pieces=[a[self.offsets[i]:self.offsets[i+1]] for i in range(len(self.labels))]
        with ThreadPoolExecutor(max_workers=min(8,len(pieces))) as pool:
            return list(pool.map(top1pct_mean,pieces))

    def evaluate(self,predictions):
        host=predictions.detach().cpu().numpy() if torch.is_tensor(predictions) else np.asarray(predictions)
        # Independent per-image NumPy partitions overlap exact GPU pixel sorting.
        # Ordered map preserves the reference image-score rounding and sample order.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=pool.submit(self.image_scores,host)
            pixels=self.pixel_metrics(predictions)
            return pending.result(),pixels

    @torch.inference_mode()
    def pixel_metrics(self,predictions):
        a=torch.as_tensor(predictions,device=self.device)
        if a.ndim!=1 or a.numel()!=self.n_pixels:raise ValueError('Cached prediction length mismatch')
        if not self.positives or not self.negatives:return dict.fromkeys(['P-AUROC','P-F1-max','PRO'])
        # Sort every score exactly. Threshold groups containing no positives are
        # horizontal ROC/PRO segments and cannot improve F1. Retain BOTH ends of
        # every positive-containing tied group, so deleting those redundant
        # horizontal interior points preserves all three metrics exactly.
        ascending,order=torch.sort(a,stable=True)
        descending=ascending.flip(0);order=order.flip(0)
        positive_positions=torch.nonzero(self.truth[order]).flatten()
        positive_scores=descending[positive_positions]
        positive_weights=self.weights[order[positive_positions]]
        del descending,order,positive_positions
        ends=torch.cat((torch.nonzero(positive_scores[1:]!=positive_scores[:-1]).flatten(),
                        torch.tensor([len(positive_scores)-1],device=self.device)))
        thresholds=positive_scores[ends]
        tp_after=ends+1;tp_before=torch.cat((torch.zeros(1,device=self.device,dtype=torch.int64),tp_after[:-1]))
        count_gt=len(a)-torch.searchsorted(ascending,thresholds,right=True)
        count_ge=len(a)-torch.searchsorted(ascending,thresholds,right=False)
        fp_before=count_gt-tp_before;fp_after=count_ge-tp_after
        overlap_after=torch.cumsum(positive_weights,dim=0,dtype=torch.float64)[ends]
        overlap_before=torch.cat((torch.zeros(1,device=self.device,dtype=torch.float64),overlap_after[:-1]))
        fp=torch.stack((fp_before,fp_after),dim=1).flatten()
        tp=torch.stack((tp_before,tp_after),dim=1).flatten()
        overlap=torch.stack((overlap_before,overlap_after),dim=1).flatten()
        del ascending,positive_scores,positive_weights,thresholds,ends,count_gt,count_ge
        fpr=fp.to(torch.float64)/self.negatives;tpr=tp.to(torch.float64)/self.positives
        zero=torch.zeros(1,dtype=torch.float64,device=self.device)
        one=torch.ones(1,dtype=torch.float64,device=self.device)
        x=torch.cat((zero,fpr,one));y=torch.cat((zero,tpr,one))
        auc=torch.trapezoid(y,x).item()
        f1=(2.*tp_after.to(torch.float64)/(self.positives+tp_after+fp_after)).max().item()
        overlaps=(overlap/self.regions).clamp_max(1.)
        pro=torch.cat((zero,overlaps,overlaps[-1:]))
        n=int(torch.searchsorted(x,torch.tensor(.3,dtype=torch.float64,device=self.device),right=True).item())
        xx=x[:n];yy=pro[:n]
        if xx[-1].item()<.3:
            endpoint=pro[n-1]+(.3-x[n-1])/(x[n]-x[n-1])*(pro[n]-pro[n-1])
            xx=torch.cat((xx,torch.tensor([.3],device=self.device,dtype=torch.float64)))
            yy=torch.cat((yy,endpoint.reshape(1)))
        pro_value=(torch.trapezoid(yy,xx)/.3).item()
        return {'P-AUROC':auc,'P-F1-max':f1,'PRO':pro_value}
