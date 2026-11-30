import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, precision_recall_curve

from infra.metrics import evaluate_class, pro_area, METRICS

def test_ties_and_pro_interpolation():
    # All tied predictions trace the diagonal ROC/PRO; normalized AUPRO(.3)=.15.
    samples=[(0,np.zeros((4,4)),np.ones((4,4))),
             (1,np.eye(4),np.ones((4,4)))]
    result=evaluate_class(samples)
    assert result['metrics']['P-AUROC']==.5
    assert result['metrics']['PRO']==pytest.approx(.15)
    assert result['n_regions']==1  # diagonal foreground is one 8-connected region


def test_pro_unequal_regions_and_exact_cutoff():
    a=np.array([[1.,.9,.8,0.],[0.,0.,0.,0.],[.7,.7,.7,0.]])
    g=np.array([[1,0,0,0],[0,0,0,0],[1,1,1,0]],bool)
    samples=[(1,g,a),(0,np.zeros_like(g),np.zeros_like(a))]
    result=evaluate_class(samples)
    # Independently sweep all distinct thresholds and average component recalls.
    scores=np.concatenate([a.ravel(),np.zeros(a.size)])
    fpr=[];pro=[]
    for threshold in sorted(set(scores),reverse=True):
        pred=a>=threshold
        negatives=(int((pred & ~g).sum())+(a.size if 0>=threshold else 0))
        fpr.append(negatives/(2*a.size-g.sum()))
        pro.append((float(pred[0,0])+float(pred[2,:3].mean()))/2)
    assert result['metrics']['PRO']==pytest.approx(pro_area(fpr,pro),abs=1e-12)
    labels=np.concatenate([g.ravel(),np.zeros(a.size,bool)])
    assert result['metrics']['P-AUROC']==pytest.approx(roc_auc_score(labels,scores))


def test_invalid_and_undefined_are_explicit():
    with pytest.raises(ValueError):evaluate_class([])
    with pytest.raises(ValueError):evaluate_class([(1,np.ones((2,2)),np.ones((3,3)))])
    r=evaluate_class([(0,np.zeros((2,2)),np.zeros((2,2)))])
    assert set(r['metrics'])==set(METRICS)
    assert all(x is None for x in r['metrics'].values())
