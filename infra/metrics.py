"""All methods/datasets use this exact, tie-aware, per-class evaluator."""
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

METRICS = ('I-AUROC', 'I-AP', 'I-F1-max', 'P-AUROC', 'P-F1-max', 'PRO')
PROTOCOL = {'version': 'exact-v1', 'score_thresholds': 'all distinct scores',
            'region_connectivity': 8, 'pro_fpr_limit': 0.3,
            'pro_cutoff': 'linear interpolation', 'units': 'fraction',
            'image_score': 'mean of top floor(0.01 * H * W) full-resolution pixels'}


def top1pct_mean(array):
    a = np.asarray(array).ravel()
    if not a.size or not np.isfinite(a).all():
        raise ValueError('Anomaly map must be nonempty and finite')
    k = max(1, int(.01 * a.size))
    return float(np.partition(a, -k)[-k:].mean())


def max_f1(labels, scores):
    p, r, _ = precision_recall_curve(labels, scores)
    return float(np.max(np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r > 0)))


def pro_area(fpr, pro, limit=.3):
    """Include vertical curve segments and interpolate the exact FPR endpoint."""
    if not 0 < limit <= 1:
        raise ValueError('FPR limit must lie in (0, 1]')
    x = np.r_[0., np.asarray(fpr, dtype=np.float64)]
    y = np.r_[0., np.asarray(pro, dtype=np.float64)]
    n = np.searchsorted(x, limit, side='right')
    xx, yy = x[:n], y[:n]
    if xx[-1] < limit:
        if n == x.size:
            raise ValueError('PRO curve does not reach the requested FPR')
        yy = np.r_[yy, y[n-1] + (limit-x[n-1])/(x[n]-x[n-1])*(y[n]-y[n-1])]
        xx = np.r_[xx, limit]
    return float(np.trapezoid(yy, xx)/limit)


def evaluate_class(samples):
    """samples yields (binary image label, binary GT mask, processed score map).

    Evaluate classes separately; never pool different classes. Pixel arrays are
    sorted once for P-AUROC, P-F1-max and PRO. No histogram approximation is used.
    Undefined metrics stay null, with reasons, rather than silently becoming zero.
    """
    # Both entry paths implement this same exact-v1 protocol. The cached path
    # accelerates only repeated ground-truth work and full-score sorting.
    from .metric_cache import CachedEvaluation
    if isinstance(samples,CachedEvaluation):
        cache=samples.cache;image_labels=cache.labels;image_scores,pixel_metrics=cache.evaluate(samples.predictions)
        result=dict.fromkeys(METRICS);undefined={}
        if len(set(image_labels))==2:
            result.update({'I-AUROC':float(roc_auc_score(image_labels,image_scores)),
                           'I-AP':float(average_precision_score(image_labels,image_scores)),
                           'I-F1-max':max_f1(image_labels,image_scores)})
        else:undefined.update({k:'Test set must contain both normal and anomalous images' for k in METRICS[:3]})
        result.update(pixel_metrics)
        if not cache.positives or not cache.negatives:
            undefined.update({k:'Pixel masks must contain both foreground and background' for k in METRICS[3:]})
        return {'metrics':result,'undefined':undefined,'n_images':len(image_labels),
                'n_pixels':cache.n_pixels,'n_regions':cache.regions,'image_labels':image_labels,
                'image_scores':image_scores,'evaluator':dict(PROTOCOL)}
    scores, truth, weights, image_labels, image_scores = [], [], [], [], []
    regions = 0
    for image_label, gt, prediction in samples:
        a = np.asarray(prediction)
        g = np.asarray(gt, dtype=bool)
        if a.ndim != 2 or g.shape != a.shape or not np.isfinite(a).all():
            raise ValueError('Each mask/map pair must be finite, 2-D and shape-matched')
        if image_label not in (0, 1) or (image_label == 0 and g.any()):
            raise ValueError('Inconsistent image label and pixel mask')
        labeled, n = label(g, structure=np.ones((3, 3), dtype=int))
        sizes = np.bincount(labeled.ravel())
        inverse = np.zeros(len(sizes), np.float64)
        inverse[1:] = 1.0/sizes[1:]
        weights.append(inverse[labeled].ravel())
        scores.append(a.ravel())
        truth.append(g.ravel())
        regions += n
        image_labels.append(image_label)
        image_scores.append(top1pct_mean(a))
    if not scores:
        raise ValueError('No test samples; incomplete runs cannot produce metrics')
    result = dict.fromkeys(METRICS)
    undefined = {}
    if len(set(image_labels)) == 2:
        result.update({'I-AUROC':float(roc_auc_score(image_labels,image_scores)),
                       'I-AP':float(average_precision_score(image_labels,image_scores)),
                       'I-F1-max':max_f1(image_labels,image_scores)})
    else:
        undefined.update({k:'Test set must contain both normal and anomalous images' for k in METRICS[:3]})
    a = np.concatenate(scores)
    y = np.concatenate(truth)
    w = np.concatenate(weights)
    positives = int(y.sum()); negatives = y.size - positives
    del scores, truth, weights
    order = np.argsort(a, kind='stable')[::-1]
    sorted_scores = a[order]
    endpoints = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), a.size-1]
    del sorted_scores, a
    tp = np.cumsum(y[order], dtype=np.int64)[endpoints]
    fp = endpoints + 1 - tp
    weighted_overlap = np.cumsum(w[order], dtype=np.float64)[endpoints]
    del order, w, y, endpoints
    if positives and negatives:
        fpr = fp / negatives
        tpr = tp / positives
        result['P-AUROC'] = float(np.trapezoid(np.r_[0., tpr], np.r_[0., fpr]))
        result['P-F1-max'] = float(np.max(2.*tp/(positives+tp+fp)))
        result['PRO'] = pro_area(fpr, np.minimum(weighted_overlap/regions, 1.))
    else:
        undefined.update({k:'Pixel masks must contain both foreground and background' for k in METRICS[3:]})
    return {'metrics':result, 'undefined':undefined, 'n_images':len(image_labels),
            'n_pixels':positives+negatives, 'n_regions':int(regions),
            'image_labels':image_labels, 'image_scores':image_scores,
            'evaluator':dict(PROTOCOL)}
