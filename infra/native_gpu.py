"""GPU equivalents of the preserved raw-map operations; no learned calibration."""
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from .matching import TorchKNNIndex
from .tiling import cosine_window


@lru_cache(maxsize=64)
def linear_coordinates(source, target, device):
    # OpenCV calculates the half-pixel coordinates in double precision, then
    # stores FP32 interpolation weights. float32 coordinate arithmetic in the
    # generic CUDA resize shifts high-resolution pixels by up to ~6e-5.
    coordinate = ((np.arange(target,dtype=np.float64)+.5)*(source/target)-.5).clip(0,source-1)
    lower = np.floor(coordinate).astype(np.int64)
    upper = np.minimum(lower+1,source-1)
    fraction = (coordinate-lower).astype(np.float32)
    return (torch.tensor(lower,device=device),torch.tensor(upper,device=device),
            torch.tensor(1.-fraction,device=device),torch.tensor(fraction,device=device))


def resize_maps(maps, shape):
    h,w=map(int,shape)
    if tuple(maps.shape[-2:]) == (h,w):return maps
    x0,x1,a0,a1=linear_coordinates(maps.shape[-1],w,str(maps.device))
    y0,y1,b0,b1=linear_coordinates(maps.shape[-2],h,str(maps.device))
    horizontal=maps.index_select(-1,x0)*a0+maps.index_select(-1,x1)*a1
    return horizontal.index_select(-2,y0)*b0[:,None]+horizontal.index_select(-2,y1)*b1[:,None]


@lru_cache(maxsize=32)
def reflected_indices(length, radius, device):
    # scipy.ndimage's half-sample symmetric 'reflect', not torch.pad's reflect.
    index = torch.arange(-radius, length+radius, device=device).remainder(2*length)
    return torch.where(index < length, index, 2*length-1-index)


@lru_cache(maxsize=8)
def gaussian_kernel(device):
    x = np.arange(-16, 17, dtype=np.float64)
    weight = np.exp(-.5*(x/4.)**2)
    weight /= weight.sum()
    return torch.tensor(weight, dtype=torch.float32, device=device)


def process_maps(patches, shape):
    maps = resize_maps(patches.float(), shape)[:, None]
    kernel = gaussian_kernel(str(maps.device))
    h, w = maps.shape[-2:]
    # Keep the encoder's established TF32 setting, but do not use reduced
    # mantissa convolution for the numerical replacement of a CPU Gaussian.
    with torch.backends.cudnn.flags(allow_tf32=False):
        maps = F.conv2d(maps.index_select(2, reflected_indices(h, 16, str(maps.device))), kernel[None,None,:,None])
        maps = F.conv2d(maps.index_select(3, reflected_indices(w, 16, str(maps.device))), kernel[None,None,None,:])
    return maps[:, 0]


class TensorKNNIndex(TorchKNNIndex):
    @torch.inference_mode()
    def cosine_distance(self, features):
        query = F.normalize(features.float(), dim=-1, eps=1e-12)
        if not len(query):
            return query.new_empty((0,))
        qc, bc = min(self.query_chunk, len(query)), min(self.bank_chunk, len(self.host_bank))
        pieces, offset = [], 0
        while offset < len(query):
            try:
                q = query[offset:offset+qc]
                best = None
                for begin in range(0, len(self.host_bank), bc):
                    bank = (self.bank[begin:begin+bc] if self.bank is not None
                            else self.host_bank[begin:begin+bc].to(self.device))
                    similarity = q @ bank.T
                    local = similarity.max(dim=1).values
                    best = local if best is None else torch.maximum(best, local)
                    del similarity, bank
                pieces.append(1.-best)
                offset += len(q)
                del q, best, local
            except torch.OutOfMemoryError:
                similarity = q = best = local = bank = None
                torch.cuda.empty_cache()
                self.oom_retries += 1
                if qc > 1:
                    qc = max(1, qc//2)
                elif bc > 1:
                    bc = max(1, bc//2)
                else:
                    raise
        if self.oom_retries:
            self.query_chunk, self.bank_chunk = min(qc, self.query_chunk), min(bc, self.bank_chunk)
        return torch.cat(pieces)


@lru_cache(maxsize=8)
def feather_weight(device):
    return torch.tensor(cosine_window().copy(), device=device)


def stitch_maps(tile_maps, coordinates, high_shape, output_shape, global_map=None, alpha=.5):
    if len(tile_maps) != len(coordinates) or not 0 <= alpha <= 1:
        raise ValueError('Invalid native fusion input')
    numerator = tile_maps.new_zeros(high_shape)
    denominator = tile_maps.new_zeros(high_shape)
    weight = feather_weight(str(tile_maps.device))
    # Nine small device-side additions preserve the reference summation order.
    # Features and maps never travel to the CPU inside this loop.
    plain = tile_maps.new_zeros(high_shape) if alpha == 1 else None
    counts = tile_maps.new_zeros(high_shape) if alpha == 1 else None
    for anomaly, (y, x, bottom, right) in zip(tile_maps, coordinates):
        numerator[y:bottom, x:right] += anomaly*weight
        denominator[y:bottom, x:right] += weight
        if alpha == 1:
            plain[y:bottom, x:right] += anomaly
            counts[y:bottom, x:right] += 1
    if alpha == 1:
        # Pure-tile ablation: normalized feathering, with tile-only fallback on
        # exactly zero-weight image/seam pixels. No residual global map at edges.
        local = torch.where(denominator > 0, numerator/denominator.clamp_min(1e-30), plain/counts.clamp_min(1))
        return resize_maps(local[None], output_shape)[0]
    numerator, denominator = resize_maps(torch.stack((numerator, denominator)), output_shape)
    local = torch.where(denominator > 0, numerator/denominator.clamp_min(1e-30), 0.)
    blend = alpha*denominator.clamp(0, 1)
    if global_map is None:
        raise ValueError('A global map is required for context fusion')
    return (1.-blend)*global_map+blend*local
