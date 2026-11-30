"""Patch-aligned native windows, deterministic centre ownership and cosine blending."""
from functools import lru_cache
import cv2
import numpy as np

PATCH = 14
TILE = 448


def native_shape(shape, short_edge=896):
    h, w = shape
    if h <= w:
        height, width = short_edge, int(short_edge*w/h)
    else:
        height, width = int(short_edge*h/w), short_edge
    return height-height%PATCH, width-width%PATCH


def axis_starts(length, stride=224, window=TILE):
    if length < window or length % PATCH or stride % PATCH or not 0 < stride <= window:
        raise ValueError('Dimensions/stride must be patch aligned and cover a full window')
    starts = list(range(0, length-window+1, stride))
    if starts[-1] != length-window:
        starts.append(length-window)
    return starts


@lru_cache(maxsize=64)
def windows(shape, stride=224):
    height, width = shape
    return tuple((y, x, y+TILE, x+TILE)
                 for y in axis_starts(height, stride) for x in axis_starts(width, stride))


@lru_cache(maxsize=64)
def center_owners(shape, stride=224):
    """Exactly one source window per high-resolution patch, deterministic on ties."""
    h, w = (v//PATCH for v in shape)
    owner = np.full((h, w), -1, np.int32)
    distance = np.full((h, w), np.inf, np.float64)
    yy, xx = np.mgrid[:TILE//PATCH, :TILE//PATCH]
    center = (TILE//PATCH-1)/2
    squared = (yy-center)**2+(xx-center)**2
    for i, (y, x, bottom, right) in enumerate(windows(shape, stride)):
        region = np.s_[y//PATCH:bottom//PATCH, x//PATCH:right//PATCH]
        closer = squared < distance[region]
        distance[region][closer] = squared[closer]
        owner[region][closer] = i
    if (owner < 0).any():
        raise AssertionError('Uncovered high-resolution patch')
    owner.flags.writeable = False
    return owner


def deduplicated_bank(tile_features, shape, stride=224):
    coords = windows(shape, stride)
    if len(tile_features) != len(coords):
        raise ValueError('One feature array is required per candidate window')
    h, w = (v//PATCH for v in shape)
    features = np.empty((h, w, tile_features[0].shape[-1]), np.float32)
    owners = center_owners(shape, stride)
    for i, ((y, x, bottom, right), feature) in enumerate(zip(coords, tile_features)):
        region = np.s_[y//PATCH:bottom//PATCH, x//PATCH:right//PATCH]
        choose = owners[region] == i
        features[region][choose] = feature.reshape(TILE//PATCH, TILE//PATCH, -1)[choose]
    return features.reshape(h*w, -1)


def project_mask(mask, source_grid, target_grid):
    source = np.asarray(mask, np.uint8).reshape(source_grid)
    return cv2.resize(source, (target_grid[1], target_grid[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


@lru_cache(maxsize=4)
def cosine_window(size=TILE, edge_fraction=.15):
    if not 0 < edge_fraction < .5:
        raise ValueError('Cosine edge must leave a positive central plateau')
    t = np.linspace(0, 1, size, dtype=np.float64)
    phase = np.minimum(t, 1-t)/edge_fraction
    weight = .5-.5*np.cos(np.pi*np.clip(phase, 0, 1))
    result = np.outer(weight, weight).astype(np.float32)
    result.flags.writeable = False
    return result


def routing_scores(global_map, high_shape, coordinates, statistic='top5'):
    aligned = cv2.resize(global_map, (high_shape[1], high_shape[0]), interpolation=cv2.INTER_LINEAR)
    result = []
    for y, x, bottom, right in coordinates:
        values = aligned[y:bottom, x:right].ravel()
        if statistic == 'max':
            score = float(values.max())
        elif statistic == 'top5':
            k = max(1, int(.05*values.size))
            score = float(np.partition(values, values.size-k)[-k:].mean())
        else:
            raise ValueError('Routing statistic must be top5 or max')
        result.append(score)
    return np.asarray(result)


def select_windows(scores, top_k):
    count = len(scores) if top_k == 'all' else min(int(top_k), len(scores))
    if count < 1:
        raise ValueError('Top-K must be positive or all')
    return np.lexsort((np.arange(len(scores)), -np.asarray(scores)))[:count].tolist()


def feather_fuse(global_map, high_shape, coordinates, tile_maps, alpha=.5, scale_ratio=1.):
    if not 0 <= alpha <= 1 or scale_ratio <= 0:
        raise ValueError('Invalid fusion constants')
    if len(coordinates) != len(tile_maps):
        raise ValueError('Coordinate/map count mismatch')
    if not coordinates:
        return global_map.copy()
    numerator = np.zeros(high_shape, np.float32)
    denominator = np.zeros(high_shape, np.float32)
    weight = cosine_window()
    for (y, x, bottom, right), anomaly in zip(coordinates, tile_maps):
        if anomaly.shape != (TILE, TILE):
            raise ValueError('Native anomaly map must be 448 x 448')
        numerator[y:bottom, x:right] += anomaly*weight
        denominator[y:bottom, x:right] += weight
    size = (global_map.shape[1], global_map.shape[0])
    numerator = cv2.resize(numerator, size, interpolation=cv2.INTER_LINEAR)
    denominator = cv2.resize(denominator, size, interpolation=cv2.INTER_LINEAR)
    coverage = np.clip(denominator, 0., 1.)
    local = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator>0)
    blend = alpha*coverage
    return (1.-blend)*global_map+blend*(local*scale_ratio)
