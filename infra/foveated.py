"""Frozen global 448 + selected native 448 tiles from the 896 input plane."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
import torch
from .data import sha256
from .detector import rotate_support, foreground_mask, process_map
from .matching import TorchKNNIndex, l2_normalize
from .calibration import SupportView, exclusion_filter, estimate_support_statistics
from .tiling import (PATCH, TILE, windows, deduplicated_bank, project_mask,
                     routing_scores, select_windows, feather_fuse, native_shape)


@dataclass(frozen=True)
class FoveatedOptions:
    stride: int = 224
    top_k: str = '2'
    routing: str = 'fixed'
    route_score: str = 'top5'
    calibration: str = 'scale-align'
    alpha: float = .5
    k_gate: float = 3.
    radius: int = 2
    eps: float = 1e-6
    tile_batch_size: int = 4

    def __post_init__(self):
        if self.stride not in (224, 448) or str(self.top_k) not in ('1', '2', '3', '4', 'all'):
            raise ValueError('Invalid stride/Top-K')
        if self.routing not in ('fixed', 'adaptive') or self.route_score not in ('top5', 'max'):
            raise ValueError('Invalid routing configuration')
        if self.calibration not in ('raw', 'scale-align') or self.alpha not in (.5, .65, .75):
            raise ValueError('Invalid calibration/alpha')
        if self.k_gate < 0 or self.radius < 0 or self.eps <= 0 or self.tile_batch_size < 1:
            raise ValueError('Invalid support-only constants')

    def to_dict(self):
        return asdict(self)


def foreground_statistics(distributions, eps=1e-6):
    values = np.concatenate(distributions)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('No finite valid foreground support distances')
    median = float(np.median(values))
    mad = float(np.median(np.abs(values-median)))
    return {'m_r': median, 'mad_raw': mad, 's_r_raw': 1.4826*mad,
            's_r': max(1.4826*mad, eps), 'eps': eps, 'mad_clamped': 1.4826*mad < eps,
            'n_foreground_pixels': int(values.size), 'positive_pixels': int(np.count_nonzero(values>0)),
            'source': 'normal support only; projected valid foreground pixels',
            'definition': 's_r=max(1.4826*median(abs(D-median(D))),eps)'}


def support_gate(scores, k_gate=3.):
    scores = np.asarray(scores, dtype=np.float64)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError('No valid normal support scores for the gate')
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores-median)))
    return {'tau_low': median+k_gate*1.4826*mad, 'median': median,
            'mad_raw': mad, 's_score': 1.4826*mad, 'k_gate': k_gate,
            'support_scores': scores.tolist(),
            'score_definition': 'maximum of the aligned smoothed global reference map, also used for query gating',
            'source': 'normal support rotation views; Mode B spatial exclusion'}


class FoveatedDetector:
    def __init__(self, encoder, dataset, category, options=None, query_chunk=2048, bank_chunk=None):
        self.encoder = encoder
        self.options = options or FoveatedOptions()
        self.category = category
        self.masking = dataset == 'VisA' or category in {'capsule', 'hazelnut', 'pill', 'screw', 'toothbrush'}
        self.global_wrapper = encoder.wrapper(448)
        self.native_wrapper = encoder.wrapper(896)  # Preprocessing only: never encode a full 896 image.
        self.wrappers = {448: self.global_wrapper}
        self.query_chunk, self.bank_chunk = query_chunk, bank_chunk
        self.banks = {}
        self.calibration = {}
        self.last_info = {}
        self.effective_tile_batch_size = self.options.tile_batch_size
        self.tile_oom_retries = 0

    @torch.inference_mode()
    def tile_features(self, tensor, coordinates):
        result = []
        index = 0
        while index < len(coordinates):
            count = min(self.effective_tile_batch_size, len(coordinates)-index)
            batch = None
            try:
                crops = [tensor[:, y:bottom, x:right] for y, x, bottom, right in coordinates[index:index+count]]
                if any(tuple(c.shape[-2:]) != (TILE, TILE) for c in crops):
                    raise AssertionError('Native tile bounds are invalid')
                batch = torch.stack(crops).to(self.encoder.device)
                tokens = self.encoder.model.get_intermediate_layers(batch)[0]
                result.extend(tokens.cpu().numpy())
                index += count
                del batch, tokens
            except torch.OutOfMemoryError:
                if batch is not None:
                    del batch
                if count == 1:
                    raise
                self.effective_tile_batch_size = max(1, count//2)
                self.tile_oom_retries += 1
                torch.cuda.empty_cache()
        return result

    def prepare(self, support_paths):
        self.close()
        self.effective_tile_batch_size = self.options.tile_batch_size
        self.tile_oom_retries = 0
        self.support_paths = [{'path': str(p), 'sha256': sha256(p)} for p in support_paths]
        globals_, high_banks, global_views, high_views, reference_tiles = [], [], [], [], []
        global_offset = high_offset = 0
        for image_id, path in enumerate(support_paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Unreadable normal support image: {path}')
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for view_id, view_image in enumerate(rotate_support(image)):
                global_tensor, global_grid = self.global_wrapper.prepare_image(view_image)
                global_features = self.global_wrapper.extract_features(global_tensor)
                mask = (foreground_mask(self.global_wrapper, global_features, global_grid)
                        if self.masking else np.ones(len(global_features), bool))
                normalized_global = l2_normalize(global_features)
                globals_.append(normalized_global)
                global_views.append(SupportView(image_id, view_id, global_offset,
                                                global_offset+len(global_features), global_grid, image.shape[:2], mask))
                global_offset += len(global_features)
                high_tensor, high_grid = self.native_wrapper.prepare_image(view_image)
                shape = tuple(high_tensor.shape[-2:])
                coords = windows(shape, self.options.stride)
                tile_features = [l2_normalize(f) for f in self.tile_features(high_tensor, coords)]
                bank = deduplicated_bank(tile_features, shape, self.options.stride)
                if len(bank) != high_grid[0]*high_grid[1]:
                    raise AssertionError('High-resolution bank contains redundant or missing coordinates')
                high_banks.append(bank)
                projected = project_mask(mask, global_grid, high_grid)
                support_view = SupportView(image_id, view_id, high_offset, high_offset+len(bank),
                                           high_grid, image.shape[:2], projected.ravel())
                high_views.append(support_view)
                reference_tiles.append((support_view, coords, tile_features, projected))
                high_offset += len(bank)
        global_bank = np.concatenate(globals_)
        high_bank = np.concatenate(high_banks)
        self.banks['global'] = TorchKNNIndex(global_bank, self.encoder.device, self.query_chunk, self.bank_chunk)
        self.banks['tile'] = TorchKNNIndex(high_bank, self.encoder.device, self.query_chunk, self.bank_chunk)
        common = {'protocol': 'foreground-ModeB-native-tiles-v1', 'support_images': self.support_paths,
                  'frozen_before_queries': True, 'global_bank_vectors': len(global_bank),
                  'hd_bank_vectors': len(high_bank),
                  'expected_full_896_vectors': sum(v.grid[0]*v.grid[1] for v in high_views),
                  'support_views': len(high_views), 'stride': self.options.stride,
                  'mask_source': 'global 448 only; nearest-neighbour projection to the native patch grid'}
        if self.options.calibration == 'raw' and self.options.routing == 'fixed':
            self.calibration = {**common, 'statistics_requested': False, 'scale_ratio': 1.}
            return
        global_index = self.banks['global']
        chunks = global_index.query_chunk, global_index.bank_chunk
        global_stats = estimate_support_statistics(global_index, global_bank, global_views, 'B', self.options.radius, process_map)
        global_index.query_chunk, global_index.bank_chunk = chunks
        global_stats['s_r_raw'] = global_stats['s_r']
        global_stats['s_r'] = max(global_stats['s_r'], self.options.eps)
        global_stats['mad_clamped'] = global_stats['s_r_raw'] < self.options.eps
        global_stats['eps'] = self.options.eps
        tile_index = self.banks['tile']
        chunks = tile_index.query_chunk, tile_index.bank_chunk
        distributions = []
        for view, coordinates, features, projected in reference_tiles:
            for (y, x, bottom, right), feature in zip(coordinates, features):
                mask = projected[y//PATCH:bottom//PATCH, x//PATCH:right//PATCH]
                selected = np.flatnonzero(mask)
                patch = np.zeros(TILE//PATCH*TILE//PATCH, np.float64)
                if selected.size:
                    yy, xx = np.unravel_index(selected, mask.shape)
                    global_indices = (yy+y//PATCH)*view.grid[1]+xx+x//PATCH
                    exclude = exclusion_filter(view, high_views, 'B', self.options.radius, global_indices, tile_index.device)
                    distance, _ = tile_index.search(feature[selected], 1, score_filter=exclude)
                    if not np.isfinite(distance).all():
                        raise ValueError('No eligible normal neighbour for tile calibration')
                    patch[selected] = distance[:, 0]/2.
                aligned = process_map(patch.reshape(TILE//PATCH, TILE//PATCH), (TILE, TILE))
                valid = project_mask(mask, mask.shape, (TILE, TILE))
                distributions.append(aligned[valid])
        tile_index.query_chunk, tile_index.bank_chunk = chunks
        tile_stats = foreground_statistics(distributions, self.options.eps)
        if not tile_stats['positive_pixels'] or global_stats['all_zero_degenerate']:
            raise ValueError('All-zero normal reference distances')
        scores = [v['reference_max'] for v in global_stats['views'] if v['scored_patches']]
        self.calibration = {**common, 'statistics_requested': True, 'global': global_stats, 'tile': tile_stats,
                            'scale_ratio': global_stats['s_r']/tile_stats['s_r'],
                            'gate': support_gate(scores, self.options.k_gate),
                            'tile_statistics_population': 'all normal tile-query foreground pixels; overlap affects sampling, never bank size',
                            'smoothing': 'global: sigma=4 at original image size; tile: sigma=4 on its native 448 grid',
                            'mask_source': 'global 448 only; nearest-neighbour projection to the native patch grid'}

    def predict(self, image):
        if not self.calibration:
            raise RuntimeError('Normal support calibration must be frozen before inference')
        tensor, grid = self.global_wrapper.prepare_image(image)
        features = self.global_wrapper.extract_features(tensor)
        mask = (foreground_mask(self.global_wrapper, features, grid)
                if self.masking else np.ones(len(features), bool))
        patch = np.zeros(len(features), np.float64)
        if mask.any():
            distance, _ = self.banks['global'].search(l2_normalize(features[mask]), 1)
            patch[mask] = distance[:, 0]/2.
        global_map = process_map(patch.reshape(grid), image.shape[:2])
        shape = native_shape(image.shape[:2])
        candidates = windows(shape, self.options.stride)
        maximum = float(global_map.max())
        early_exit = self.options.routing == 'adaptive' and maximum < self.calibration['gate']['tau_low']
        if early_exit:
            self.last_info = {'tiles': 0, 'candidate_tiles': len(candidates), 'early_exit': True,
                              'global_max': maximum, 'selected_indices': [], 'selected_coordinates': []}
            return global_map
        high_tensor, high_grid = self.native_wrapper.prepare_image(image)
        if tuple(high_tensor.shape[-2:]) != shape:
            raise AssertionError('Routing shape differs from native preprocessing')
        if self.options.top_k == 'all':
            selected = list(range(len(candidates)))
        else:
            scores = routing_scores(global_map, shape, candidates, self.options.route_score)
            selected = select_windows(scores, self.options.top_k)
        coordinates = [candidates[i] for i in selected]
        projected = project_mask(mask, grid, high_grid)
        tiles = []
        for (y, x, bottom, right), feature in zip(coordinates, self.tile_features(high_tensor, coordinates)):
            valid = projected[y//PATCH:bottom//PATCH, x//PATCH:right//PATCH].ravel()
            patch = np.zeros(len(feature), np.float64)
            if valid.any():
                distance, _ = self.banks['tile'].search(l2_normalize(feature[valid]), 1)
                patch[valid] = distance[:, 0]/2.
            tiles.append(process_map(patch.reshape(TILE//PATCH, TILE//PATCH), (TILE, TILE)))
        ratio = self.calibration['scale_ratio'] if self.options.calibration == 'scale-align' else 1.
        result = feather_fuse(global_map, shape, coordinates, tiles, self.options.alpha, ratio)
        self.last_info = {'tiles': len(selected), 'candidate_tiles': len(candidates), 'early_exit': False,
                          'global_max': maximum, 'selected_indices': selected, 'selected_coordinates': coordinates}
        return result

    @property
    def bank_bytes(self):
        return sum(index.bank_bytes for index in self.banks.values())

    @property
    def gpu_bank_bytes(self):
        return sum(index.resident_gpu_bytes for index in self.banks.values())

    def close(self):
        for index in self.banks.values():
            index.close()
        self.banks.clear()
        self.calibration = {}
