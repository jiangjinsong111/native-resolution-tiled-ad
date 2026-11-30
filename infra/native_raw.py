"""Full-coverage raw native tiling with one batched query encoder call."""
from dataclasses import dataclass, asdict
from functools import lru_cache
import cv2
import numpy as np
import torch
from .detector import rotate_support, foreground_mask, process_map
from .data import sha256
from .matching import l2_normalize
from .calibration import SupportView, estimate_support_statistics
from .foveated import support_gate
from .tiling import windows, project_mask, PATCH, TILE
from .native_gpu import TensorKNNIndex, process_maps, stitch_maps


@lru_cache(maxsize=32)
def topology_windows(shape, topology):
    if topology in (4, 9):
        return windows(shape, 448 if topology == 4 else 224)
    if topology != 5 or tuple(shape) != (896, 896):
        raise ValueError('Quincunx five-window topology requires an 896 x 896 input')
    return ((0,0,448,448), (0,448,448,896), (448,0,896,448),
            (448,448,896,896), (224,224,672,672))


@lru_cache(maxsize=32)
def topology_owners(shape, topology):
    h, w = (n//PATCH for n in shape)
    owner = np.full((h,w), -1, np.int32)
    distance = np.full((h,w), np.inf)
    yy, xx = np.mgrid[:32,:32]
    squared = (yy-15.5)**2+(xx-15.5)**2
    for i, (y,x,b,r) in enumerate(topology_windows(shape, topology)):
        region = np.s_[y//PATCH:b//PATCH, x//PATCH:r//PATCH]
        choose = squared < distance[region]
        distance[region][choose] = squared[choose]
        owner[region][choose] = i
    if (owner < 0).any():
        raise ValueError('Topology leaves uncovered native patch coordinates')
    owner.flags.writeable = False
    return owner


def topology_bank(features, shape, topology):
    coordinates = topology_windows(shape, topology)
    if len(features) != len(coordinates):
        raise ValueError('Missing support tile features')
    h, w = (n//PATCH for n in shape)
    bank = np.empty((h,w,features[0].shape[-1]), np.float32)
    owner = topology_owners(shape, topology)
    for i, (feature, (y,x,b,r)) in enumerate(zip(features, coordinates)):
        region = np.s_[y//PATCH:b//PATCH, x//PATCH:r//PATCH]
        selected = owner[region] == i
        bank[region][selected] = feature.reshape(32,32,-1)[selected]
    return bank.reshape(h*w,-1)


@dataclass(frozen=True)
class NativeOptions:
    topology: int = 9
    alpha: float = .5
    early_exit: bool = False
    k_gate: float = 3.
    batch_limit: int = 0

    def __post_init__(self):
        if self.topology not in (4,5,9) or self.alpha not in (.5,.65,.75,1.):
            raise ValueError('Unsupported raw topology/alpha')
        if self.k_gate < 0 or self.batch_limit < 0 or (self.early_exit and self.alpha == 1):
            raise ValueError('Invalid gate/batch setting')

    def to_dict(self):
        return asdict(self)


class NativeRawDetector:
    def __init__(self, encoder, dataset, category, options=None, query_chunk=1024, bank_chunk=None):
        self.encoder, self.category = encoder, category
        self.options = options or NativeOptions()
        self.masking = dataset == 'VisA' or category in {'capsule','hazelnut','pill','screw','toothbrush'}
        self.global_wrapper, self.native_wrapper = encoder.wrapper(448), encoder.wrapper(896)
        self.wrappers = {448:self.global_wrapper}
        self.query_chunk, self.bank_chunk = query_chunk, bank_chunk
        self.banks, self.calibration, self.last_info = {}, {}, {}
        self.batch_limit = self.options.batch_limit
        self.oom_retries = 0
        self.batch_sizes = []

    @torch.inference_mode()
    def encode(self, tensors, limit=None):
        limit = limit or self.batch_limit or len(tensors)
        result, offset = [], 0
        while offset < len(tensors):
            batch = tokens = None
            count = min(limit, len(tensors)-offset)
            try:
                batch = torch.stack(tensors[offset:offset+count]).to(self.encoder.device)
                tokens = self.encoder.model.get_intermediate_layers(batch)[0]
                self.batch_sizes.append(count)
                result.append(tokens)
                offset += count
                del batch, tokens
            except torch.OutOfMemoryError:
                batch = tokens = None
                torch.cuda.empty_cache()
                if count <= 1:
                    raise
                limit = self.batch_limit = max(1,count//2)
                self.oom_retries += 1
        return torch.cat(result)

    def prepare(self, support_paths):
        self.close()
        self.batch_limit, self.oom_retries = self.options.batch_limit, 0
        global_parts, high_parts, views = [], [], []
        offset = expected = 0
        for image_id, path in enumerate(support_paths):
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            for view_id, view in enumerate(rotate_support(image)):
                g, grid = self.global_wrapper.prepare_image(view)
                feature = self.global_wrapper.extract_features(g)
                global_parts.append(l2_normalize(feature))
                if self.options.early_exit:
                    mask = foreground_mask(self.global_wrapper, feature, grid) if self.masking else np.ones(len(feature),bool)
                    views.append(SupportView(image_id,view_id,offset,offset+len(feature),grid,image.shape[:2],mask))
                offset += len(feature)
                high, _ = self.native_wrapper.prepare_image(view)
                shape = tuple(high.shape[-2:])
                expected += shape[0]//PATCH * (shape[1]//PATCH)
                crops = [high[:,y:b,x:r] for y,x,b,r in topology_windows(shape,self.options.topology)]
                # Preserve the established support encoding batch shapes (4,4,1
                # for nine tiles), so the stored 896 bank remains byte-identical.
                features = self.encode(crops, limit=4).cpu().numpy()
                high_parts.append(topology_bank([l2_normalize(f) for f in features],shape,self.options.topology))
        gbank, hbank = np.concatenate(global_parts), np.concatenate(high_parts)
        self.banks['global'] = TensorKNNIndex(gbank,self.encoder.device,self.query_chunk,self.bank_chunk)
        self.banks['tile'] = TensorKNNIndex(hbank,self.encoder.device,self.query_chunk,self.bank_chunk)
        self.calibration = {'mode':'raw', 'amplitude_scaling':False, 'frozen_before_queries':True,
                            'global_bank_vectors':len(gbank), 'hd_bank_vectors':len(hbank),
                            'expected_full_896_vectors':expected,
                            'support_images':[{'path':str(p),'sha256':sha256(p)} for p in support_paths],
                            'topology':self.options.topology, 'gate':None}
        if self.options.early_exit:
            stats = estimate_support_statistics(self.banks['global'],gbank,views,'B',2,process_map)
            self.calibration['gate'] = support_gate([v['reference_max'] for v in stats['views'] if v['scored_patches']],self.options.k_gate)

    def global_mask(self, features, grid):
        if not self.masking:
            return np.ones(grid, bool)
        return foreground_mask(self.global_wrapper,features.detach().cpu().numpy(),grid).reshape(grid)

    def distance_map(self, features, mask, bank):
        valid = torch.as_tensor(mask,device=self.encoder.device,dtype=torch.bool).reshape(-1)
        result = features.new_zeros((len(features),))
        result[valid] = bank.cosine_distance(features[valid])
        return result

    @torch.inference_mode()
    def predict(self, image):
        if not self.banks:
            raise RuntimeError('Prepare normal support banks before queries')
        self.batch_sizes = []
        g, grid = self.global_wrapper.prepare_image(image)
        global_map = None
        global_max = None
        calls = 0
        if self.options.early_exit:
            global_features = self.encode([g])[0]
            calls += 1
            mask = self.global_mask(global_features,grid)
            patch = self.distance_map(global_features,mask,self.banks['global'])
            global_map = process_maps(patch.reshape(1,*grid),image.shape[:2])[0]
            global_max = float(global_map.max())
            if global_max < self.calibration['gate']['tau_low']:
                self.last_info = {'tiles':0,'early_exit':True,'global_max':global_max,
                                  'encoder_calls':len(self.batch_sizes),'batch_sizes':self.batch_sizes.copy()}
                return global_map.cpu().numpy()
        high, high_grid = self.native_wrapper.prepare_image(image)
        shape = tuple(high.shape[-2:])
        coordinates = topology_windows(shape,self.options.topology)
        crops = [high[:,y:b,x:r] for y,x,b,r in coordinates]
        if self.options.early_exit:
            features = self.encode(crops)
            calls += 1
        elif tuple(g.shape[-2:]) == (448,448):
            encoded = self.encode([g]+crops)
            global_features, features = encoded[0], encoded[1:]
            calls = 1
            mask = self.global_mask(global_features,grid)
        else:
            # Non-square global views cannot join a square tile batch without
            # changing their pixels. Preserve their preprocessing in two calls.
            global_features, features = self.encode([g])[0], self.encode(crops)
            calls = 2
            mask = self.global_mask(global_features,grid)
        if global_map is None and self.options.alpha != 1:
            patch = self.distance_map(global_features,mask,self.banks['global'])
            global_map = process_maps(patch.reshape(1,*grid),image.shape[:2])[0]
        projected = project_mask(mask,grid,high_grid)
        masks = np.stack([projected[y//PATCH:b//PATCH,x//PATCH:r//PATCH] for y,x,b,r in coordinates])
        patches = self.distance_map(features.reshape(-1,features.shape[-1]),masks,self.banks['tile'])
        maps = process_maps(patches.reshape(-1,32,32),(448,448))
        result = stitch_maps(maps,coordinates,shape,image.shape[:2],global_map,self.options.alpha)
        self.last_info = {'tiles':len(coordinates),'early_exit':False,'global_max':global_max,
                          'encoder_calls':len(self.batch_sizes),'batch_sizes':self.batch_sizes.copy(),
                          'native_windows':coordinates}
        return result.cpu().numpy()

    @property
    def bank_bytes(self):
        return sum(b.bank_bytes for b in self.banks.values())

    @property
    def gpu_bank_bytes(self):
        return sum(b.resident_gpu_bytes for b in self.banks.values())

    def close(self):
        for b in self.banks.values():
            b.close()
        self.banks.clear()
        self.calibration = {}
