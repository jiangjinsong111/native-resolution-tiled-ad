"""Frozen publication method: full native coverage, raw dual-alpha fusion."""
from functools import lru_cache
import math
import cv2
import numpy as np
import torch

from .data import sha256
from .detector import Detector, foreground_mask, process_map, rotate_support
from .fusion import fuse_maps
from .matching import l2_normalize
from .native_raw import NativeRawDetector, NativeOptions
from .native_gpu import TensorKNNIndex, process_maps, resize_maps, feather_weight
from .tiling import PATCH, TILE, windows, project_mask

ALPHAS = (.5, .65)
SCALES = {
    'Single_448': (448,), 'Single_672': (672,), 'Single_896': (896,),
    'Equal_672+896': (672, 896), 'Equal_448+672+896': (448, 672, 896),
}
METHODS = (*SCALES, 'Ours-Tiled-5', 'Ours-Tiled-9')
FAMILIES = {'Ours-Tiled-5': 'quincunx', 'Ours-Tiled-9': 'dense'}


def sparse_axis(length):
    if length < TILE or length % PATCH:
        raise ValueError('Native dimensions must be patch aligned and >=448')
    n = math.ceil(length / TILE)
    return (0,) if n == 1 else tuple(
        PATCH * (i * (length - TILE) // (PATCH * (n - 1))) for i in range(n))


@lru_cache(maxsize=128)
def publication_windows(shape, topology):
    if topology == 9:
        return windows(tuple(shape), 224)
    if topology not in (4, 5):
        raise ValueError('Unsupported full-coverage topology')
    yy, xx = sparse_axis(shape[0]), sparse_axis(shape[1])
    result = [(y, x, y+TILE, x+TILE) for y in yy for x in xx]
    if topology == 5:
        centers_y = [PATCH*((a+b)//(2*PATCH)) for a,b in zip(yy,yy[1:])]
        centers_x = [PATCH*((a+b)//(2*PATCH)) for a,b in zip(xx,xx[1:])]
        result += [(y,x,y+TILE,x+TILE) for y in centers_y for x in centers_x]
    return tuple(dict.fromkeys(result))


@lru_cache(maxsize=128)
def publication_owners(shape, topology):
    h,w = (int(v)//PATCH for v in shape)
    owner = np.full((h,w), -1, np.int32)
    distances = np.full((h,w), np.inf, np.float64)
    yy,xx = np.mgrid[:32,:32]
    local = (yy-15.5)**2+(xx-15.5)**2
    for i,(y,x,b,r) in enumerate(publication_windows(shape,topology)):
        region = np.s_[y//PATCH:b//PATCH,x//PATCH:r//PATCH]
        take = local < distances[region]
        distances[region][take] = local[take]
        owner[region][take] = i
    if (owner < 0).any():
        raise AssertionError('Native coverage has holes')
    owner.flags.writeable = False
    return owner


def publication_bank(features, shape, topology):
    coords = publication_windows(shape,topology)
    if len(features) != len(coords):
        raise ValueError('Missing tile features')
    h,w = (int(v)//PATCH for v in shape)
    owner = publication_owners(shape,topology)
    result = np.empty((h,w,features[0].shape[-1]),np.float32)
    for i,((y,x,b,r),feature) in enumerate(zip(coords,features)):
        region = np.s_[y//PATCH:b//PATCH,x//PATCH:r//PATCH]
        take = owner[region] == i
        result[region][take] = feature.reshape(32,32,-1)[take]
    return result.reshape(h*w,-1)


def assert_no_fallback(detector):
    if getattr(detector,'oom_retries',0):
        raise RuntimeError('Encoder OOM: no automatic batch downgrade is allowed')
    for bank in detector.banks.values():
        if bank.oom_retries or (bank.device.type == 'cuda' and bank.bank is None):
            raise RuntimeError('Matching OOM/host fallback: stop the experiment')


def transformer_gflops(grid, model):
    """Major arithmetic only, 1 MAC=2 FLOPs; no softmax/norm/elementwise estimate."""
    patches = int(grid[0])*int(grid[1])
    d = int(model.embed_dim)
    n = patches + 1 + int(model.num_register_tokens)
    # The frozen DINOv2-S/14 checkpoint uses a standard MLP with ratio four.
    if d != 384 or int(model.n_blocks) != 12 or int(model.patch_size) != 14:
        raise ValueError('Re-audit FLOPs for a different encoder')
    patch_projection = 2*patches*3*14*14*d
    blocks = int(model.n_blocks)*(24*n*d*d + 4*n*n*d)
    return (patch_projection + blocks)/1e9


def matching_gflops(valid_queries, bank):
    return 2*int(valid_queries)*len(bank.host_bank)*bank.host_bank.shape[1]/1e9


def blend_alphas(global_map, tile_maps, coords, high_shape, output_shape, alphas):
    if not alphas or any(a not in ALPHAS for a in alphas):
        raise ValueError('Only fixed alpha .50/.65 are supported')
    numerator = tile_maps.new_zeros(high_shape)
    denominator = tile_maps.new_zeros(high_shape)
    weight = feather_weight(str(tile_maps.device))
    for anomaly,(y,x,b,r) in zip(tile_maps,coords):
        numerator[y:b,x:r] += anomaly*weight
        denominator[y:b,x:r] += weight
    numerator,denominator = resize_maps(torch.stack((numerator,denominator)),output_shape)
    local = torch.where(denominator>0,numerator/denominator.clamp_min(1e-30),0.)
    coverage = denominator.clamp(0,1)
    # Preserve the original FP32 operation order for each alpha.
    return {a:(1.-a*coverage)*global_map+(a*coverage)*local for a in alphas}


class PublicationBaseline(Detector):
    """Preserved baseline numerics with auditable inference geometry."""
    def __init__(self, encoder, scales, dataset, category, query_chunk=1024, bank_chunk=32768):
        super().__init__(encoder,scales,dataset,category,query_chunk,bank_chunk)
        self.last_info = {}

    def prepare(self, paths):
        super().prepare(paths)
        assert_no_fallback(self)

    def predict(self, image):
        maps,geometries = [],[]
        encoder_flops = retrieval_flops = 0.
        for scale,wrapper in self.wrappers.items():
            tensor,grid = wrapper.prepare_image(image)
            features = wrapper.extract_features(tensor)
            mask = foreground_mask(wrapper,features,grid) if self.masking else np.ones(len(features),bool)
            patch = np.zeros(len(features),dtype=np.float64)
            valid = int(mask.sum())
            if valid:
                distance,_ = self.banks[scale].search(l2_normalize(features[mask]),1)
                patch[mask] = distance[:,0]/2.
            maps.append(process_map(patch.reshape(grid),image.shape[:2]))
            encoder_flops += transformer_gflops(grid,self.encoder.model)
            retrieval_flops += matching_gflops(valid,self.banks[scale])
            geometries.append({'resolution':scale,'grid':list(grid),'valid_queries':valid,
                               'bank_vectors':len(self.banks[scale].host_bank)})
        assert_no_fallback(self)
        self.last_info = {
            'topology_family':'none','actual_windows':0,'forward_calls':len(self.scales),
            'batch_sizes':[1]*len(self.scales),'attention_mask':False,'token_padding':False,
            'encoder_gflops':encoder_flops,'matching_gflops':retrieval_flops,
            'total_gflops':encoder_flops+retrieval_flops,'geometries':geometries,
        }
        return fuse_maps(maps)


class PublicationTiled(NativeRawDetector):
    def __init__(self, encoder, dataset, category, topology, query_chunk=1024, bank_chunk=32768):
        super().__init__(encoder,dataset,category,NativeOptions(topology=topology,alpha=.5),
                         query_chunk,bank_chunk)
        self.family = 'quincunx' if topology == 5 else 'dense'

    @torch.inference_mode()
    def encode(self, tensors, limit=None):
        # Fixed support chunks preserve old support bank bytes; queries always
        # use the complete requested batch. OOM propagates, never drops tiles.
        limit = limit or len(tensors)
        result = []
        for offset in range(0,len(tensors),limit):
            group = tensors[offset:offset+limit]
            batch = torch.stack(group).to(self.encoder.device)
            result.append(self.encoder.model.get_intermediate_layers(batch)[0])
            self.batch_sizes.append(len(group))
        return torch.cat(result)

    def prepare(self, support_paths):
        self.close()
        self.oom_retries = 0
        global_parts,high_parts,geometries = [],[],[]
        for path in support_paths:
            image = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            for view_id,view in enumerate(rotate_support(image)):
                g,grid = self.global_wrapper.prepare_image(view)
                global_parts.append(l2_normalize(self.global_wrapper.extract_features(g)))
                high,_ = self.native_wrapper.prepare_image(view)
                shape = tuple(high.shape[-2:])
                coords = publication_windows(shape,self.options.topology)
                crops = [high[:,y:b,x:r] for y,x,b,r in coords]
                features = self.encode(crops,limit=4).cpu().numpy()
                high_parts.append(publication_bank([l2_normalize(f) for f in features],
                                                    shape,self.options.topology))
                geometries.append({'support':str(path),'view':view_id,'native_shape':list(shape),
                                   'global_grid':list(grid),'actual_windows':len(coords),
                                   'hd_vectors':shape[0]//14*(shape[1]//14)})
        gbank,hbank = np.concatenate(global_parts),np.concatenate(high_parts)
        self.banks['global'] = TensorKNNIndex(gbank,self.encoder.device,self.query_chunk,self.bank_chunk)
        self.banks['tile'] = TensorKNNIndex(hbank,self.encoder.device,self.query_chunk,self.bank_chunk)
        assert_no_fallback(self)
        expected = sum(g['hd_vectors'] for g in geometries)
        if len(hbank) != expected:
            raise AssertionError('Non-redundant bank count differs from full 896')
        self.calibration = {
            'mode':'raw','amplitude_scaling':False,'background_floor':False,
            'spatial_routing':False,'early_exit':False,'frozen_before_queries':True,
            'topology_family':self.family,'actual_windows':sorted({g['actual_windows'] for g in geometries}),
            'global_bank_vectors':len(gbank),'hd_bank_vectors':len(hbank),
            'expected_full_896_vectors':expected,'geometries':geometries,
            'support_images':[{'path':str(p),'sha256':sha256(p)} for p in support_paths],
        }

    @torch.inference_mode()
    def predict_alphas(self, image, alphas=ALPHAS, reference_individual=False):
        if not self.banks:
            raise RuntimeError('Prepare support banks first')
        self.batch_sizes = []
        g,grid = self.global_wrapper.prepare_image(image)
        high,high_grid = self.native_wrapper.prepare_image(image)
        shape = tuple(high.shape[-2:])
        coords = publication_windows(shape,self.options.topology)
        crops = [high[:,y:b,x:r] for y,x,b,r in coords]
        if reference_individual:
            global_features = self.encode([g])[0]
            features = self.encode(crops,limit=1)
        elif tuple(g.shape[-2:]) == (448,448):
            encoded = self.encode([g]+crops)
            global_features,features = encoded[0],encoded[1:]
        else:
            # No token/image padding and no attention mask: two native forwards.
            global_features = self.encode([g])[0]
            features = self.encode(crops)
        mask = self.global_mask(global_features,grid)
        global_patch = self.distance_map(global_features,mask,self.banks['global'])
        global_map = process_maps(global_patch.reshape(1,*grid),image.shape[:2])[0]
        projected = project_mask(mask,grid,high_grid)
        masks = np.stack([projected[y//14:b//14,x//14:r//14] for y,x,b,r in coords])
        patches = self.distance_map(features.reshape(-1,features.shape[-1]),masks,self.banks['tile'])
        tile_maps = process_maps(patches.reshape(-1,32,32),(448,448))
        result = blend_alphas(global_map,tile_maps,coords,shape,image.shape[:2],alphas)
        assert_no_fallback(self)
        expected = ([1]* (len(coords)+1) if reference_individual else
                    [1+len(coords)] if tuple(g.shape[-2:]) == (448,448) else [1,len(coords)])
        if self.batch_sizes != expected:
            raise AssertionError(f'Unexpected encoder batching: {self.batch_sizes} != {expected}')
        encoder_flops = transformer_gflops(grid,self.encoder.model) + len(coords)*transformer_gflops((32,32),self.encoder.model)
        retrieval_flops = (matching_gflops(int(mask.sum()),self.banks['global'])+
                           matching_gflops(int(masks.sum()),self.banks['tile']))
        self.last_info = {
            'topology_family':self.family,'actual_windows':len(coords),
            'forward_calls':len(self.batch_sizes),'batch_sizes':list(self.batch_sizes),
            'attention_mask':False,'token_padding':False,'global_shape':list(g.shape[-2:]),
            'native_shape':list(shape),'native_windows':[list(c) for c in coords],
            'global_bank_vectors':len(self.banks['global'].host_bank),
            'hd_bank_vectors':len(self.banks['tile'].host_bank),
            'valid_global_queries':int(mask.sum()),'valid_tile_queries':int(masks.sum()),
            'encoder_gflops':encoder_flops,'matching_gflops':retrieval_flops,
            'total_gflops':encoder_flops+retrieval_flops,
        }
        return {a:v.cpu().numpy() for a,v in result.items()}

    def predict(self, image):
        return self.predict_alphas(image,(.5,))[.5]


def make_detector(encoder, dataset, category, method):
    if method in SCALES:
        return PublicationBaseline(encoder,SCALES[method],dataset,category)
    if method in FAMILIES:
        return PublicationTiled(encoder,dataset,category,5 if method.endswith('5') else 9)
    raise ValueError(method)
