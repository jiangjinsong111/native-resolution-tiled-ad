"""Frozen AnomalyDINO-S/14 with the preserved preprocessing and support views."""
from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np
import torch
from torchvision import transforms
from scipy.ndimage import gaussian_filter
from .data import ROTATIONS, sha256
from .matching import TorchKNNIndex,l2_normalize
from .fusion import FusionOptions,fuse_maps
from .calibration import SupportView,estimate_support_statistics

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('archived_backbones',ROOT/'vendor/anomalydino/backbones.py')
archived_backbones = importlib.util.module_from_spec(spec);spec.loader.exec_module(archived_backbones)


def rotate_support(image):
    center = tuple(np.array(image.shape[1::-1])/2)
    for angle in ROTATIONS:
        yield cv2.warpAffine(image,cv2.getRotationMatrix2D(center,angle,1.),image.shape[1::-1],
                             flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)


def process_map(patch, shape):
    # Match legacy fuse_eval: load as FP32, resize, sigma=4, retain raw distances.
    m = cv2.resize(np.asarray(patch,dtype=np.float32),(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(m,sigma=4).astype(np.float32)


def foreground_mask(wrapper, features, grid):
    # The archived randomized PCA uses NumPy's global RNG. Isolate it so warmup,
    # method order and resuming a run cannot change a test image's prediction.
    state = np.random.get_state()
    try:
        np.random.seed(0)
        return wrapper.compute_background_mask(features,grid,threshold=10,masking_type=True)
    finally:
        np.random.set_state(state)


class Encoder:
    def __init__(self,checkpoint,device='cuda:0'):
        self.device = torch.device(device)
        if self.device.type == 'cuda': torch.cuda.set_device(self.device)
        sys.path.insert(0,str(ROOT/'vendor/dinov2'))
        from dinov2.hub.backbones import dinov2_vits14
        self.model = dinov2_vits14(pretrained=False)
        self.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        self.model.eval().to(self.device)
        self.checkpoint_sha256 = sha256(checkpoint)

    def wrapper(self,resolution):
        wrapper = object.__new__(archived_backbones.DINOv2Wrapper)
        wrapper.model = self.model
        wrapper.device = self.device
        wrapper.half_precision = False
        wrapper.smaller_edge_size = resolution
        wrapper.transform = transforms.Compose([
            transforms.Resize(resolution,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))])
        return wrapper


class Detector:
    def __init__(self,encoder,scales,dataset,category,query_chunk=2048,bank_chunk=None,fusion=None):
        self.encoder = encoder; self.scales = tuple(scales)
        self.wrappers = {s:encoder.wrapper(s) for s in scales}
        self.masking = dataset == 'VisA' or category in {'capsule','hazelnut','pill','screw','toothbrush'}
        self.category = category
        self.banks = {}
        self.query_chunk,self.bank_chunk = query_chunk,bank_chunk
        self.fusion=fusion or FusionOptions()
        self.support_statistics={}
        self.support_views={}
        self.support_paths=[]

    def prepare(self,support_paths,calibration_modes=None):
        self.close()
        modes=tuple(calibration_modes or ([self.fusion.floor_mode] if self.fusion.needs_statistics else []))
        self.support_paths=[{'path':str(p),'sha256':sha256(p)} for p in support_paths]
        for scale,wrapper in self.wrappers.items():
            features = [];views=[];offset=0
            for image_id,path in enumerate(support_paths):
                image = cv2.imread(str(path),cv2.IMREAD_COLOR)
                if image is None: raise ValueError(f'Unreadable support image: {path}')
                image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                for view_id,view in enumerate(rotate_support(image)):
                    tensor,grid = wrapper.prepare_image(view)
                    f=wrapper.extract_features(tensor);features.append(f)
                    if modes:
                        mask=foreground_mask(wrapper,f,grid) if self.masking else np.ones(len(f),bool)
                        views.append(SupportView(image_id,view_id,offset,offset+len(f),grid,image.shape[:2],mask))
                    offset+=len(f)
            bank = l2_normalize(np.concatenate(features).astype(np.float32))
            self.banks[scale] = TorchKNNIndex(bank,self.encoder.device,self.query_chunk,self.bank_chunk)
            self.support_views[scale]=views
            self.support_statistics[scale]={}
            for mode in modes:
                chunks=(self.banks[scale].query_chunk,self.banks[scale].bank_chunk)
                self.support_statistics[scale][mode]=estimate_support_statistics(
                    self.banks[scale],bank,views,mode,self.fusion.radius,process_map)
                self.banks[scale].query_chunk,self.banks[scale].bank_chunk=chunks

    def predict(self,image,return_patches=False,return_scales=False):
        if len(self.banks) != len(self.scales): raise RuntimeError('Support bank not prepared')
        maps,patches = [],{}
        for scale,wrapper in self.wrappers.items():
            tensor,grid = wrapper.prepare_image(image)
            features = wrapper.extract_features(tensor)
            mask = (foreground_mask(wrapper,features,grid)
                    if self.masking else np.ones(len(features),bool))
            patch = np.zeros(len(features),dtype=np.float64)
            if mask.any():
                distance,_ = self.banks[scale].search(l2_normalize(features[mask]),1)
                patch[mask] = distance[:,0]/2.
            patch = patch.reshape(grid)
            patches[scale] = patch
            maps.append(process_map(patch,image.shape[:2]))
        statistics=[self.support_statistics[s].get(self.fusion.floor_mode) for s in self.scales]
        fused=fuse_maps(maps,self.fusion,statistics)
        if return_scales:return fused,patches,dict(zip(self.scales,maps))
        return (fused,patches) if return_patches else fused

    @property
    def bank_bytes(self): return sum(x.bank_bytes for x in self.banks.values())

    @property
    def gpu_bank_bytes(self): return sum(x.resident_gpu_bytes for x in self.banks.values())

    def close(self):
        for bank in self.banks.values(): bank.close()
        self.banks.clear()
        self.support_statistics.clear()
        self.support_views.clear()
