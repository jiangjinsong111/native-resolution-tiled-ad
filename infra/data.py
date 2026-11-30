"""Dataset discovery and persistent support manifests shared by all methods."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import cv2
import numpy as np

CLASSES = {
 'MVTec':('bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'),
 'VisA':('candle','capsules','cashew','chewinggum','fryum','macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4','pipe_fryum')}
EXTENSIONS = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
ROTATIONS = (0,45,90,135,180,225,270,315)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def images(path):
    return sorted(p for p in Path(path).iterdir() if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in EXTENSIONS)


def resolve_root(dataset, path):
    root = Path(path).resolve()
    if not root.is_dir(): raise FileNotFoundError(f'{dataset} dataset root not found: {root}')
    if dataset == 'VisA' and (root/'1cls').is_dir(): root = root/'1cls'
    return root


@dataclass(frozen=True)
class TestImage:
    image: Path
    mask: Path | None
    label: int
    relative: str

    def read(self):
        image = cv2.imread(str(self.image), cv2.IMREAD_COLOR)
        if image is None: raise ValueError(f'Unreadable image: {self.image}')
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        if self.mask is None: gt = np.zeros(image.shape[:2],bool)
        else:
            gt = cv2.imread(str(self.mask),cv2.IMREAD_GRAYSCALE)
            if gt is None or gt.shape != image.shape[:2]: raise ValueError(f'Missing/shape-mismatched GT: {self.mask}')
            gt = gt > 0
        return image, gt


def test_images(root, category, dataset):
    folder = root/category/'test'
    if not folder.is_dir(): raise FileNotFoundError(f'Missing test directory: {folder}')
    rows = []
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir() or sub.name.startswith('.'): continue
        for image in images(sub):
            label = int(sub.name != 'good'); mask = None
            if label:
                suffix = '_mask.png' if dataset == 'MVTec' else '.png'
                mask = root/category/'ground_truth'/sub.name/(image.stem+suffix)
                if not mask.is_file(): raise FileNotFoundError(f'Missing GT: {mask}')
            rows.append(TestImage(image,mask,label,image.relative_to(root).as_posix()))
    if not rows: raise ValueError(f'No test images: {folder}')
    return rows


def support_manifest(root, dataset, shot, seed, categories, directory, persist=True):
    if shot < 1 or seed < 0: raise ValueError('Shots must be positive; seeds must be nonnegative')
    selections = {}
    for category in categories:
        folder = root/category/'train/good'
        if not folder.is_dir(): raise FileNotFoundError(f'Missing normal support directory: {folder}')
        candidates = images(folder)
        selected = candidates[seed*shot:(seed+1)*shot]
        if len(selected) != shot:
            raise ValueError(f'{dataset}/{category}: split {seed}, shot {shot} needs {(seed+1)*shot} normal images, found {len(candidates)}')
        selections[category] = [{'path':p.relative_to(root).as_posix(),'sha256':sha256(p)} for p in selected]
    payload = {'schema':1,'dataset':dataset,'shot':shot,'seed':seed,
               'selection':'sorted training filenames [seed*shot:(seed+1)*shot]',
               'rotations_degrees':list(ROTATIONS),'classes':selections}
    digest = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result = {**payload,'split_sha256':digest}
    path = Path(directory)/dataset/f'shot_{shot}'/f'seed_{seed}.json'
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError(f'Existing support manifest conflicts with current files: {path}. Use a separate output root.')
    elif persist: write_json(path,result)
    return path,result
