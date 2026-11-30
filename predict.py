"""Run the released tiled detector on a query image with normal support images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from infra.detector import Encoder
from infra.metrics import top1pct_mean
from infra.publication_model import PublicationTiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--support', type=Path, nargs='+', required=True, help='Normal reference image paths')
    parser.add_argument('--query', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Frozen DINOv2 ViT-S/14 weights')
    parser.add_argument('--dataset', choices=('MVTec', 'VisA'), required=True)
    parser.add_argument('--category', required=True, help='Category name used by the foreground policy')
    parser.add_argument('--topology', choices=('quincunx', 'dense'), default='quincunx')
    parser.add_argument('--alpha', type=float, choices=(0.50, 0.65), default=0.50)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, default=Path('predictions/anomaly_map.npy'))
    args = parser.parse_args()

    for path in (*args.support, args.query, args.checkpoint):
        if not path.is_file():
            parser.error(f'File not found: {path}')
    if torch.device(args.device).type == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA is unavailable. Use --device cpu for a local functional check.')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    query = cv2.imread(str(args.query), cv2.IMREAD_COLOR)
    if query is None:
        parser.error(f'Unreadable query image: {args.query}')
    rgb = cv2.cvtColor(query, cv2.COLOR_BGR2RGB)
    encoder = Encoder(args.checkpoint, args.device)
    topology = {'quincunx': 5, 'dense': 9}[args.topology]
    detector = PublicationTiled(encoder, args.dataset, args.category, topology)
    try:
        detector.prepare(args.support)
        anomaly_map = detector.predict_alphas(rgb, (args.alpha,))[args.alpha]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('wb') as handle:
            np.save(handle, anomaly_map, allow_pickle=False)
        print(json.dumps({'score': top1pct_mean(anomaly_map), 'map': str(args.output), **detector.last_info}, indent=2))
    finally:
        detector.close()


if __name__ == '__main__':
    main()
