# Native-Resolution Tiled Multi-Scale Fusion

Core implementation for the manuscript *Magnitude-Preserving Native-Resolution Tiling for Fast and Accurate Few-Shot Industrial Anomaly Detection*.

The training-free detector matches patches from a global 448-pixel view and native 448 × 448 crops against normal support features. Quincunx and dense layouts cover the 896-pixel canvas. Center-prioritized ownership retains one high-resolution reference vector per support patch. The inference path projects the global foreground mask for eligible classes and feathers the tiles before raw-distance fusion. The default fusion weight is 0.50. The fixed 0.65 setting is also available. The image score is the mean of the largest 1% of fused pixel scores.

## Setup

Use Python with matching PyTorch and torchvision builds. A CUDA-capable build is recommended for inference. Install the remaining dependencies and check out the DINOv2 source used by the experiments:

```bash
python -m pip install -r requirements.txt
 git clone https://github.com/facebookresearch/dinov2.git vendor/dinov2
 git -C vendor/dinov2 checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
```

Obtain the pretrained ViT-S/14 checkpoint from the [official DINOv2 release](https://github.com/facebookresearch/dinov2#pretrained-models). The reported experiments used `dinov2_vits14_pretrain.pth` with SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Obtain any benchmark data from the [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and [VisA](https://github.com/amazon-science/spot-diff) providers.

## Run a query

```bash
python predict.py \
  --dataset MVTec --category metal_nut \
  --checkpoint weights/dinov2_vits14_pretrain.pth \
  --support path/to/normal.png --query path/to/query.png \
  --topology quincunx --output predictions/anomaly_map.npy
```

The command writes a full-resolution raw-distance map and prints the image score, tile count and encoder batch sizes. The geometry, mask, fusion and exact-metric tests use synthetic arrays and require neither images nor checkpoints:

```bash
python -m pytest -q
```

## Source and attribution

The final inference entry point is `infra/publication_model.py`. Matching and stitching are in `infra/matching.py` and `infra/native_gpu.py`. The `exact-v1` evaluator is in `infra/metrics.py` and `infra/metric_cache.py`. The supplied inference example covers the core algorithm. The manuscript describes the full benchmark protocol.

The preprocessing and foreground-mask wrapper in `vendor/anomalydino/backbones.py` is from [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) and its Apache 2.0 license is included in that directory. DINOv2 is a separate upstream dependency.
