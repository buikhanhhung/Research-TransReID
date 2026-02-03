# TransReID Codebase Guide

## Project Overview
TransReID is an ICCV2021 transformer-based person/vehicle re-identification (ReID) framework that achieves state-of-the-art performance. The codebase uses Vision Transformers (ViT) and DeiT backbones instead of ResNet for feature extraction and person matching.

## Architecture Overview

### Core Pipeline
1. **Data Loading** (`datasets/make_dataloader.py`): Loads person re-ID datasets (Market-1501, MSMT17, DukeMTMC, VehicleID, VeRi)
2. **Model Creation** (`model/make_model.py`): Builds transformer backbone + task-specific heads
3. **Training** (`processor/processor.py`): Mixed precision training with triplet + ID losses
4. **Inference** (`processor/processor.py`): Feature extraction and re-identification ranking

### Key Components

**Backbones** (`model/backbones/`):
- `vit_pytorch.py`: ViT-Base, ViT-Small, DeiT-Small transformers
- Pure transformer-based, patch-based feature extraction (no CNN)
- Output: [batch_size, num_tokens, hidden_dim]

**Model Head** (`model/make_model.py` - TransReIDTrainer class):
- Classification head: Linear layer for ID classification (num_classes = dataset identity count)
- Embedding bottleneck: BN layer after feature extraction
- Optional metric learning heads: Arcface, Cosface, AMSoftmax, CircleLoss

**Loss Functions** (`loss/make_loss.py`):
- ID Loss: CrossEntropyLabelSmooth (label smoothing enabled by default)
- Metric Loss: TripletLoss (margin-based)
- Combined: `ID_LOSS_WEIGHT * ID_LOSS + TRIPLET_LOSS_WEIGHT * TRI_LOSS`

### Special Modules (TransReID Innovations)

**JPM (Jigsaw Patch Mixing)** - `model/make_model.py` `shuffle_unit()`:
- Shuffles and rearranges transformer patches during training
- Improves local region learning, adds robustness
- Enabled via `MODEL.JPM = True`, controlled by `SHIFT_NUM`, `SHUFFLE_GROUP`

**SIE (Spatially-aligned Instance Embeddings)**:
- Camera/viewpoint embedding augmentation
- Enabled via `MODEL.SIE_CAMERA` and `MODEL.SIE_VIEW` flags
- Condition embeddings on camera ID and view angle to improve domain invariance

## Configuration System

Uses **YACS** hierarchical config (`config/defaults.py`):
- YAML files in `configs/` override defaults
- Command-line args override YAML: `train.py --config_file configs/Market/vit_transreid.yml KEY VALUE`
- All hyperparams frozen after merge: `cfg.freeze()` prevents accidental changes
- Key sections:
  - `MODEL`: Backbone, transformer type, stride, feature dimension
  - `DATASETS`: Dataset name, root path
  - `DATALOADER`: Sampler type (softmax, triplet), batch composition
  - `SOLVER`: Optimizer, learning rate, scheduler, epochs
  - `INPUT`: Image transforms (size, normalization, augmentation)

## Development Workflows

### Training a Model
```bash
# Using predefined configs
python train.py --config_file configs/Market/vit_transreid_stride.yml MODEL.DEVICE_ID "('0')"

# Custom config with CLI overrides
python train.py --config_file configs/transformer_base.yml \
  MODEL.STRIDE_SIZE "[12, 12]" \
  MODEL.JPM True \
  SOLVER.MAX_EPOCHS 120 \
  OUTPUT_DIR ./logs/experiment_v1
```

**Expected outputs**: Checkpoints + logs in `OUTPUT_DIR` (default `./logs/`)

### Inference/Testing
```bash
python test.py --config_file configs/Market/vit_transreid_stride.yml TEST.WEIGHT path/to/checkpoint.pth
```

Returns: Rank-1, mAP scores (different for VehicleID: 10-trial average)

### Data Loading Pipeline
- Datasets inherit from `ImageDataset` (`datasets/bases.py`)
- Each dataset class (`Market1501`, `DukeMTMCreID`, etc.) returns `(image_path, pid, camid, viewid)`
- Samplers:
  - `RandomIdentitySampler`: Triplet loss - samples K instances per identity per batch
  - `softmax`: Standard random sampling (faster but weaker metric learning)
- GPU memory constraint: Batch = `IMS_PER_BATCH` images, sampler ensures diverse PIDs

## Code Patterns & Conventions

### Model Definition Pattern
All model classes in `make_model.py` inherit `nn.Module` and implement:
- `__init__(num_classes, cfg)`: Initialize with dataset classes + config
- `forward(x, labels=None, cam_label=None, view_label=None)`: Returns (logits, features)
- `load_param(checkpoint_path)`: Load pretrained weights

### Loss Calculation Pattern
```python
# model returns multiple outputs during training
score, feat = model(img, target, cam_label=target_cam, view_label=target_view)
# loss_func handles list unpacking for multi-head architectures
loss = loss_fn(score, feat, target, target_cam)
```

### Distributed Training (DDP)
- Enable via `MODEL.DIST_TRAIN = True`
- Uses `torch.distributed.init_process_group(backend='nccl')`
- Batch size distributed across GPUs: `mini_batch_size = IMS_PER_BATCH // world_size`
- Always check `dist.get_rank() == 0` before saving checkpoints

### Transformer Stride Sizes
- `[16, 16]`: Default, 14×14 token grid for 224×224 input
- `[12, 12]`: More tokens → higher resolution but slower
- `[14, 14]`: Compromise between speed/accuracy
- Affects memory usage: Lower stride = more tokens = more GPU memory

## Critical Integration Points

**Config → DataLoader**: 
- `cfg.DATASETS.NAMES` must match key in `__factory` dict
- `cfg.SOLVER.IMS_PER_BATCH` must be divisible by `cfg.DATALOADER.NUM_INSTANCE` for triplet sampler
- Input size: `cfg.INPUT.SIZE_TRAIN = [384, 128]` (height × width for re-ID)

**Model → Checkpoint**: 
- Save: `torch.save(model.state_dict(), path)` (only weights, not optimizer)
- Load: `model.load_state_dict(torch.load(path), strict=False)` (strict=False allows backbone only loading)

**Training → Logging**:
- Logger writes to `OUTPUT_DIR` with timestamp
- Checkpoint period: `cfg.SOLVER.CHECKPOINT_PERIOD` (e.g., every 10 epochs)
- Eval period: `cfg.SOLVER.EVAL_PERIOD` (validation frequency)

## External Dependencies
- **timm**: Transformer models (ViT, DeiT), data augmentation (RandomErasing)
- **torch**: DDP, mixed-precision (amp.autocast), schedulers
- **yacs**: Config system
- **cv2**: Image preprocessing

## Debugging Tips
1. **Model not converging**: Check `SOLVER.BASE_LR` (transformer needs lower LR, e.g., 3e-4)
2. **OOM errors**: Reduce `IMS_PER_BATCH` or `STRIDE_SIZE` (fewer tokens)
3. **Shape mismatches**: Verify input `SIZE_TRAIN` matches model expectations (384×128 standard)
4. **Missing dataset classes**: Dataset class must exist in `__factory` dict before using in config
5. **Checkpoint load fails**: Use `strict=False` when loading backbone-only pretrained models
