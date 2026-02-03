from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from loss import make_loss
from processor import do_train
import random
import torch
import numpy as np
import os
import argparse
# from timm.scheduler import create_scheduler
from config import cfg
from datasets.make_loader_featuremap import make_dataloader_featuremap



def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )

    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    set_seed(cfg.SOLVER.SEED)

    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID
    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    # print("\n" + "="*60)
    # print("🔍 DEBUGGING LABELS")
    # print("="*60)

    # # Kiểm tra toàn bộ labels trong dataset
    # all_labels = []
    # all_cam_ids = []
    # all_view_ids = []

    # for idx in range(len(train_loader.dataset)):
    #     _, label, cam_id, view_id, _ = train_loader.dataset[idx]
    #     all_labels.append(label)
    #     all_cam_ids.append(cam_id)
    #     all_view_ids.append(view_id)

    # all_labels = torch.tensor(all_labels)
    # all_cam_ids = torch.tensor(all_cam_ids)
    # all_view_ids = torch.tensor(all_view_ids)

    # print(f"📊 Label Statistics:")
    # print(f"   Min label: {all_labels.min().item()}")
    # print(f"   Max label: {all_labels.max().item()}")
    # print(f"   Unique labels: {len(all_labels.unique())}")
    # print(f"   Total samples: {len(all_labels)}")

    # print(f"\n📊 Camera ID Statistics:")
    # print(f"   Min cam: {all_cam_ids.min().item()}")
    # print(f"   Max cam: {all_cam_ids.max().item()}")
    # print(f"   Unique cams: {len(all_cam_ids.unique())}")

    # print(f"\n📊 View ID Statistics:")
    # print(f"   Min view: {all_view_ids.min().item()}")
    # print(f"   Max view: {all_view_ids.max().item()}")
    # print(f"   Unique views: {len(all_view_ids.unique())}")

    # print(f"\n⚙️  Model Configuration:")
    # print(f"   cfg.MODEL.NUM_CLASSES: {cfg.MODEL.NUM_CLASSES}")
    # print(f"   num_classes passed to model: {num_classes}")

    # # ⚠️ CHECK MẤU CHỐT
    # if all_labels.max().item() >= cfg.MODEL.NUM_CLASSES:
    #     print(f"\n❌ ERROR: Max label ({all_labels.max().item()}) >= num_classes ({cfg.MODEL.NUM_CLASSES})")
    #     print(f"   Fix: Set cfg.MODEL.NUM_CLASSES = {all_labels.max().item() + 1}")
    # elif all_labels.min().item() < 0:
    #     print(f"\n❌ ERROR: Found negative label: {all_labels.min().item()}")
    # else:
    #     print(f"\n✅ Labels are valid!")

    # print("="*60 + "\n")
    #make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num = view_num)

    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)

    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)

    scheduler = create_scheduler(cfg, optimizer)
    # ------------------------------------------------------
    #  RESUME TRAINING FROM CHECKPOINT
    # ------------------------------------------------------
    start_epoch = 0
    
    if cfg.MODEL.RESUME_PATH != '':  # Nếu có chỉ định đường dẫn checkpoint để resume

        checkpoint = torch.load(cfg.MODEL.RESUME_PATH, map_location="cuda")

        device = torch.device("cuda")

        # 1️⃣ Load model weights
        if cfg.MODEL.DIST_TRAIN:
            # Nếu dùng DDP
            model.module.load_state_dict(checkpoint['model'], strict=True)
        else:
            model.load_state_dict(checkpoint['model'], strict=True)

        # Move model sang GPU (nếu chưa)
        model.to(device)

        # 2️⃣ Load optimizer
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            # ---- MOVE ALL OPTIMIZER STATES TO GPU ----
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)

        # 3️⃣ Load scheduler
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])

        # 4️⃣ Load center criterion (nếu có)
        if 'center_criterion' in checkpoint and optimizer_center is not None:
            center_criterion.load_state_dict(checkpoint['center_criterion'])
            center_criterion.to(device)

        # 5️⃣ Set start epoch
        start_epoch = checkpoint.get('epoch', 0) + 1

        print("=> Resume from epoch:", start_epoch)
    do_train(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,
        loss_func,
        num_query, args.local_rank, start_epoch
    )
