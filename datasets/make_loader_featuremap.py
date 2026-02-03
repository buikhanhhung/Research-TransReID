import torch
import numpy as np
from torch.utils.data import DataLoader, Sampler
from collections import defaultdict, Counter
from .featuremap_dataset import FeatureMapDataset


class RandomIdentitySampler(Sampler):
    """
    PK Sampler: Sample P identities, then K instances per identity.
    Guarantees each batch has exactly P*K samples with uniform distribution.
    """
    def __init__(self, dataset, batch_size, num_instances):
        if batch_size % num_instances != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by "
                f"num_instances ({num_instances})"
            )
        
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        
        # Build index: pid -> [list of sample indices]
        self.index_dic = defaultdict(list)
        for idx, (_, pid, _, _) in enumerate(dataset.dataset):
            self.index_dic[pid].append(idx)
        
        # Only use PIDs with enough samples
        self.pids = [
            pid for pid in self.index_dic.keys()
            if len(self.index_dic[pid]) >= self.num_instances
        ]
        
        self.length = len(self.pids) * self.num_instances
        
        print(f"\n📊 PK Sampler Statistics:")
        print(f"   Total unique PIDs: {len(self.index_dic)}")
        print(f"   PIDs with ≥ {num_instances} samples: {len(self.pids)}")
        print(f"   PIDs filtered out: {len(self.index_dic) - len(self.pids)}")
        print(f"   Batches per epoch: {len(self.pids) // self.num_pids_per_batch}")
    
    def __iter__(self):
        # Shuffle PIDs for each epoch
        available_pids = self.pids.copy()
        np.random.shuffle(available_pids)
        
        # Generate batches
        for start in range(0, len(available_pids), self.num_pids_per_batch):
            batch_pids = available_pids[start : start + self.num_pids_per_batch]
            
            # Skip incomplete batch
            if len(batch_pids) < self.num_pids_per_batch:
                break
            
            batch_indices = []
            for pid in batch_pids:
                # Randomly sample K instances for this PID
                all_indices = self.index_dic[pid]
                selected = np.random.choice(
                    all_indices,
                    size=self.num_instances,
                    replace=False
                )
                batch_indices.extend(selected.tolist())
            
            # Safety check
            assert len(batch_indices) == self.batch_size, \
                f"Batch size mismatch: {len(batch_indices)} != {self.batch_size}"
            
            yield from batch_indices
    
    def __len__(self):
        return (len(self.pids) // self.num_pids_per_batch) * self.batch_size


def train_collate_fn(batch):
    """Collate function for training"""
    fmaps, pids, camids, viewids = zip(*batch)
    return (
        torch.stack(fmaps, dim=0),
        torch.tensor(pids, dtype=torch.long),
        torch.tensor(camids, dtype=torch.long),
        torch.tensor(viewids, dtype=torch.long)
    )


def val_collate_fn(batch):
    """Collate function for validation"""
    fmaps, pids, camids, viewids = zip(*batch)
    return (
        torch.stack(fmaps, dim=0),
        torch.tensor(pids, dtype=torch.long),
        torch.tensor(camids, dtype=torch.long),
        torch.tensor(camids, dtype=torch.long),
        torch.tensor(viewids, dtype=torch.long),
        list(range(len(pids)))
    )


def make_dataloader_featuremap(cfg):
    """
    Create dataloaders with PK Sampler for triplet loss training
    """
    train_root = cfg.DATASETS.FEATUREMAP_TRAIN
    val_root = cfg.DATASETS.FEATUREMAP_VAL
    
    print("\n" + "="*70)
    print("📦 Loading Feature Map Datasets")
    print("="*70)
    
    # Load datasets
    train_set = FeatureMapDataset(
        root=train_root,
        relabel=True,
        pid_begin=0,
        verbose=True
    )
    
    val_set = FeatureMapDataset(
        root=val_root,
        relabel=False,
        pid_begin=0,
        verbose=True
    )
    
    print("="*70)
    
    # Get config
    batch_size = cfg.SOLVER.IMS_PER_BATCH
    num_instances = cfg.DATALOADER.NUM_INSTANCE
    num_workers = cfg.DATALOADER.NUM_WORKERS
    
    # Validate batch size
    if batch_size % num_instances != 0:
        raise ValueError(
            f"\n❌ ERROR: IMS_PER_BATCH ({batch_size}) must be divisible by "
            f"NUM_INSTANCE ({num_instances})\n"
            f"Valid batch sizes for K={num_instances}: "
            f"{', '.join(str(num_instances * i) for i in range(2, 10))}"
        )
    
    num_pids_per_batch = batch_size // num_instances
    
    if num_pids_per_batch < 2:
        raise ValueError(
            f"\n❌ ERROR: Need at least 2 persons per batch for triplet loss!\n"
            f"Current: {num_pids_per_batch} person(s)\n"
            f"Increase IMS_PER_BATCH to at least {num_instances * 2}"
        )
    
    print(f"\n🎯 PK Sampler Configuration:")
    print(f"   Batch size (P×K): {batch_size}")
    print(f"   K (images per person): {num_instances}")
    print(f"   P (persons per batch): {num_pids_per_batch}")
    
    # Create PK Sampler
    sampler = RandomIdentitySampler(
        dataset=train_set,
        batch_size=batch_size,
        num_instances=num_instances
    )
    
    # Create train loader with sampler
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        sampler=sampler,              # ✅ Use PK sampler
        shuffle=False,                # ✅ MUST be False with sampler
        num_workers=num_workers,
        collate_fn=train_collate_fn,
        pin_memory=True,
        drop_last=False,
    )
    
    # Create val loader
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.TEST.IMS_PER_BATCH,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_collate_fn,
        pin_memory=True,
    )
    
    # Get statistics
    num_classes = train_set.num_pids
    camera_num = train_set.num_cams
    view_num = train_set.num_views
    num_query = 0
    
    # ✅ VERIFY PK SAMPLER IS WORKING
    print("\n" + "="*70)
    print("🔍 Verifying PK Sampler")
    print("="*70)
    
    test_batch = next(iter(train_loader))
    test_imgs, test_pids, test_cams, test_views = test_batch
    
    pid_counts = Counter(test_pids.numpy())
    
    print(f"Test batch size: {len(test_pids)}")
    print(f"Unique PIDs: {len(pid_counts)}")
    print(f"Samples per PID: {list(pid_counts.values())}")
    
    counts = list(pid_counts.values())
    all_equal = len(set(counts)) == 1
    correct_count = counts[0] == num_instances if counts else False
    
    if all_equal and correct_count:
        print(f"✅ SUCCESS: All {len(pid_counts)} PIDs have exactly {num_instances} samples")
        print(f"   PK Sampler is working correctly!")
    else:
        print(f"❌ FAILURE: PK Sampler is NOT working!")
        print(f"   Expected: All PIDs should have {num_instances} samples")
        print(f"   Got: {set(counts)}")
        raise RuntimeError("PK Sampler verification failed!")
    
    print("="*70 + "\n")
    
    # Print summary
    print("📊 Dataloader Summary:")
    print(f"   Training batches per epoch: {len(train_loader)}")
    print(f"   Training samples per epoch: {len(train_loader) * batch_size}")
    print(f"   Validation batches: {len(val_loader)}")
    print(f"   num_classes: {num_classes}")
    print(f"   camera_num: {camera_num}")
    print(f"   view_num: {view_num}\n")
    
    return train_loader, None, val_loader, num_query, num_classes, camera_num, view_num