import glob
import re
import os.path as osp
import torch
from torch.utils.data import Dataset


class FeatureMapDataset(Dataset):
    """
    Feature Map Dataset - Market1501 Compatible Version
    
    Thay thế ảnh bằng feature maps (.pt), nhưng giữ nguyên:
    - Logic relabel giống Market1501
    - Camera ID, viewpoint parsing
    - Dataset statistics
    
    Format tên file .pt phải giống Market1501:
        '0001_c1s1_001051_00.pt' -> pid=1, camid=1, viewid=1
    
    Mỗi file .pt phải chứa:
        {
            'feature_map': tensor shape (C, H, W),
            'label': int (raw pid từ filename, sẽ được relabel nếu cần)
        }
    """
    
    def __init__(self, root, relabel=True, pid_begin=0, verbose=True):
        """
        Args:
            root: Đường dẫn đến thư mục chứa .pt files
            relabel: Nếu True, map pid về continuous [0, N-1] như Market1501 training
            pid_begin: Offset cho pid (dùng khi combine datasets)
            verbose: In thống kê dataset
        """
        self.root = root
        self.relabel = relabel
        self.pid_begin = pid_begin
        
        # Check thư mục tồn tại
        if not osp.exists(self.root):
            raise RuntimeError(f"'{self.root}' is not available")
        
        # Load danh sách files
        self.file_paths = glob.glob(osp.join(self.root, '*.pt'))
        
        if len(self.file_paths) == 0:
            raise RuntimeError(f"No .pt files found in {self.root}")
        
        # Market1501 regex pattern: '0001_c1s1_001051_00.pt'
        # Group 1: pid ([-\d]+)
        # Group 2: camera id (\d)
        # Group 3: viewpoint id (\d) - optional, có thể không có 's\d'
        self.pattern = re.compile(r'([-\d]+)_c(\d)')
        
        # Process dataset giống Market1501
        self.dataset = self._process_dir()
        
        # Tính statistics
        self.num_pids, self.num_imgs, self.num_cams, self.num_views = self._get_dataset_info()
        
        if verbose:
            print(f"=> FeatureMapDataset loaded from {root}")
            self._print_dataset_statistics()
    
    def _process_dir(self):
        """
        Process directory giống Market1501._process_dir()
        
        Returns:
            dataset: list of tuples (file_path, pid, camid, viewid)
        """
        # Bước 1: Thu thập tất cả unique PIDs (giống Market1501)
        pid_container = set()
        for file_path in sorted(self.file_paths):
            filename = osp.basename(file_path)
            match = self.pattern.search(filename)
            
            if match is None:
                print(f"⚠️  WARNING: Cannot parse PID from {filename}, skipping...")
                continue
            
            pid = int(match.group(1))
            
            # Bỏ qua junk images (pid == -1) giống Market1501
            if pid == -1:
                continue
            
            pid_container.add(pid)
        
        # Bước 2: Tạo mapping pid -> label (chỉ khi relabel=True)
        if self.relabel:
            pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}
        else:
            pid2label = {pid: pid for pid in pid_container}
        
        # Bước 3: Tạo dataset
        dataset = []
        for file_path in sorted(self.file_paths):
            filename = osp.basename(file_path)
            match = self.pattern.search(filename)
            
            if match is None:
                continue
            
            pid = int(match.group(1))
            camid = int(match.group(2))
            
            # Bỏ qua junk images
            if pid == -1:
                continue
            
            # Validate giống Market1501
            assert 0 <= pid <= 1501, f"Invalid PID {pid} in {filename}"
            assert 1 <= camid <= 6, f"Invalid camera ID {camid} in {filename}"
            
            # Camera ID index starts from 0
            camid -= 1
            
            # Parse viewpoint nếu có (s1, s2, s3...)
            # Pattern mở rộng: r'([-\d]+)_c(\d)s(\d)' nếu cần
            viewid = self._parse_viewpoint(filename)
            
            # Apply relabel nếu cần
            if self.relabel:
                pid = pid2label[pid]
            
            # Add offset
            pid = self.pid_begin + pid
            
            dataset.append((file_path, pid, camid, viewid))
        
        return dataset
    
    def _parse_viewpoint(self, filename):
        """
        Parse viewpoint từ filename nếu có pattern s\d
        Market1501 có s1, s2, s3...
        
        Returns:
            viewid: int, index starts from 0
        """
        viewpoint_pattern = re.compile(r's(\d)')
        match = viewpoint_pattern.search(filename)
        
        if match:
            viewid = int(match.group(1)) - 1  # s1 -> 0, s2 -> 1, ...
        else:
            viewid = 0  # Default nếu không có viewpoint
        
        return viewid
    
    def _get_dataset_info(self):
        """
        Tính statistics giống Market1501.get_imagedata_info()
        
        Returns:
            num_pids: số lượng unique person IDs
            num_imgs: tổng số images
            num_cams: số lượng cameras
            num_views: số lượng viewpoints
        """
        pids = set()
        cams = set()
        views = set()
        
        for _, pid, camid, viewid in self.dataset:
            pids.add(pid)
            cams.add(camid)
            views.add(viewid)
        
        num_pids = len(pids)
        num_imgs = len(self.dataset)
        num_cams = len(cams)
        num_views = len(views)
        
        return num_pids, num_imgs, num_cams, num_views
    
    def _print_dataset_statistics(self):
        """In statistics giống Market1501"""
        print(f"  ----------------------------------------")
        print(f"  subset   | # ids | # images | # cameras | # views")
        print(f"  ----------------------------------------")
        print(f"  dataset  | {self.num_pids:5d} | {self.num_imgs:8d} | {self.num_cams:9d} | {self.num_views:7d}")
        print(f"  ----------------------------------------")
        print(f"  relabel: {self.relabel}")
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """
        Returns:
            feature_map: tensor (C, H, W)
            pid: person ID (đã relabel nếu cần)
            camid: camera ID (0-indexed)
            viewid: viewpoint ID (0-indexed)
        """
        file_path, pid, camid, viewid = self.dataset[idx]
        
        # Load feature map
        try:
            data = torch.load(file_path, weights_only=False)
            feature_map = data["feature_map"].float()
        except Exception as e:
            raise RuntimeError(f"Error loading {file_path}: {e}")
        
        return feature_map, pid, camid, viewid


# ============================================================================
# Wrapper để tương thích với BaseImageDataset interface
# ============================================================================

class FeatureMapMarket1501:
    """
    Wrapper class tương thích với Market1501 interface
    Sử dụng để thay thế Market1501 dataset trong code hiện có
    """
    
    def __init__(self, root='', verbose=True, pid_begin=0, **kwargs):
        self.dataset_dir = osp.join(root, 'market1501_featuremaps')
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')
        
        self._check_before_run()
        
        self.pid_begin = pid_begin
        
        # Load datasets
        train_dataset = FeatureMapDataset(
            self.train_dir, relabel=True, pid_begin=pid_begin, verbose=False
        )
        query_dataset = FeatureMapDataset(
            self.query_dir, relabel=False, pid_begin=0, verbose=False
        )
        gallery_dataset = FeatureMapDataset(
            self.gallery_dir, relabel=False, pid_begin=0, verbose=False
        )
        
        # Lấy processed data
        self.train = train_dataset.dataset
        self.query = query_dataset.dataset
        self.gallery = gallery_dataset.dataset
        
        # Statistics
        self.num_train_pids = train_dataset.num_pids
        self.num_train_imgs = train_dataset.num_imgs
        self.num_train_cams = train_dataset.num_cams
        self.num_train_vids = train_dataset.num_views
        
        self.num_query_pids = query_dataset.num_pids
        self.num_query_imgs = query_dataset.num_imgs
        self.num_query_cams = query_dataset.num_cams
        self.num_query_vids = query_dataset.num_views
        
        self.num_gallery_pids = gallery_dataset.num_pids
        self.num_gallery_imgs = gallery_dataset.num_imgs
        self.num_gallery_cams = gallery_dataset.num_cams
        self.num_gallery_vids = gallery_dataset.num_views
        
        if verbose:
            print("=> Market1501 FeatureMap Dataset loaded")
            self._print_dataset_statistics()
    
    def _check_before_run(self):
        """Check if all directories exist"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError(f"'{self.dataset_dir}' is not available")
        if not osp.exists(self.train_dir):
            raise RuntimeError(f"'{self.train_dir}' is not available")
        if not osp.exists(self.query_dir):
            raise RuntimeError(f"'{self.query_dir}' is not available")
        if not osp.exists(self.gallery_dir):
            raise RuntimeError(f"'{self.gallery_dir}' is not available")
    
    def _print_dataset_statistics(self):
        """Print dataset statistics"""
        print("  ----------------------------------------")
        print("  subset   | # ids | # images | # cameras | # views")
        print("  ----------------------------------------")
        print(f"  train    | {self.num_train_pids:5d} | {self.num_train_imgs:8d} | "
              f"{self.num_train_cams:9d} | {self.num_train_vids:7d}")
        print(f"  query    | {self.num_query_pids:5d} | {self.num_query_imgs:8d} | "
              f"{self.num_query_cams:9d} | {self.num_query_vids:7d}")
        print(f"  gallery  | {self.num_gallery_pids:5d} | {self.num_gallery_imgs:8d} | "
              f"{self.num_gallery_cams:9d} | {self.num_gallery_vids:7d}")
        print("  ----------------------------------------")