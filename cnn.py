import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ============================================================
# 1. DATASET CHO MARKET1501
# ============================================================
class Market1501Dataset(torch.utils.data.Dataset):
    """
    Đọc ảnh từ bounding_box_train
    Parse PID từ tên file: 0001_c1s1_001051_00.jpg
    """
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.img_paths = [os.path.join(root, f) for f in os.listdir(root) if f.endswith(".jpg")]
        self.img_paths.sort()

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        img = Image.open(path).convert("RGB")
        pid = int(os.path.basename(path).split("_")[0])
        if self.transform:
            img = self.transform(img)
        return img, pid, path

# ============================================================
# 2. CNN FEATURE EXTRACTOR (TRẢ RA SIZE 3x256x128)
# ============================================================
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 conv layers đơn giản
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # (B,32,256,128)
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1), # (B,16,256,128)
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),  # (B,3,256,128)
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.features(x)

# ============================================================
# 3. TRANSFORM
# ============================================================
transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ============================================================
# 4. FEATURE MAP EXTRACTION
# ============================================================
def extract_feature_maps(model, dataloader, save_dir, device="cuda"):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    model.to(device)

    with torch.no_grad():
        for imgs, pids, paths in tqdm(dataloader, desc="Extracting feature maps"):
            imgs = imgs.to(device)
            feature_maps = model(imgs)  # (B,3,256,128)

            for i in range(imgs.size(0)):
                name = os.path.basename(paths[i]).replace(".jpg", ".pt")
                torch.save({
                    "feature_map": feature_maps[i].cpu(),  # (3,256,128)
                    "label": int(pids[i]),
                    "path": paths[i]
                }, os.path.join(save_dir, name))

# ============================================================
# 5. MAIN
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = "./data/market1501/bounding_box_train"
    save_dir = "./feature_maps/market1501_train"

    dataset = Market1501Dataset(root=data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model = CNNFeatureExtractor()
    extract_feature_maps(model, dataloader, save_dir, device=device)
    print("✅ DONE: Feature maps extracted!")

# ============================================================
# 6. RUN
# ============================================================
if __name__ == "__main__":
    main()
