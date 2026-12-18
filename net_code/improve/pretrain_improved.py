import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.models import resnet18, ResNet18_Weights
from torch.optim.lr_scheduler import CosineAnnealingLR

# ============================================================
# 1. Deterministic Settings
# ============================================================
def seed_everything(seed=2026):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(2026)

# ============================================================
# 2. Configuration
# ============================================================
SSL_DATA_DIR = "ssl_massive_dataset/dual_scale_npy_20"
REAL_LIDAR_VCP_DICT = "ssl_massive_dataset/real_lidar_vcp_targets.npy"
ITC_LABEL_DIR = "ssl_massive_dataset/dual_scale_itc_labels_20"

OUTPUT_DIR = "exp/Improved"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SAVE_PATH = os.path.join(OUTPUT_DIR, "best_vcp_pretrained_improve.pth")

BATCH_SIZE = 64
EPOCHS = 300
LR = 1.5e-4
WEIGHT_DECAY = 1e-4
TEMPERATURE = 0.5
LABEL_SMOOTH = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================

# ============================================================
class CrossModalVCPSDataset(Dataset):
    def __init__(self, data_dir, label_dir, vcp_path):
        self.paths = sorted(glob.glob(os.path.join(data_dir, "*_scale256.npy")))
        self.label_dir = label_dir
        self.vcp_targets = np.load(vcp_path, allow_pickle=True).item()

    def __len__(self):
        return len(self.paths)

    def normalize(self, x):
        # RGB
        x[:3] = x[:3] / 255.0
        # CHM
        x[3] = x[3] / 30.0
        return x

    def make_asymmetric_crown_mask(self, canopy):
        
        mask_rgb = np.zeros((256, 256), dtype=np.float32)
        mask_chm = np.zeros((256, 256), dtype=np.float32)
        
        num_trees = np.max(canopy)
        if num_trees <= 0:
            return mask_rgb.astype(bool), mask_chm.astype(bool)
            
        tree_ids = list(range(1, num_trees + 1))
        
         num_mask_rgb = max(1, int(len(tree_ids) * 0.4))
        selected_rgb = random.sample(tree_ids, num_mask_rgb)
        
         num_mask_chm = max(1, int(len(tree_ids) * 0.8))
        selected_chm = random.sample(tree_ids, num_mask_chm)
        
        mask_rgb = np.isin(canopy, selected_rgb)
        mask_chm = np.isin(canopy, selected_chm)
        
        return mask_rgb, mask_chm

    def __getitem__(self, idx):
        path = self.paths[idx]
        name = os.path.basename(path)
        patch_id = name.replace("_scale256.npy", "")
        x = np.load(path).astype(np.float32)

        x = self.normalize(x)
        masked_x = x.copy()

        
        label_path = os.path.join(self.label_dir, name)
        canopy = np.load(label_path)
        
       
        mask_rgb, mask_chm = self.make_asymmetric_crown_mask(canopy)
        
        
        for c in range(3):
            masked_x[c, mask_rgb] = -1.0
            
       
        masked_x[3, mask_chm] = -1.0

       
        if random.random() > 0.5:
            masked_x = np.flip(masked_x, axis=1).copy()
        if random.random() > 0.5:
            masked_x = np.flip(masked_x, axis=2).copy()

       
        vcp = self.vcp_targets.get(patch_id, np.ones(10) / 10)
        vcp = vcp * (1 - LABEL_SMOOTH) + LABEL_SMOOTH / len(vcp)

        return torch.from_numpy(masked_x).float(), torch.from_numpy(vcp).float()

# ============================================================
# 4. Encoder Architecture
# ============================================================
class VCPDistillNet(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        base = resnet18(weights=weights)
        old_weight = base.conv1.weight.data.clone()
        
        
        base.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            base.conv1.weight[:, :3] = old_weight
            base.conv1.weight[:, 3] = old_weight.mean(1)
            
        base.fc = nn.Identity()
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        
        
        self.vcp_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        feat = self.encoder(x)
        feat = feat.flatten(1)
        logits = self.vcp_head(feat)
        pred = F.log_softmax(logits / TEMPERATURE, dim=-1) 
        return pred

# ============================================================
# 5. Training Pipeline
# ============================================================

def train():
    print("=" * 60)
    print("Pre-training: Morphology-Guided Cross-Modal Asymmetric Distillation (RGB 40%, CHM 80%)")
    print("=" * 60)
    
    dataset = CrossModalVCPSDataset(SSL_DATA_DIR, ITC_LABEL_DIR, REAL_LIDAR_VCP_DICT)
    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size
    
    train_set, val_set = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(2026)
    )
    
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = VCPDistillNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.KLDivLoss(reduction="batchmean")

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0
        for x, vcp in train_loader:
            x, vcp = x.to(device), vcp.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, vcp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item()
            
        scheduler.step()

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for x, vcp in val_loader:
                x, vcp = x.to(device), vcp.to(device)
                pred = model(x)
                total_val_loss += criterion(pred, vcp).item()

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f"Epoch [{epoch}/{EPOCHS}] | Train KL: {avg_train_loss:.5f} | Val KL: {avg_val_loss:.5f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.encoder.state_dict(), SAVE_PATH)
            print(f" -> Best encoder saved to {SAVE_PATH} (Val KL: {best_val_loss:.5f})")

if __name__ == "__main__":
    train()