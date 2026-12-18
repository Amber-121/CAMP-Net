import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models import resnet18
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from torch.optim.lr_scheduler import CosineAnnealingLR
import copy

# ================= 1. Global Settings =================
def seed_everything(seed=2026):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

LABEL_CSV = "data/labels/plot_labels_purified_20m.csv"
PLOT_NPY_DIR = "ssl_massive_dataset/plot_400_npy_center"
PT_METRICS_CSV = "ssl_massive_dataset/plot_point_cloud_metrics_center.csv"

PRETRAINED_WEIGHTS = "exp/Improved/best_vcp_pretrained_improve_70.pth"


OUTPUT_DIR = "exp/Improved"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_FOLDS = 5
EPOCHS = 150
BATCH_SIZE = 4
BACKBONE_LR = 2e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-3
SEEDS = [42, 123, 2026, 777, 888]

GLOBAL_A = 0.0385
GLOBAL_B = 1.9124

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 2. Dataset =================
class E2EPlotDataset(Dataset):
    def __init__(self, label_csv, npy_dir, pt_metrics_csv):
        df = pd.read_csv(label_csv).dropna(subset=["Carbon_stock"])
        df["PlotID"] = df["PlotID"].astype(str)
        self.df_labels = df
        
        df_pt = pd.read_csv(pt_metrics_csv)
        df_pt["PlotID"] = df_pt["PlotID"].astype(str)
        self.npy_dir = npy_dir

    def __len__(self):
        return len(self.df_labels)

    def __getitem__(self, idx):
        row = self.df_labels.iloc[idx]
        plot_id = row["PlotID"]
        y_true = float(row["Carbon_stock"])
        npy_path = os.path.join(self.npy_dir, f"{plot_id}.npy")
        img_matrix = np.load(npy_path).astype(np.float32)
        img_matrix[:3, :, :] = img_matrix[:3, :, :] / 255.0
        img_matrix[3, :, :] = img_matrix[3, :, :] / 30.0
        pt_feat = self.pt_lookup.get(plot_id, np.zeros(20, dtype=np.float32)).copy()
        pt_feat[2:7] = pt_feat[2:7] / 30.0
        
        return plot_id, torch.from_numpy(img_matrix).float(), torch.from_numpy(pt_feat).float(), torch.tensor([y_true], dtype=torch.float32)

# ================= 3. Model (With Pretrain + PINN) =================
class PhysicsInformedResidualSynergyNet(nn.Module):
    def __init__(self, pretrained_path):
        super(PhysicsInformedResidualSynergyNet, self).__init__()
        base_encoder = resnet18()
        base_encoder.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        base_encoder.fc = nn.Identity()
        
        raw_state_dict = torch.load(pretrained_path, map_location=device)
        layer_mapping = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
        cleaned_state_dict = {}
        for raw_key, value in raw_state_dict.items():
            parts = raw_key.split(".")
            if parts[0] in layer_mapping:
                cleaned_state_dict[".".join([layer_mapping[parts[0]]] + parts[1:])] = value
            else:
                cleaned_state_dict[raw_key] = value
        base_encoder.load_state_dict(cleaned_state_dict, strict=False)
        
        self.backbone = nn.Sequential(*list(base_encoder.children())[:-2])
        self.feature_purifier = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1))
        
        self.physics_weight = nn.Parameter(torch.tensor(0.0))
        self.pt_branch = nn.Sequential(nn.Linear(20, 64), nn.LayerNorm(64), nn.ReLU())
        
        self.residual_regressor = nn.Sequential(
            nn.Linear(512 + 5 + 64, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(p=0.2),
            nn.Linear(128, 32), nn.LayerNorm(32), nn.ReLU(), nn.Linear(32, 1)
        )

    def _extract_absolute_scalars(self, img_tensor):
        chm = img_tensor[:, 3, :, :]
        h_mean = (chm * canopy_mask).sum(dim=(1, 2)) / (canopy_mask.sum(dim=(1, 2)) + 1e-6)
        green_band = img_tensor[:, 1, :, :]
        edge_x = green_band[:, :, 1:] - green_band[:, :, :-1]
        edge_y = green_band[:, 1:, :] - green_band[:, :-1, :]
        edge_intensity = (torch.abs(edge_x).mean(dim=(1, 2)) + torch.abs(edge_y).mean(dim=(1, 2))).unsqueeze(1)
        texture_std = green_band.std(dim=(1, 2)).unsqueeze(1)
        return torch.cat([cover, h_max, h_mean.unsqueeze(1), edge_intensity, texture_std], dim=1)

    def forward(self, img_tensor, pt_tensor):
        sca_feat = self._extract_absolute_scalars(img_tensor)
        h_mean_phys = sca_feat[:, 2]
        y_base = GLOBAL_A * (h_mean_phys**GLOBAL_B)
        
        feat_map = self.backbone(img_tensor)
        pooled = F.adaptive_avg_pool2d(feat_map, (1, 1)).view(feat_map.size(0), -1)
        purified_vis = self.feature_purifier(pooled)
        pt_feat = self.pt_branch(pt_tensor)
        
        fused_vectors = torch.cat([purified_vis, sca_feat, pt_feat], dim=1)
        residual_delta = self.residual_regressor(fused_vectors)
        
        alpha = torch.sigmoid(self.physics_weight)
        return alpha * y_base + residual_delta

# ================= 4. Training Pipeline =================
def execute_proposed_method():
    dataset = E2EPlotDataset(LABEL_CSV, PLOT_NPY_DIR, PT_METRICS_CSV)
    ensemble_oof_matrix = np.zeros((len(SEEDS), len(dataset)))
    oof_true_labels = dataset.df_labels["Carbon_stock"].values
    oof_plot_ids = dataset.df_labels["PlotID"].values

    for seed_idx, current_seed in enumerate(SEEDS):
        print(f"\nPhase {seed_idx+1}/{len(SEEDS)}: Seed [{current_seed}]")
        seed_everything(current_seed)
        kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=current_seed)

        seed_physics_weights = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(len(dataset)))):
            train_sub = Subset(dataset, train_idx)
            val_sub = Subset(dataset, val_idx)
            g_train = torch.Generator()
            g_train.manual_seed(current_seed)
            train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, generator=g_train)
            val_loader = DataLoader(val_sub, batch_size=1, shuffle=False)

            model = PhysicsInformedResidualSynergyNet(PRETRAINED_WEIGHTS).to(device)
            optimizer = optim.AdamW([
                {"params": model.backbone.parameters(), "lr": BACKBONE_LR},
                {"params": model.feature_purifier.parameters(), "lr": HEAD_LR},
                {"params": model.pt_branch.parameters(), "lr": HEAD_LR},
                {"params": model.residual_regressor.parameters(), "lr": HEAD_LR},
                {"params": [model.physics_weight], "lr": HEAD_LR},
            ], weight_decay=WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
            criterion = nn.SmoothL1Loss()

            best_val_rmse = float("inf")
            best_model_state = None
            best_fold_preds = []

            for epoch in range(1, EPOCHS + 1):
                model.train()
                for _, img, pt, y in train_loader:
                    img, pt, y = img.to(device), pt.to(device), y.to(device)
                    optimizer.zero_grad()
                    preds = model(img, pt)
                    loss = criterion(preds, y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                    optimizer.step()

                model.eval()
                epoch_preds, epoch_trues = [], []
                with torch.no_grad():
                    for _, img, pt, y in val_loader:
                        img, pt, y = img.to(device), pt.to(device), y.to(device)
                        preds = model(img, pt)
                        epoch_preds.extend(preds.cpu().numpy().flatten())
                        epoch_trues.extend(y.cpu().numpy().flatten())

                epoch_rmse = np.sqrt(mean_squared_error(epoch_trues, epoch_preds))
                if epoch_rmse < best_val_rmse:
                    best_val_rmse = epoch_rmse
                    best_model_state = copy.deepcopy(model.state_dict())
                    best_fold_preds = epoch_preds
                scheduler.step()

            # Retrieve physics weight from best model
            model.load_state_dict(best_model_state)
            seed_physics_weights.append(torch.sigmoid(model.physics_weight).item())
            
            ensemble_oof_matrix[seed_idx, val_idx] = best_fold_preds

        seed_r2 = r2_score(oof_true_labels, ensemble_oof_matrix[seed_idx])
        print(f"Seed {current_seed} OOF R2: {seed_r2:.4f} | Mean Physics Weight: {np.mean(seed_physics_weights):.4f}")


 
if __name__ == "__main__":
    execute_proposed_method()