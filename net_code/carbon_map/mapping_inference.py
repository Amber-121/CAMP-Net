import os
import glob
import numpy as np
import rasterio
import laspy
from scipy.stats import skew, kurtosis
from rasterio.enums import Resampling
from rasterio.windows import Window, WindowError
import torch
from tqdm import tqdm
from scipy.ndimage import gaussian_filter  



CHM_BIG_DIR = "data/CHM"
DOM_BIG_DIR = "data/plot"
LAS_BIG_DIR = "data/normalized_plots"
OUTPUT_MAP_DIR = "data/Carbon_Maps"
WEIGHTS_DIR = "exp/carbonMap" 

FIXED_PHYSICAL_SIZE = 20.0
TARGET_PIXELS = 256
STRIDE_METERS = 10.0

os.makedirs(OUTPUT_MAP_DIR, exist_ok=True)

def generate_seamless_map():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    models = []
    current_seed = 777 
    for fold in range(5):
     
        model = PhysicsInformedResidualSynergyNet("exp/Ratio/best_vcp_pretrained_4r8c.pth").to(device) 
        checkpoint_path = os.path.join(WEIGHTS_DIR, f"best_model_seed_{current_seed}_fold_{fold}.pth")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
        else:
                model.load_state_dict(checkpoint)  
                
        model.eval()
        models.append(model)
            
    if not models:
        return

    chm_paths = glob.glob(os.path.join(CHM_BIG_DIR, "*.tif"))

    with torch.no_grad():
        for chm_path in chm_paths:
            base_name = os.path.basename(chm_path).split(".")[0]
            dom_path = os.path.join(DOM_BIG_DIR, f"{base_name}.tif")
            las_paths = glob.glob(os.path.join(LAS_BIG_DIR, f"*{base_name}*.las")) + \
                        glob.glob(os.path.join(LAS_BIG_DIR, f"*{base_name}*.laz"))

            if not os.path.exists(dom_path) or not las_paths:
                continue

            las_data = laspy.read(las_paths[0])
            las_x, las_y, las_z = np.array(las_data.x), np.array(las_data.y), np.array(las_data.z)

            with rasterio.open(chm_path) as src_chm, rasterio.open(dom_path) as src_dom:
                
                chm_res_x, chm_res_y = src_chm.res
                chm_win_w = int(round(FIXED_PHYSICAL_SIZE / chm_res_x))
                chm_win_h = int(round(FIXED_PHYSICAL_SIZE / chm_res_y))
                chm_stride_x = int(round(STRIDE_METERS / chm_res_x))
                chm_stride_y = int(round(STRIDE_METERS / chm_res_y))
                dom_full_window = Window(0, 0, src_dom.width, src_dom.height)

                width, height = src_chm.width, src_chm.height
                carbon_sum = np.zeros((height, width), dtype=np.float32)
                overlap_count = np.zeros((height, width), dtype=np.float32)

                pbar = tqdm(total=len(range(0, height - chm_win_h, chm_stride_y)) * len(range(0, width - chm_win_w, chm_stride_x)), leave=False)

                for y in range(0, height - chm_win_h, chm_stride_y):
                    for x in range(0, width - chm_win_w, chm_stride_x):
                        pbar.update(1)
                        window_chm = Window(x, y, chm_win_w, chm_win_h)
                        min_x, min_y, max_x, max_y = src_chm.window_bounds(window_chm)

                        h_threshold = 2.0
                        veg_pts = local_z[local_z >= h_threshold]
                        veg_ratio = len(veg_pts) / len(local_z)
                        gap_fraction = 1.0 - veg_ratio
                        
                        h25, h50, h75, h95 = np.percentile(local_z, [25, 50, 75, 95])
                        pt_std = np.std(local_z)
                        pt_cv = pt_std / (np.mean(local_z) + 1e-6)
                        pt_skew = skew(local_z) if len(local_z) > 0 else 0.0
                        pt_kurt = kurtosis(local_z) if len(local_z) > 0 else 0.0

                        vcp_layers = []
                        bounds_layers = np.linspace(0.0, 30.0, 11)
                        for i in range(10):
                            vcp_layers.append(np.sum((local_z >= bounds_layers[i]) & (local_z < bounds_layers[i+1])) / len(local_z))

                  
                        try:
                            raw_window_dom = src_dom.window(min_x, min_y, max_x, max_y)
                            window_dom = raw_window_dom.intersection(dom_full_window)
                            chm_patch = src_chm.read(1, window=window_chm, out_shape=(TARGET_PIXELS, TARGET_PIXELS), resampling=Resampling.bilinear)
                            dom_patch = src_dom.read([1, 2, 3], window=window_dom, out_shape=(3, TARGET_PIXELS, TARGET_PIXELS), resampling=Resampling.bilinear)
                        except Exception: continue

                        if np.any(chm_patch < -999) or np.any(dom_patch == 0): continue

                        img_matrix = np.zeros((4, TARGET_PIXELS, TARGET_PIXELS), dtype=np.float32)
                        img_matrix[:3, :, :] = dom_patch / 255.0
                        img_matrix[3, :, :] = chm_patch / 30.0
                        img_tensor = torch.from_numpy(img_matrix).unsqueeze(0).to(device) # Shape: (1, 4, 256, 256)

                        fold_preds = []
                        for model in models:
                            pred = model(img_tensor, pt_tensor)
                            fold_preds.append(pred.item())

                        carbon_sum[y:y+chm_win_h, x:x+chm_win_w] += np.mean(fold_preds)
                        overlap_count[y:y+chm_win_h, x:x+chm_win_w] += 1

                pbar.close()


                valid_mask = overlap_count > 0
                carbon_map = np.full((height, width), -9999.0, dtype=np.float32)
                
                raw_carbon = carbon_sum[valid_mask] / overlap_count[valid_mask]

                carbon_map[valid_mask] = raw_carbon


                print(f"生成完毕: {out_tif_path}")

if __name__ == "__main__":
    generate_seamless_map()