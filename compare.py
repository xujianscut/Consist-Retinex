import os
import math
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import inception_v3
from torchvision.models.feature_extraction import create_feature_extractor

from scipy import linalg

# =========================
# 1) PSNR（按文件名/排序配对）
# =========================
def calculate_psnr(img1, img2):
    """img1/img2: uint8 BGR (OpenCV) or RGB ndarray, shape (H,W,3)"""
    if img1.shape != img2.shape:
        return None
    # 转为float计算MSE
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    mse = np.mean(diff ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * math.log10(255.0) - 10 * math.log10(mse)
    return psnr

def compare_folders_psnr(folder_ref, folder_test, extensions=('.png', '.jpg', '.jpeg'),
                         match_by_name=True):
    """比较两个文件夹的PSNR：返回[(filename, psnr), ...]和平均PSNR"""
    files_ref = sorted([f for f in os.listdir(folder_ref) if f.lower().endswith(extensions)])
    files_test = sorted([f for f in os.listdir(folder_test) if f.lower().endswith(extensions)])

    pairs = []
    if match_by_name:
        set_test = set(files_test)
        for f in files_ref:
            if f in set_test:
                pairs.append((os.path.join(folder_ref, f), os.path.join(folder_test, f), f))
    else:
        for f1, f2 in zip(files_ref, files_test):
            pairs.append((os.path.join(folder_ref, f1), os.path.join(folder_test, f2), f1))

    results, psnrs = [], []
    for p1, p2, name in pairs:
        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)  # BGR uint8
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            print(f"❌ 读取失败: {name}")
            continue
        if img1.shape != img2.shape:
            print(f"⚠️ 尺寸不一致: {name}  {img1.shape} vs {img2.shape}")
            continue
        psnr = calculate_psnr(img1, img2)
        if psnr is not None:
            results.append((name, psnr))
            psnrs.append(psnr)

    avg = float(np.mean(psnrs)) if psnrs else None
    return results, avg

# =========================
# 2) FID（整组图片的分布差异）
# =========================
class ImageFolderDataset(Dataset):
    def __init__(self, folder, extensions=('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
        self.paths = [os.path.join(folder, f) for f in os.listdir(folder)
                      if f.lower().endswith(extensions)]
        self.paths.sort()
        # FID 通常用 Inception-v3 输入：299x299，[-1,1] 归一化
        self.transform = T.Compose([
            T.Resize(299, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(299),
            T.ToTensor(),                      # [0,1]
            T.Normalize([0.5, 0.5, 0.5],       # -> [-1,1]
                        [0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img)

@torch.no_grad()
def get_inception_activations(dataloader, device='cuda'):
    """返回 Nx2048 的特征矩阵（avgpool/pool3）"""
    # 载入InceptionV3（预训练）
    model = inception_v3(weights='IMAGENET1K_V1')

    model.eval().to(device)

    # 抽取 avgpool 输出（2048维）
    feat_extractor = create_feature_extractor(model, return_nodes={'avgpool': 'feat'}).to(device)
    feats = []

    for batch in tqdm(dataloader, desc="Extracting features", leave=False):
        batch = batch.to(device, non_blocking=True)
        out = feat_extractor(batch)
        # out['feat'] shape: [B, 2048, 1, 1]，做squeeze
        f = out['feat'].squeeze(-1).squeeze(-1)  # [B, 2048]
        feats.append(f.cpu().numpy())

    feats = np.concatenate(feats, axis=0) if feats else np.empty((0, 2048), dtype=np.float32)
    return feats

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """FID 距离计算"""
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        # 数值稳定性处理
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # 处理可能的极小虚部
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    diff = mu1 - mu2
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return float(fid)

def compute_folder_fid(folder_real, folder_fake, batch_size=32, device=None, num_workers=2):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    ds_real = ImageFolderDataset(folder_real)
    ds_fake = ImageFolderDataset(folder_fake)
    if len(ds_real) == 0 or len(ds_fake) == 0:
        raise ValueError("两个文件夹都必须包含至少一张图片。")

    dl_real = DataLoader(ds_real, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=(device=='cuda'))
    dl_fake = DataLoader(ds_fake, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=(device=='cuda'))

    act_real = get_inception_activations(dl_real, device=device)
    act_fake = get_inception_activations(dl_fake, device=device)

    mu1, sigma1 = np.mean(act_real, axis=0), np.cov(act_real, rowvar=False)
    mu2, sigma2 = np.mean(act_fake, axis=0), np.cov(act_fake, rowvar=False)

    fid = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    return fid

# =========================
# 3) 一键运行示例
# =========================
if __name__ == "__main__":
    folder_ref = "test_dataset/eval15/high/"
    folder_test = "experiments/1s/results/"

    # 3.1 逐对 PSNR
    results, avg_psnr = compare_folders_psnr(folder_ref, folder_test, match_by_name=True)
    print("—— PSNR ——")
    for name, v in results:
        print(f"{name:40s} PSNR = {v:.2f} dB")
    if avg_psnr is not None:
        print(f"平均 PSNR: {avg_psnr:.2f} dB")
    else:
        print("未得到有效 PSNR 结果。")

    # 3.2 整体 FID
    fid_value = compute_folder_fid(folder_ref, folder_test, batch_size=32)
    print("\n—— FID ——")
    print(f"FID = {fid_value:.4f}")
