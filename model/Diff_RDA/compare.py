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

# 新增依赖：需要安装 pip install lpips scikit-image
import lpips
from skimage.metrics import peak_signal_noise_ratio as psnr_skimage
from skimage.metrics import structural_similarity as ssim
import skimage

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
# 3) LPIPS（感知相似度）
# =========================
def compare_folders_lpips(folder_ref, folder_test, extensions=('.png', '.jpg', '.jpeg'),
                          match_by_name=True, device=None):
    """
    计算LPIPS（Learned Perceptual Image Patch Similarity）
    LPIPS越小表示感知相似度越高
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 初始化LPIPS模型（使用AlexNet作为backbone）
    loss_fn = lpips.LPIPS(net='alex').to(device)
    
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

    results, lpips_scores = [], []
    
    with torch.no_grad():
        for p1, p2, name in tqdm(pairs, desc="Computing LPIPS"):
            # 读取并转换图像
            img1 = Image.open(p1).convert('RGB')
            img2 = Image.open(p2).convert('RGB')
            
            # 转换为tensor并归一化到[-1, 1]
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
            
            img1_t = transform(img1).unsqueeze(0).to(device)
            img2_t = transform(img2).unsqueeze(0).to(device)
            
            # 计算LPIPS
            lpips_val = loss_fn(img1_t, img2_t).item()
            results.append((name, lpips_val))
            lpips_scores.append(lpips_val)
    
    avg = float(np.mean(lpips_scores)) if lpips_scores else None
    return results, avg

# =========================
# 4) SSIM（结构相似性）
# =========================
def calculate_ssim(img1, img2):
    """
    计算SSIM（Structural Similarity Index）
    SSIM越高表示结构相似度越好，范围在[0, 1]
    """
    if img1.shape != img2.shape:
        return None
    
    # 转换为灰度图进行计算
    if len(img1.shape) == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = img1
        gray2 = img2
    
    # 计算SSIM
    score = ssim(gray1, gray2, data_range=255)
    return score

def compare_folders_ssim(folder_ref, folder_test, extensions=('.png', '.jpg', '.jpeg'),
                         match_by_name=True):
    """比较两个文件夹的SSIM"""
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

    results, ssim_scores = [], []
    for p1, p2, name in tqdm(pairs, desc="Computing SSIM"):
        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            print(f"❌ 读取失败: {name}")
            continue
        if img1.shape != img2.shape:
            print(f"⚠️ 尺寸不一致: {name}")
            continue
        
        score = calculate_ssim(img1, img2)
        if score is not None:
            results.append((name, score))
            ssim_scores.append(score)

    avg = float(np.mean(ssim_scores)) if ssim_scores else None
    return results, avg

# =========================
# 5) LOE（Lightness Order Error）
# =========================
def calculate_loe(img_ref, img_test, window_size=7):
    """
    计算LOE（Lightness Order Error）- 亮度顺序误差
    用于评估图像增强算法，特别是低光增强
    LOE越小表示亮度顺序保持越好
    
    参数:
        img_ref: 参考图像（RGB/BGR）
        img_test: 测试图像（RGB/BGR）
        window_size: 局部窗口大小（通常使用7x7）
    """
    if img_ref.shape != img_test.shape:
        return None
    
    # 转换为灰度图
    if len(img_ref.shape) == 3:
        gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
        gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)
    else:
        gray_ref = img_ref
        gray_test = img_test
    
    h, w = gray_ref.shape
    loe_sum = 0
    count = 0
    
    # 使用滑动窗口
    half_win = window_size // 2
    
    # 下采样以加速计算（可选）
    step = max(1, min(h, w) // 100)
    
    for i in range(half_win, h - half_win, step):
        for j in range(half_win, w - half_win, step):
            # 获取局部窗口
            window_ref = gray_ref[i-half_win:i+half_win+1, j-half_win:j+half_win+1]
            window_test = gray_test[i-half_win:i+half_win+1, j-half_win:j+half_win+1]
            
            # 中心像素
            center_ref = gray_ref[i, j]
            center_test = gray_test[i, j]
            
            # 计算亮度顺序误差
            ref_order = (window_ref >= center_ref).astype(int)
            test_order = (window_test >= center_test).astype(int)
            
            # XOR操作找出顺序不一致的像素
            loe_sum += np.sum(ref_order != test_order)
            count += window_ref.size
    
    loe = loe_sum / count if count > 0 else 0
    return loe * 100  # 转换为百分比

def compare_folders_loe(folder_ref, folder_test, extensions=('.png', '.jpg', '.jpeg'),
                        match_by_name=True):
    """比较两个文件夹的LOE"""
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

    results, loe_scores = [], []
    for p1, p2, name in tqdm(pairs, desc="Computing LOE"):
        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            print(f"❌ 读取失败: {name}")
            continue
        if img1.shape != img2.shape:
            print(f"⚠️ 尺寸不一致: {name}")
            continue
        
        loe = calculate_loe(img1, img2)
        if loe is not None:
            results.append((name, loe))
            loe_scores.append(loe)

    avg = float(np.mean(loe_scores)) if loe_scores else None
    return results, avg

# =========================
# 6) 一键运行示例
# =========================
if __name__ == "__main__":
    folder_ref = "dataset/LOL_RDA_data/test/high"
    folder_test = "experiments/Diff-RDA-val_251106_134223/results"
   
    print("=" * 80)
    print("图像质量评估报告")
    print("=" * 80)

    # 6.1 逐对 PSNR
    print("\n【1. PSNR - 峰值信噪比】（越高越好）")
    print("-" * 80)
    results, avg_psnr = compare_folders_psnr(folder_ref, folder_test, match_by_name=True)
    for name, v in results[:5]:  # 只显示前5个
        print(f"{name:40s} PSNR = {v:.2f} dB")
    if len(results) > 5:
        print(f"... (共 {len(results)} 张图)")
    if avg_psnr is not None:
        print(f"\n📊 平均 PSNR: {avg_psnr:.2f} dB")

    # 6.2 LPIPS
    print("\n【2. LPIPS - 感知相似度】（越低越好，范围0-1）")
    print("-" * 80)
    results_lpips, avg_lpips = compare_folders_lpips(folder_ref, folder_test, match_by_name=True)
    for name, v in results_lpips[:5]:
        print(f"{name:40s} LPIPS = {v:.4f}")
    if len(results_lpips) > 5:
        print(f"... (共 {len(results_lpips)} 张图)")
    if avg_lpips is not None:
        print(f"\n📊 平均 LPIPS: {avg_lpips:.4f}")

    # 6.3 SSIM
    print("\n【3. SSIM - 结构相似性】（越高越好，范围0-1）")
    print("-" * 80)
    results_ssim, avg_ssim = compare_folders_ssim(folder_ref, folder_test, match_by_name=True)
    for name, v in results_ssim[:5]:
        print(f"{name:40s} SSIM = {v:.4f}")
    if len(results_ssim) > 5:
        print(f"... (共 {len(results_ssim)} 张图)")
    if avg_ssim is not None:
        print(f"\n📊 平均 SSIM: {avg_ssim:.4f}")

    # 6.4 LOE
    print("\n【4. LOE - 亮度顺序误差】（越低越好）")
    print("-" * 80)
    results_loe, avg_loe = compare_folders_loe(folder_ref, folder_test, match_by_name=True)
    for name, v in results_loe[:5]:
        print(f"{name:40s} LOE = {v:.2f}")
    if len(results_loe) > 5:
        print(f"... (共 {len(results_loe)} 张图)")
    if avg_loe is not None:
        print(f"\n📊 平均 LOE: {avg_loe:.2f}")

    # 6.5 整体 FID
    print("\n【5. FID - Fréchet Inception Distance】（越低越好）")
    print("-" * 80)
    try:
        fid_value = compute_folder_fid(folder_ref, folder_test, batch_size=32)
        print(f"📊 FID = {fid_value:.4f}")
    except Exception as e:
        print(f"❌ FID计算失败: {e}")

    # 6.6 汇总报告
    print("\n" + "=" * 80)
    print("📋 评估指标汇总")
    print("=" * 80)
    if avg_psnr:
        print(f"PSNR:    {avg_psnr:.2f} dB      (↑ 越高越好)")
    if avg_lpips:
        print(f"LPIPS:   {avg_lpips:.4f}        (↓ 越低越好)")
    if avg_ssim:
        print(f"SSIM:    {avg_ssim:.4f}        (↑ 越高越好)")
    if avg_loe:
        print(f"LOE:     {avg_loe:.2f}          (↓ 越低越好)")
    try:
        print(f"FID:     {fid_value:.4f}       (↓ 越低越好)")
    except:
        pass
    print("=" * 80)