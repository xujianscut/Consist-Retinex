import cv2
import numpy as np
import os
import argparse
from tqdm import tqdm
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import lpips
from scipy import linalg
from PIL import Image

def load_image(path):
    """加载图片并转换为RGB"""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def calculate_mae(img1, img2):
    """
    计算MAE (Mean Absolute Error)
    评估图像之间的平均绝对误差，归一化到[0,1]
    
    Args:
        img1: 第一张图像
        img2: 第二张图像 (参考图像)
    
    Returns:
        MAE值（归一化），越小越好
    """
    mae = np.mean(np.abs(img1.astype(float) - img2.astype(float))) / 255.0
    return mae

def calculate_psnr(img1, img2):
    """计算PSNR"""
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def calculate_ssim(img1, img2):
    """计算SSIM"""
    try:
        from skimage.metrics import structural_similarity as ssim
        if len(img1.shape) == 3:
            return ssim(img1, img2, multichannel=True, channel_axis=2, data_range=255)
        else:
            return ssim(img1, img2, data_range=255)
    except ImportError:
        print("Warning: skimage not installed, using simplified SSIM")
        # 简化版SSIM
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)
        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())
        
        mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()

def calculate_loe(img1, img2, max_samples=100):
    """
    计算LOE (Lightness Order Error)
    评估图像增强后亮度顺序的保持程度
    使用采样策略和向量化加速计算
    
    Args:
        img1: 增强后的图像
        img2: 参考图像 (ground truth)
        max_samples: 每个维度采样的像素数量，用于加速计算
    
    Returns:
        LOE值，越小越好
    """
    # 转换为灰度图
    if len(img1.shape) == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        gray1 = img1.astype(np.float64)
    
    if len(img2.shape) == 3:
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        gray2 = img2.astype(np.float64)
    
    h, w = gray1.shape
    
    # 均匀采样
    step_h = max(1, h // max_samples)
    step_w = max(1, w // max_samples)
    
    # 获取采样位置的灰度值
    sampled_gray1 = gray1[::step_h, ::step_w].flatten()
    sampled_gray2 = gray2[::step_h, ::step_w].flatten()
    
    num_samples = len(sampled_gray1)
    
    # 向量化计算：构建比较矩阵
    # enhanced_matrix[i,j] = 1 if sampled_gray1[i] >= sampled_gray1[j] else 0
    enhanced_matrix = (sampled_gray1[:, np.newaxis] >= sampled_gray1[np.newaxis, :]).astype(np.int32)
    original_matrix = (sampled_gray2[:, np.newaxis] >= sampled_gray2[np.newaxis, :]).astype(np.int32)
    
    # 计算不一致的数量（异或操作）
    diff_matrix = np.abs(enhanced_matrix - original_matrix)
    
    # 对角线不计入（自己和自己比较）
    np.fill_diagonal(diff_matrix, 0)
    
    # LOE = 每个像素的RD之和 / N
    # 每行的和就是该像素的RD值
    loe = np.sum(diff_matrix) / num_samples if num_samples > 0 else 0
    
    return loe

class ImageDataset(Dataset):
    """图像数据集用于FID计算"""
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

def calculate_activation_statistics(images, model, batch_size=50, dims=2048, device='cuda'):
    """计算图像的激活统计量用于FID"""
    model.eval()
    
    if isinstance(images, list):
        # 图像路径列表
        transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        dataset = ImageDataset(images, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=2)
        
        pred_arr = []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(device)
                pred = model(batch)
                
                # 修复：正确处理 InceptionV3 的输出
                # InceptionV3 在训练模式下返回 InceptionOutputs，推理模式下返回 tensor
                if isinstance(pred, torch.Tensor):
                    # 如果输出是4D tensor (batch, channels, height, width)
                    if len(pred.shape) == 4:
                        if pred.size(2) != 1 or pred.size(3) != 1:
                            pred = torch.nn.functional.adaptive_avg_pool2d(pred, output_size=(1, 1))
                        pred = pred.squeeze(3).squeeze(2)
                    # 如果输出已经是2D tensor (batch, features)
                    elif len(pred.shape) == 2:
                        pass  # 已经是正确的形状
                    else:
                        raise ValueError(f"Unexpected prediction shape: {pred.shape}")
                else:
                    raise ValueError(f"Unexpected prediction type: {type(pred)}")
                
                pred = pred.cpu().numpy()
                pred_arr.append(pred)
        
        pred_arr = np.concatenate(pred_arr, axis=0)
    
    mu = np.mean(pred_arr, axis=0)
    sigma = np.cov(pred_arr, rowvar=False)
    return mu, sigma

def calculate_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """计算FID分数"""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    
    # 计算sqrt(sigma1 * sigma2)
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # 数值误差可能产生虚部
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

def calculate_lpips_score(img1, img2, lpips_model, device='cuda'):
    """计算LPIPS分数"""
    # 转换为tensor并归一化到[-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    img1_pil = Image.fromarray(img1)
    img2_pil = Image.fromarray(img2)
    
    img1_tensor = transform(img1_pil).unsqueeze(0).to(device)
    img2_tensor = transform(img2_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        dist = lpips_model(img1_tensor, img2_tensor)
    
    return dist.item()

def get_sorted_image_pairs(results_dir, gt_dir, results_pattern='%04d.png', gt_names=None):
    """
    按顺序匹配结果图片和GT图片
    
    Args:
        results_dir: 生成结果目录
        gt_dir: GT目录
        results_pattern: 结果文件名格式 (例如: '%04d.png' -> 0001.png, 0002.png)
        gt_names: GT文件名列表(不含扩展名),按顺序 (例如: ['1', '111', '145', ...])
    
    Returns:
        pairs: [(result_path, gt_path), ...]
    """
    # 获取所有结果文件
    result_files = sorted([f for f in os.listdir(results_dir) if f.endswith('.png')])
    
    # 如果没有提供GT名称,尝试从GT目录获取
    if gt_names is None:
        gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.png')])
        gt_names = [os.path.splitext(f)[0] for f in gt_files]
    
    # 匹配配对
    pairs = []
    for i, result_file in enumerate(result_files):
        if i < len(gt_names):
            result_path = os.path.join(results_dir, result_file)
            gt_path = os.path.join(gt_dir, f'{gt_names[i]}.png')
            
            if not os.path.exists(gt_path):
                print(f"Warning: GT file not found: {gt_path}")
                continue
            
            pairs.append((result_path, gt_path))
    
    return pairs

def main():
    parser = argparse.ArgumentParser(description='Evaluate image quality metrics')
    parser.add_argument('--results_dir', type=str, default='offical_results',
                        help='Directory containing generated results')
    parser.add_argument('--gt_dir', type=str, default='test_dataset/eval15/high',
                        help='Directory containing ground truth images')
    parser.add_argument('--gt_names', type=str, default=None,
                        help='Comma-separated GT filenames (without extension), e.g., "1,111,145,189"')
    parser.add_argument('--output_file', type=str, default='evaluation_results.txt',
                        help='Output file for evaluation results')
    parser.add_argument('--skip_fid', action='store_true',
                        help='Skip FID calculation (requires InceptionV3)')
    parser.add_argument('--skip_lpips', action='store_true',
                        help='Skip LPIPS calculation (requires lpips package)')
    parser.add_argument('--skip_loe', action='store_true',
                        help='Skip LOE calculation')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of best/worst images to display')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 解析GT名称
    gt_names = None
    if args.gt_names:
        gt_names = [name.strip() for name in args.gt_names.split(',')]
        print(f"Using provided GT names: {gt_names[:5]}..." if len(gt_names) > 5 else f"Using provided GT names: {gt_names}")
    
    # 获取图像配对
    print("Matching image pairs...")
    pairs = get_sorted_image_pairs(args.results_dir, args.gt_dir, gt_names=gt_names)
    
    if len(pairs) == 0:
        print("Error: No valid image pairs found!")
        return
    
    print(f"\nFound {len(pairs)} image pairs:")
    print("-" * 80)
    for i, (result_path, gt_path) in enumerate(pairs, 1):
        result_name = os.path.basename(result_path)
        gt_name = os.path.basename(gt_path)
        print(f"  {i:2d}. {result_name} <-> {gt_name}")
    print("-" * 80)
    
    # 初始化LPIPS模型
    lpips_model = None
    if not args.skip_lpips:
        try:
            lpips_model = lpips.LPIPS(net='alex').to(device)
            print("LPIPS model loaded (AlexNet)")
        except Exception as e:
            print(f"Warning: Could not load LPIPS model: {e}")
            args.skip_lpips = True
    
    # 初始化InceptionV3用于FID
    inception_model = None
    if not args.skip_fid:
        try:
            from torchvision.models import inception_v3
            inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
            inception_model.fc = torch.nn.Identity()
            inception_model.eval()
            print("InceptionV3 model loaded for FID")
        except Exception as e:
            print(f"Warning: Could not load InceptionV3 model: {e}")
            args.skip_fid = True
    
    print("-" * 80)
    
    # 计算逐图像指标
    psnr_values = []
    ssim_values = []
    mae_values = []
    lpips_values = []
    loe_values = []
    
    # 存储每张图片的详细信息
    image_metrics = []
    
    print("Calculating per-image metrics...")
    for result_path, gt_path in tqdm(pairs):
        try:
            result_img = load_image(result_path)
            gt_img = load_image(gt_path)
            
            # PSNR
            psnr = calculate_psnr(result_img, gt_img)
            psnr_values.append(psnr)
            
            # SSIM
            ssim = calculate_ssim(result_img, gt_img)
            ssim_values.append(ssim)
            
            # MAE
            mae = calculate_mae(result_img, gt_img)
            mae_values.append(mae)
            
            # LPIPS
            lpips_score = None
            if lpips_model is not None:
                lpips_score = calculate_lpips_score(result_img, gt_img, lpips_model, device)
                lpips_values.append(lpips_score)
            
            # LOE
            loe = None
            if not args.skip_loe:
                loe = calculate_loe(result_img, gt_img)
                loe_values.append(loe)
            
            # 记录每张图片的指标
            image_metrics.append({
                'result_name': os.path.basename(result_path),
                'gt_name': os.path.basename(gt_path),
                'psnr': psnr,
                'ssim': ssim,
                'mae': mae,
                'lpips': lpips_score,
                'loe': loe
            })
        
        except Exception as e:
            print(f"Error processing {os.path.basename(result_path)}: {e}")
            continue
    
    # 计算FID
    fid_score = None
    if not args.skip_fid and inception_model is not None:
        print("Calculating FID score...")
        try:
            result_paths = [p[0] for p in pairs]
            gt_paths = [p[1] for p in pairs]
            
            mu1, sigma1 = calculate_activation_statistics(result_paths, inception_model, device=device)
            mu2, sigma2 = calculate_activation_statistics(gt_paths, inception_model, device=device)
            fid_score = calculate_fid(mu1, sigma1, mu2, sigma2)
        except Exception as e:
            print(f"Error calculating FID: {e}")
            import traceback
            traceback.print_exc()
    
    # 找出最好和最差的图片
    top_k = min(args.top_k, len(image_metrics))
    sorted_by_psnr = sorted(image_metrics, key=lambda x: x['psnr'], reverse=True)
    sorted_by_ssim = sorted(image_metrics, key=lambda x: x['ssim'], reverse=True)
    sorted_by_mae = sorted(image_metrics, key=lambda x: x['mae'])
    
    best_psnr = sorted_by_psnr[:top_k]
    worst_psnr = sorted_by_psnr[-top_k:][::-1]
    best_ssim = sorted_by_ssim[:top_k]
    worst_ssim = sorted_by_ssim[-top_k:][::-1]
    best_mae = sorted_by_mae[:top_k]
    worst_mae = sorted_by_mae[-top_k:][::-1]
    
    # 输出结果
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"Total images evaluated: {len(psnr_values)}")
    print("-" * 80)
    print(f"PSNR  : {np.mean(psnr_values):.4f} ± {np.std(psnr_values):.4f} dB")
    print(f"SSIM  : {np.mean(ssim_values):.4f} ± {np.std(ssim_values):.4f}")
    print(f"MAE   : {np.mean(mae_values):.4f} ± {np.std(mae_values):.4f} (lower is better)")
    
    if lpips_values:
        print(f"LPIPS : {np.mean(lpips_values):.4f} ± {np.std(lpips_values):.4f} (lower is better)")
    
    if loe_values:
        print(f"LOE   : {np.mean(loe_values):.4f} ± {np.std(loe_values):.4f} % (lower is better)")
    
    if fid_score is not None:
        print(f"FID   : {fid_score:.4f}")
    
    # 输出最佳/最差图片
    print("\n" + "=" * 80)
    print(f"TOP {top_k} BEST IMAGES BY PSNR")
    print("=" * 80)
    for i, img in enumerate(best_psnr, 1):
        print(f"{i}. {img['result_name']} <-> {img['gt_name']}")
        print(f"   PSNR: {img['psnr']:.4f} dB, SSIM: {img['ssim']:.4f}, MAE: {img['mae']:.4f}")
    
    print("\n" + "=" * 80)
    print(f"TOP {top_k} WORST IMAGES BY PSNR")
    print("=" * 80)
    for i, img in enumerate(worst_psnr, 1):
        print(f"{i}. {img['result_name']} <-> {img['gt_name']}")
        print(f"   PSNR: {img['psnr']:.4f} dB, SSIM: {img['ssim']:.4f}, MAE: {img['mae']:.4f}")
    
    print("\n" + "=" * 80)
    print(f"TOP {top_k} BEST IMAGES BY SSIM")
    print("=" * 80)
    for i, img in enumerate(best_ssim, 1):
        print(f"{i}. {img['result_name']} <-> {img['gt_name']}")
        print(f"   SSIM: {img['ssim']:.4f}, PSNR: {img['psnr']:.4f} dB, MAE: {img['mae']:.4f}")
    
    print("=" * 80)
    
    # 保存结果到文件
    output_path = os.path.join(args.results_dir, args.output_file)
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("EVALUATION RESULTS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Results directory: {args.results_dir}\n")
        f.write(f"GT directory: {args.gt_dir}\n")
        f.write(f"Total images evaluated: {len(psnr_values)}\n")
        f.write("-" * 80 + "\n")
        f.write(f"PSNR  : {np.mean(psnr_values):.4f} ± {np.std(psnr_values):.4f} dB\n")
        f.write(f"SSIM  : {np.mean(ssim_values):.4f} ± {np.std(ssim_values):.4f}\n")
        f.write(f"MAE   : {np.mean(mae_values):.4f} ± {np.std(mae_values):.4f} (lower is better)\n")
        
        if lpips_values:
            f.write(f"LPIPS : {np.mean(lpips_values):.4f} ± {np.std(lpips_values):.4f} (lower is better)\n")
        
        if loe_values:
            f.write(f"LOE   : {np.mean(loe_values):.4f} ± {np.std(loe_values):.4f} % (lower is better)\n")
        
        if fid_score is not None:
            f.write(f"FID   : {fid_score:.4f}\n")
        
        # 写入最佳/最差图片
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"TOP {top_k} BEST IMAGES BY PSNR\n")
        f.write("=" * 80 + "\n")
        for i, img in enumerate(best_psnr, 1):
            f.write(f"{i}. {img['result_name']} <-> {img['gt_name']}\n")
            f.write(f"   PSNR: {img['psnr']:.4f} dB, SSIM: {img['ssim']:.4f}, MAE: {img['mae']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"TOP {top_k} WORST IMAGES BY PSNR\n")
        f.write("=" * 80 + "\n")
        for i, img in enumerate(worst_psnr, 1):
            f.write(f"{i}. {img['result_name']} <-> {img['gt_name']}\n")
            f.write(f"   PSNR: {img['psnr']:.4f} dB, SSIM: {img['ssim']:.4f}, MAE: {img['mae']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"TOP {top_k} BEST IMAGES BY SSIM\n")
        f.write("=" * 80 + "\n")
        for i, img in enumerate(best_ssim, 1):
            f.write(f"{i}. {img['result_name']} <-> {img['gt_name']}\n")
            f.write(f"   SSIM: {img['ssim']:.4f}, PSNR: {img['psnr']:.4f} dB, MAE: {img['mae']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"TOP {top_k} BEST IMAGES BY MAE\n")
        f.write("=" * 80 + "\n")
        for i, img in enumerate(best_mae, 1):
            f.write(f"{i}. {img['result_name']} <-> {img['gt_name']}\n")
            f.write(f"   MAE: {img['mae']:.4f}, PSNR: {img['psnr']:.4f} dB, SSIM: {img['ssim']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Per-image results:\n")
        f.write("-" * 80 + "\n")
        for img in image_metrics:
            f.write(f"{img['result_name']} <-> {img['gt_name']}: PSNR={img['psnr']:.4f}, SSIM={img['ssim']:.4f}, MAE={img['mae']:.4f}")
            if img['lpips'] is not None:
                f.write(f", LPIPS={img['lpips']:.4f}")
            if img['loe'] is not None:
                f.write(f", LOE={img['loe']:.4f}%")
            f.write("\n")
    
    print(f"\nResults saved to: {output_path}")

if __name__ == "__main__":
    main()