import cv2
import numpy as np
import os
import argparse
from tqdm import tqdm

def load_image(path):
    """加载图片并转换为RGB"""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def calculate_psnr(img1, img2):
    """计算PSNR"""
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def fuse_images(G_R, G_L, use_gtmeans=False, gt_img=None):
    """融合 R 和 L 分量
    
    Args:
        G_R: 增强后的反射分量 (RGB图像)
        G_L: 增强后的光照分量 (灰度或RGB图像)
        use_gtmeans: 是否使用GT均值调整
        gt_img: Ground Truth图像(如果use_gtmeans=True)
    
    Returns:
        融合后的图像
    """
    # 确保 G_L 是单通道
    if len(G_L.shape) == 3:
        G_L = np.mean(G_L, axis=2)
    
    # 归一化到 [0, 1]
    G_R_norm = G_R.astype(np.float32) / 255.0
    G_L_norm = G_L.astype(np.float32) / 255.0
    
    # 扩展 L 到三通道
    G_L_norm_3ch = np.stack([G_L_norm, G_L_norm, G_L_norm], axis=2)
    
    # 融合: I = R * L
    fused = G_R_norm * G_L_norm_3ch
    
    # 转回 [0, 255]
    result = (fused * 255.0).astype(np.uint8)
    
    # GT均值调整
    if use_gtmeans and gt_img is not None:
        gt_mean = np.mean(gt_img)
        pred_mean = np.mean(result)
        if pred_mean > 0:
            result = (result * gt_mean / pred_mean).astype(np.uint8)
        result = np.clip(result, 0, 255)
    
    return result

def main():
    parser = argparse.ArgumentParser(description='Fuse RDA and IDA results')
    parser.add_argument('--rda_dir', type=str, default='rda_v',
                        help='Directory containing RDA enhanced results')
    parser.add_argument('--ida_dir', type=str, default='ida_v',
                        help='Directory containing IDA enhanced results')
    parser.add_argument('--output_dir', type=str, default='results-v',
                        help='Directory to save fused results')
    parser.add_argument('--gt_dir', type=str, default='test_dataset/Nikon/high',
                        help='Directory containing ground truth images (optional)')
    parser.add_argument('--use_gtmeans', action='store_true',
                        help='Adjust fused image using GT mean value')
    parser.add_argument('--rda_suffix', type=str, default='_enhanced.png',
                        help='Suffix for RDA images (default: _enhanced.png)')
    parser.add_argument('--ida_suffix', type=str, default='_enhanced.png',
                        help='Suffix for IDA images (default: _enhanced.png)')
    parser.add_argument('--gt_suffix', type=str, default='.png',
                        help='Suffix for GT images (default: .png)')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 获取所有RDA文件
    rda_files = sorted([f for f in os.listdir(args.rda_dir) 
                        if f.endswith(args.rda_suffix)])
    
    if len(rda_files) == 0:
        print(f"No RDA files found with suffix '{args.rda_suffix}' in {args.rda_dir}")
        return
    
    print(f"Found {len(rda_files)} RDA images")
    print(f"RDA directory: {args.rda_dir}")
    print(f"IDA directory: {args.ida_dir}")
    print(f"Output directory: {args.output_dir}")
    print("-" * 50)
    
    avg_psnr = 0.0
    psnr_count = 0
    success_count = 0
    
    # 处理每个图像
    for rda_file in tqdm(rda_files, desc="Fusing images"):
        # 获取基础名称
        base_name = rda_file.replace(args.rda_suffix, '')
        
        # 构建文件路径
        rda_path = os.path.join(args.rda_dir, rda_file)
        ida_file = base_name + args.ida_suffix
        ida_path = os.path.join(args.ida_dir, ida_file)
        
        # 检查IDA文件是否存在
        if not os.path.exists(ida_path):
            print(f"Warning: IDA file not found: {ida_path}")
            continue
        
        try:
            # 加载图像
            G_R = load_image(rda_path)  # RGB
            G_L = load_image(ida_path)  # 可能是RGB或灰度
            
            # 加载GT（如果有）
            gt_img = None
            if args.gt_dir:
                gt_file = base_name + args.gt_suffix
                gt_path = os.path.join(args.gt_dir, gt_file)
                if os.path.exists(gt_path):
                    gt_img = load_image(gt_path)
            
            # 融合
            fused = fuse_images(G_R, G_L, args.use_gtmeans, gt_img)
            
            # 保存结果
            output_path = os.path.join(args.output_dir, f'{base_name}.png')
            cv2.imwrite(output_path, cv2.cvtColor(fused, cv2.COLOR_RGB2BGR))
            
            # 计算PSNR
            if gt_img is not None:
                psnr = calculate_psnr(fused, gt_img)
                avg_psnr += psnr
                psnr_count += 1
            
            success_count += 1
            
        except Exception as e:
            print(f"Error processing {base_name}: {str(e)}")
            continue
    
    # 打印统计
    print("-" * 50)
    print(f"Successfully fused: {success_count}/{len(rda_files)} images")
    if psnr_count > 0:
        avg_psnr = avg_psnr / psnr_count
        print(f"Average PSNR: {avg_psnr:.4f} dB")
    print(f"Results saved to: {args.output_dir}")
    
    # 保存metrics
    with open(os.path.join(args.output_dir, 'fusion_metrics.txt'), 'w') as f:
        f.write(f"Total images: {success_count}\n")
        if psnr_count > 0:
            f.write(f"Average PSNR: {avg_psnr:.4f} dB\n")
        f.write(f"GT means adjustment: {args.use_gtmeans}\n")

if __name__ == "__main__":
    main()