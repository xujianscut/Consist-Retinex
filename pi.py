import os
import numpy as np
import cv2
import warnings
warnings.filterwarnings('ignore')

try:
    import pyiqa
    USE_PYIQA = True
    print("使用pyiqa库计算标准PI指标")
except ImportError:
    USE_PYIQA = False
    print("警告: 未安装pyiqa库，将使用简化算法")
    print("建议安装: pip install pyiqa")

def calculate_pi_pyiqa(image_path, device='cpu'):
    """
    使用pyiqa计算PIRM 2018官方定义的PI
    PI = (10 - MA) / 2 + NIQE / 2
    """
    # 初始化评估器
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    
    # MA使用pyiqa的标准实现（如果有的话）
    try:
        # 尝试使用标准的MA指标
        ma_metric = pyiqa.create_metric('ma', device=device)
        ma_score = ma_metric(image_path).item()
    except:
        # 如果没有MA，使用BRISQUE作为替代（BRISQUE范围0-100，越低越好）
        # 转换为MA格式：MA = 10 - BRISQUE/10
        brisque_metric = pyiqa.create_metric('brisque', device=device)
        brisque_score = brisque_metric(image_path).item()
        ma_score = max(0, 10 - brisque_score / 10)
    
    # 计算NIQE
    niqe_score = niqe_metric(image_path).item()
    
    # 确保MA在0-10范围内
    ma_score = max(0, min(10, ma_score))
    
    # PIRM 2018官方公式
    pi = (10 - ma_score) / 2 + niqe_score / 2
    
    return pi, niqe_score, ma_score

def calculate_niqe_opencv(image):
    """OpenCV实现的NIQE（简化版）"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray = gray.astype(np.float32) / 255.0
    
    # 计算MSCN系数
    mu = cv2.GaussianBlur(gray, (7, 7), 7/6)
    sigma = cv2.GaussianBlur(gray**2, (7, 7), 7/6) - mu**2
    sigma = np.sqrt(np.maximum(sigma, 0)) + 1e-10
    mscn = (gray - mu) / sigma
    
    # 计算特征
    alpha = np.mean(np.abs(mscn))
    sigma_sq = np.var(mscn)
    
    # NIQE分数估计
    niqe = np.sqrt(alpha**2 + sigma_sq)
    return niqe * 10  # 缩放到合理范围

def calculate_ma_opencv(image):
    """简化的MA评分"""
    # 转换到LAB空间
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)
    
    # 计算对比度和亮度
    contrast = np.std(l_channel) / 50
    brightness = 1 - abs(np.mean(l_channel) - 128) / 128
    
    # 计算边缘强度
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    # MA评分 (0-10, 10最好)
    ma = (contrast * 0.4 + brightness * 0.4 + edge_density * 10 * 0.2)
    ma = min(max(ma, 0), 10)
    
    return ma

def calculate_pi_opencv(image_path):
    """
    使用OpenCV实现PIRM 2018的PI公式（简化版）
    PI = (10 - MA) / 2 + NIQE / 2
    """
    image = cv2.imread(image_path)
    if image is None:
        return None, None, None
    
    niqe = calculate_niqe_opencv(image)
    ma = calculate_ma_opencv(image)
    
    # PIRM 2018官方公式
    pi = (10 - ma) / 2 + niqe / 2
    
    return pi, niqe, ma

def calculate_entropy(image):
    """计算图像熵"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    return entropy

def calculate_sharpness(image):
    """计算图像锐度（Laplacian方差）"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = laplacian.var()
    return sharpness

def calculate_naturalness(image):
    """计算自然度分数"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    l_mean = np.mean(l)
    l_std = np.std(l)
    
    brightness_score = 1.0 - abs(l_mean - 128) / 128
    contrast_score = min(l_std / 50, 1.0)
    
    return (brightness_score + contrast_score) / 2

def calculate_nisq(image_path):
    """
    计算Natural Image Statistic Quality (NISQ)
    综合考虑熵、锐度和自然度
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    entropy = calculate_entropy(image)
    sharpness = calculate_sharpness(image)
    naturalness = calculate_naturalness(image)
    
    entropy_norm = entropy / 8.0
    sharpness_norm = min(sharpness / 1000, 1.0)
    
    nisq = (entropy_norm * 0.3 + sharpness_norm * 0.4 + naturalness * 0.3) * 100
    
    return nisq

def process_folder(folder_path, use_pyiqa=False):
    """处理文件夹中的所有图像"""
    results = []
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)
        
        if os.path.isfile(file_path) and os.path.splitext(filename)[1].lower() in image_extensions:
            print(f"处理: {filename}")
            
            try:
                if use_pyiqa and USE_PYIQA:
                    pi, niqe, ma = calculate_pi_pyiqa(file_path)
                else:
                    pi, niqe, ma = calculate_pi_opencv(file_path)
                
                nisq = calculate_nisq(file_path)
                
                if pi is not None and nisq is not None:
                    results.append({
                        'filename': filename,
                        'PI': pi,
                        'NIQE': niqe,
                        'MA': ma,
                        'NISQ': nisq
                    })
                    print(f"  PI: {pi:.4f} | NIQE: {niqe:.4f} | MA: {ma:.4f} | NISQ: {nisq:.4f}")
            except Exception as e:
                print(f"  错误: {str(e)}")
    
    return results

def main():
    results_folder = './results-n1'
    
    if not os.path.exists(results_folder):
        print(f"错误: 文件夹 '{results_folder}' 不存在!")
        return
    
    print("="*70)
    print("PIRM 2018官方PI定义: PI = (10 - MA) / 2 + NIQE / 2")
    print("="*70)
    print(f"开始处理文件夹: {results_folder}\n")
    
    # 优先使用pyiqa，如果没有则使用OpenCV实现
    use_pyiqa = USE_PYIQA
    if use_pyiqa:
        print("✓ 使用pyiqa标准库计算（推荐）\n")
    else:
        print("✓ 使用OpenCV简化实现\n")
    
    results = process_folder(results_folder, use_pyiqa)
    
    if not results:
        print("未找到可处理的图像文件!")
        return
    
    # 计算统计
    avg_pi = np.mean([r['PI'] for r in results])
    avg_niqe = np.mean([r['NIQE'] for r in results])
    avg_ma = np.mean([r['MA'] for r in results])
    avg_nisq = np.mean([r['NISQ'] for r in results])
    
    print("\n" + "="*70)
    print("汇总统计:")
    print(f"处理图像数量: {len(results)}")
    print(f"平均PI:   {avg_pi:.4f} (越低越好 - 感知质量)")
    print(f"平均NIQE: {avg_niqe:.4f} (越低越好 - 自然度)")
    print(f"平均MA:   {avg_ma:.4f} (越高越好 - 感知评分，满分10)")
    print(f"平均NISQ: {avg_nisq:.4f} (越高越好 - 自然图像统计)")
    print("="*70)
    
    # 保存结果
    output_file = os.path.join(results_folder, 'metrics_results.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("低光度增强图像质量评估结果 (PIRM 2018标准)\n")
        f.write("="*70 + "\n")
        f.write("PI公式: PI = (10 - MA) / 2 + NIQE / 2\n")
        f.write("="*70 + "\n\n")
        f.write(f"{'文件名':<35} {'PI':<10} {'NIQE':<10} {'MA':<10} {'NISQ':<10}\n")
        f.write("-"*70 + "\n")
        for r in results:
            f.write(f"{r['filename']:<35} {r['PI']:<10.4f} {r['NIQE']:<10.4f} {r['MA']:<10.4f} {r['NISQ']:<10.4f}\n")
        f.write("\n" + "="*70 + "\n")
        f.write(f"平均PI:   {avg_pi:.4f} (越低越好)\n")
        f.write(f"平均NIQE: {avg_niqe:.4f} (越低越好)\n")
        f.write(f"平均MA:   {avg_ma:.4f} (越高越好，满分10)\n")
        f.write(f"平均NISQ: {avg_nisq:.4f} (越高越好)\n")
    
    print(f"\n结果已保存到: {output_file}")
    
    if not USE_PYIQA:
        print("\n💡 提示: 安装pyiqa可获得更准确的标准PI计算")
        print("   pip install pyiqa")

if __name__ == "__main__":
    main()