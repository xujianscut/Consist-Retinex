import numpy as np
from PIL import Image
from PIL import ImageEnhance
from torch.utils.data import Dataset
import random
import data.util as Util
import matplotlib.pyplot as plt
import torch
import os


class Dark_Dataset(Dataset):
    def __init__(self, dataroot, resolution=256, split='train', data_len=20):
        self.resolution = resolution
        self.data_len = data_len
        self.split = split

        # 获取所有路径
        low_paths = Util.get_paths_from_images('{}/low'.format(dataroot))
        high_paths = Util.get_paths_from_images('{}/high'.format(dataroot))
        R_ref_paths = Util.get_paths_from_images('{}/R'.format(dataroot))
        gt_paths = Util.get_paths_from_images('{}/gt'.format(dataroot))

        # ===== 关键修复：按文件名匹配对应关系 =====
        self.low_path, self.high_path, self.R_ref_path, self.gt_path = self._match_file_pairs(
            low_paths, high_paths, R_ref_paths, gt_paths
        )
        
        self.dataset_len = len(self.high_path)
        
        print(f"[Dataset] Matched {self.dataset_len} image pairs")
        print(f"[Dataset] Sample pair: low={os.path.basename(self.low_path[0])}, "
              f"high={os.path.basename(self.high_path[0])}")

        if self.data_len <= 0:
            self.data_len = self.dataset_len
        else:
            self.data_len = min(self.data_len, self.dataset_len)

    def _match_file_pairs(self, low_paths, high_paths, R_paths, gt_paths):
        """
        根据文件名匹配 low 和 high 图像对
        
        Args:
            low_paths: low 文件夹的所有路径
            high_paths: high 文件夹的所有路径
            R_paths: R 文件夹的所有路径
            gt_paths: gt 文件夹的所有路径
        
        Returns:
            匹配后的 (low, high, R, gt) 路径列表
        """
        # 创建文件名到路径的映射
        def create_name_map(paths):
            name_map = {}
            for path in paths:
                # 跳过 checkpoint 文件
                if '-checkpoint' in path or '.ipynb_checkpoints' in path:
                    continue
                # 提取文件名（不含扩展名）
                filename = os.path.splitext(os.path.basename(path))[0]
                name_map[filename] = path
            return name_map
        
        low_map = create_name_map(low_paths)
        high_map = create_name_map(high_paths)
        R_map = create_name_map(R_paths)
        gt_map = create_name_map(gt_paths)
        
        # 找到所有文件名的交集
        common_names = set(low_map.keys()) & set(high_map.keys()) & set(R_map.keys()) & set(gt_map.keys())
        
        if not common_names:
            raise ValueError("没有找到匹配的文件名！请检查 low/high/R/gt 文件夹中的文件名是否一致")
        
        # 检查是否有缺失的文件
        all_low_names = set(low_map.keys())
        all_high_names = set(high_map.keys())
        
        missing_in_high = all_low_names - all_high_names
        missing_in_low = all_high_names - all_low_names
        
        if missing_in_high:
            print(f"[警告] 以下文件在 low 中存在但在 high 中缺失: {missing_in_high}")
        if missing_in_low:
            print(f"[警告] 以下文件在 high 中存在但在 low 中缺失: {missing_in_low}")
        
        # 按文件名排序并创建匹配的路径列表
        sorted_names = sorted(common_names)
        
        matched_low = [low_map[name] for name in sorted_names]
        matched_high = [high_map[name] for name in sorted_names]
        matched_R = [R_map[name] for name in sorted_names]
        matched_gt = [gt_map[name] for name in sorted_names]
        
        return matched_low, matched_high, matched_R, matched_gt

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        # Ensure index is within bounds of actual dataset
        index = index % self.dataset_len
        
        img_low = Image.open(self.low_path[index]).convert("L")
        img_high = Image.open(self.high_path[index]).convert("L")
        img_R_ref = Image.open(self.R_ref_path[index]).convert("RGB")
        img_gt_ref = Image.open(self.gt_path[index]).convert("RGB")
        
        img_low = img_low.convert("RGB")
        img_high = img_high.convert("RGB")

        [img_LOW, img_HIGH, img_R, img_gt] = Util.transform_augment(
            [img_low, img_high, img_R_ref, img_gt_ref], 
            split=self.split, 
            min_max=(-1, 1)
        )
        
        img_LOW = torch.mean(img_LOW, dim=0, keepdim=True)
        img_HIGH = torch.mean(img_HIGH, dim=0, keepdim=True)

        if self.split == "val":
            img_R = Util.transform_full(img_R_ref, min_max=(-1, 1))
            img_gt = Util.transform_full(img_gt_ref, min_max=(-1, 1))
            path = str(self.low_path[index]).replace("\\", "/")
            name = str(path.split("/")[-1].split(".png")[0])
            return {'high': img_HIGH, 'low': img_LOW, 'Index': index}, name

        return {'high': img_HIGH, 'low': img_LOW, 'Index': index}


# ========== 测试代码：验证文件对应关系 ==========
if __name__ == "__main__":
    # 使用示例
    dataroot = "your_data_path"  # 替换为你的数据路径
    
    try:
        dataset = Dark_Dataset(dataroot, split='train', data_len=-1)
        
        print(f"\n总共匹配到 {len(dataset)} 对图像")
        print("\n前5对文件名:")
        for i in range(min(5, len(dataset))):
            low_name = os.path.basename(dataset.low_path[i])
            high_name = os.path.basename(dataset.high_path[i])
            print(f"  {i}: low={low_name}, high={high_name}")
            
    except Exception as e:
        print(f"错误: {e}")