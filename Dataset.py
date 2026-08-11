import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms


class FloodDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        """
        data_dir: 清洗后的数据集根目录 (G:/code/schoolnet/net/Dataset_Cleaned)
        split: 'train' 或 'val'
        """
        self.img_dir = os.path.join(data_dir, split, 'images')
        self.mask_dir = os.path.join(data_dir, split, 'labels')
        self.img_names = sorted(os.listdir(self.img_dir))
        self.transform = transform

        # 基础图像预处理（缩放到统一大小，比如 256x256 或 512x512）
        self.base_img_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet标准归一化
        ])

        self.base_mask_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST)  # 掩膜缩放必须用邻近插值，防止引入新的像素值
        ])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        # 1. 读取原始彩色图像
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        image = Image.open(img_path).convert("RGB")

        # 2. 读取对应的掩膜（必须用 'L' 模式读成单通道灰度图）
        mask_path = os.path.join(self.mask_dir, self.img_names[idx].replace('.jpg', '.png'))
        mask = Image.open(mask_path).convert("L")

        # 3. 图像预处理
        if self.transform:
            # 如果后续要加数据增强（如翻转、裁剪），图像和掩膜必须同时变换
            pass
        else:
            image = self.base_img_transform(image)
            mask = self.base_mask_transform(mask)

        # 4. 将掩膜转换为张量，并保持 0 和 1 的标签值
        mask = torch.from_numpy(np.array(mask)).long()

        # 兜底保障：有些数据集的标签可能是 0 和 255，这里强制将其归一化为 0 和 1
        if mask.max() > 1:
            mask = (mask > 0).long()

        return image, mask


# ====== 测试代码 ======
if __name__ == "__main__":
    dataset_path = r"G:\code\schoolnet\net\Dataset_Cleaned"
    train_dataset = FloodDataset(dataset_path, split='train')
    print(f"成功加载训练集，样本数量: {len(train_dataset)}")

    # 尝试读取第一张图
    img, mask = train_dataset[0]
    print(f"图像张量形状: {img.shape}")  # 应该是 [3, 256, 256]
    print(f"掩膜张量形状: {mask.shape}")  # 应该是 [256, 256]
    print(f"掩膜包含的类别标签: {torch.unique(mask)}")  # 应该只包含 0 和 1