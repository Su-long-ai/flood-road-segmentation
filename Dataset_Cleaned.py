import os
import shutil
import random
from pathlib import Path

# ================= 配置路径 =================
# 请确保这两个路径指向你电脑上实际的文件夹
IMAGE_DIR = Path(r"G:\code\schoolnet\net\Dataset\images")
LABEL_DIR = Path(r"G:\code\schoolnet\net\Dataset\labels")
OUTPUT_DIR = Path(r"G:\code\schoolnet\net\Dataset_Cleaned")

# 划分比例
TRAIN_RATIO = 0.8

# 创建目标目录结构
for split in ['train', 'val']:
    (OUTPUT_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)

# 获取所有图像编号
# 假设文件名格式为 image_1.JPG, label_1.png
image_files = sorted(list(IMAGE_DIR.glob("image_*.JPG")))
total_count = len(image_files)

# 随机打乱
random.seed(42)  # 固定随机种子，保证每次运行结果一致
random.shuffle(image_files)

# 划分训练集和验证集
train_count = int(total_count * TRAIN_RATIO)
train_files = image_files[:train_count]
val_files = image_files[train_count:]


def copy_and_rename(file_list, split_name):
    for idx, img_path in enumerate(file_list):
        # 提取数字编号，例如从 "image_12.JPG" 中提取 "12"
        img_id = img_path.stem.split('_')[1]

        # 寻找对应的label文件
        label_path = LABEL_DIR / f"label_{img_id}.png"

        if not label_path.exists():
            print(f"警告: 找不到对应的标签文件 {label_path.name}，已跳过。")
            continue

        # 统一命名为 4 位数的标准格式，如 0012.jpg
        new_name = f"{int(img_id):04d}"

        # 复制并重命名图像
        shutil.copy(img_path, OUTPUT_DIR / split_name / 'images' / f"{new_name}.jpg")
        # 复制并重命名标签
        shutil.copy(label_path, OUTPUT_DIR / split_name / 'labels' / f"{new_name}.png")


# 执行复制
print("正在处理训练集...")
copy_and_rename(train_files, 'train')
print("正在处理验证集...")
copy_and_rename(val_files, 'val')
print(f"数据处理完成！全新的规范化数据集已保存在: {OUTPUT_DIR}")