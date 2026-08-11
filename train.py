import torch
import torch.nn as nn
from torch.utils.data import DataLoader
# 如果没有安装，请先在终端运行: pip install segmentation_models_pytorch
import segmentation_models_pytorch as smp
from Dataset import FloodDataset  # 导入你刚刚测试成功的Dataset

# ================= 1. 超参数配置 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 3e-4
DATASET_PATH = r"G:\code\schoolnet\net\Dataset_Cleaned"

print(f"当前训练设备: {DEVICE}")

# ================= 2. 加载数据线 =================
train_dataset = FloodDataset(DATASET_PATH, split='train')
val_dataset = FloodDataset(DATASET_PATH, split='val')

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ================= 3. 定义效果最好的网络模型 =================
# 我们采用 DeepLabV3+ 架构，配合在 ImageNet 上预训练过的 efficientnet-b4 骨干网络
model = smp.DeepLabV3Plus(
    encoder_name="efficientnet-b4",  # 强大的特征提取器
    encoder_weights="imagenet",  # 加载预训练权重（效果最好的关键！）
    in_channels=3,  # 输入RGB三通道
    classes=1  # 输出1个通道（0背景，1积水，用Sigmoid激活）
).to(DEVICE)

# ================= 4. 配置高端损失函数与优化器 =================
# 道路积水面积通常不固定，使用单死板的交叉熵效果不好。
# 这里采用“Dice损失 + BCE损失”的复合魔改版，专门对付不规则边缘和类别不平衡。
criterion_bce = nn.BCEWithLogitsLoss()
criterion_dice = smp.losses.DiceLoss(mode='binary')

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
# 学习率动态衰减，防止训练后期震荡
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ================= 5. 核心训练循环 =================
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for images, masks in train_loader:
        images = images.to(DEVICE)
        # 将 mask 转换为 float 并在通道维加上 1，匹配模型输出
        masks = masks.to(DEVICE).float().unsqueeze(1)

        # 前向传播
        outputs = model(images)

        # 复合损失计算
        loss = criterion_bce(outputs, masks) + criterion_dice(outputs, masks)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    scheduler.step()

    # 打印每个 Epoch 的战果
    avg_train_loss = train_loss / len(train_loader)
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] - Train Loss: {avg_train_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")

    # 每 10 个 Epoch 保存一次“最强形态”权重
    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f"best_flood_model_epoch_{epoch + 1}.pth")
        print(f"👉 已将当前最佳模型权重保存至本地！")