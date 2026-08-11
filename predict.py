import os
import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import segmentation_models_pytorch as smp

# =====================================================================
# 1. 全局配置核心参数
# =====================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_WEIGHTS = "best_flood_model_epoch_50.pth"  # 训练好的预训练权重
DATASET_PATH = r"G:\code\schoolnet\net\Dataset_Cleaned"  # 标准化数据集路径
OUTPUT_RESULT_DIR = r"G:\code\schoolnet\net\Prediction_Results"  # 结果输出路径

os.makedirs(OUTPUT_RESULT_DIR, exist_ok=True)

# 核心图像预处理流（必须与训练时的数据集完全一致）
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# =====================================================================
# 2. 高清自适应水深估计与风险评级引擎 (HD Rule Engine)
# =====================================================================
def estimate_flood_metrics_hd(mask_binary, overlay_img):
    """
    核心规则推理引擎：根据 AI 遮罩占比估算绝对水深，并渲染高清动态警报看板
    """
    orig_h, orig_w, _ = overlay_img.shape

    # 计算积水像素在画面中的宏观占比
    total_pixels = mask_binary.size
    flood_pixels = np.sum(mask_binary)
    flood_ratio = (flood_pixels / total_pixels) * 100

    # 规则映射链
    if flood_ratio < 4.0:
        depth = int(flood_ratio * 1.5)  # 局部浅水
        risk_level = "LOW (GREEN)"
        color = (0, 255, 0)  # 绿色
        suggestion = "Suggestion: Wet road surface. Drive safely."
    elif flood_ratio < 22.0:
        depth = int(6 + (flood_ratio - 4) * 0.7)  # 中度积水
        risk_level = "MEDIUM (YELLOW)"
        color = (0, 255, 255)  # 黄色
        suggestion = "Suggestion: Water accumulation. Cars use caution."
    else:
        depth = int(18 + (flood_ratio - 22) * 0.5)  # 严重洪涝
        risk_level = "HIGH (RED)"
        color = (0, 0, 255)  # 红色
        suggestion = "DANGER: Deep Water! Sedans may stall. AVOID PASSING."

    # 根据分辨率动态调整看板UI尺寸
    banner_h = int(orig_h * 0.12)
    font_scale = (orig_w / 800.0) * 0.7
    thickness_1 = max(1, int(font_scale * 2.0))
    thickness_2 = max(1, int(font_scale * 1.5))

    # 绘制半透明黑色背景看板
    canvas = overlay_img.copy()
    cv2.rectangle(canvas, (0, 0), (orig_w, banner_h), (0, 0, 0), -1)
    cv2.addWeighted(canvas, 0.6, overlay_img, 0.4, 0, dst=overlay_img)

    # 写入实时的结构化评级指标
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(overlay_img, f"Depth: ~{depth} cm  |  Risk: {risk_level}",
                (int(orig_w * 0.02), int(banner_h * 0.42)), font, font_scale, color, thickness_1, cv2.LINE_AA)
    cv2.putText(overlay_img, suggestion,
                (int(orig_w * 0.02), int(banner_h * 0.82)), font, font_scale * 0.85, (255, 255, 255), thickness_2,
                cv2.LINE_AA)

    return overlay_img, depth, risk_level, flood_ratio


# =====================================================================
# 3. 核心推理流管线 (Inference Pipeline)
# =====================================================================
def predict_single_image(model, img_path):
    """
    输入任意单张图片路径，自动完成AI识别、深度测算及全高清渲染
    """
    # 1. 载入原始高清图像
    original_image = cv2.imread(img_path)
    if original_image is None:
        raise FileNotFoundError(f"无法读取图片: {img_path}")
    orig_h, orig_w, _ = original_image.shape

    # 2. 将图片转换为模型所需的标准的 Tensor
    pil_img = Image.open(img_path).convert("RGB")
    input_tensor = IMG_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)

    # 3. 模型前向推理
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        pred_mask_binary = (pred_mask > 0.5).astype(np.uint8)

    # 4. 遮罩空间自适应放大 (Nearest Neighbor保证边界精准)
    pred_mask_hd = cv2.resize(pred_mask_binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    # 5. 特效融合：叠加40%透明度的蓝色积水层
    blue_layer = np.zeros_like(original_image)
    blue_layer[:, :] = [255, 0, 0]
    water_mask_colored = cv2.bitwise_and(blue_layer, blue_layer, mask=pred_mask_hd)
    overlay_result = cv2.addWeighted(original_image, 1.0, water_mask_colored, 0.4, 0)

    # 6. 载入看板渲染逻辑
    final_image, depth, risk, ratio = estimate_flood_metrics_hd(pred_mask_hd, overlay_result)

    return original_image, final_image, depth, risk, ratio


# =====================================================================
# 4. 主程序入口
# =====================================================================
if __name__ == "__main__":
    print(f"正在初始化深度学习模型后端...")

    # 初始化网络架构
    model = smp.DeepLabV3Plus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1
    ).to(DEVICE)

    # 加载权重
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"未找到核心权重文件: {MODEL_WEIGHTS}，请确保其在当前运行目录下。")
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()
    print("🎉 自动识别系统核心大脑激活成功！")

    # =================================================================
    # 【运行模式配置】
    # 模式 A (Dataset模式)：直接抽取你清洗好的验证集图片进行精准度比对
    # 模式 B (自由输入模式)：直接指定电脑上的任意一张新图片进行测试
    # =================================================================
    RUN_MODE = "A"  # 可选 "A" 或 "B"

    if RUN_MODE == "A":
        from Dataset import FloodDataset

        val_dataset = FloodDataset(DATASET_PATH, split='val')

        test_idx = 10  # 图像索引
        img_name = val_dataset.img_names[test_idx]
        target_img_path = os.path.join(DATASET_PATH, 'val', 'images', img_name)
        _, mask_tensor = val_dataset[test_idx]

        # 运行推理
        raw_img, out_img, d, r, p = predict_single_image(model, target_img_path)

        # 结果保存
        save_path = os.path.join(OUTPUT_RESULT_DIR, f"dataset_result_{img_name}")
        cv2.imwrite(save_path, out_img)

        # 可视化大屏
        plt.figure(figsize=(16, 6), dpi=120)
        plt.subplot(1, 3, 1)
        plt.title("1. CCTV Real-time Roadway", fontsize=10, fontweight='bold')
        plt.imshow(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.title("2. Ground Truth Mask (Standard)", fontsize=10, fontweight='bold')
        plt.imshow(mask_tensor.numpy(), cmap='gray')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.title("3. AI Automated Decision System (HD)", fontsize=10, fontweight='bold')
        plt.imshow(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.tight_layout()

        print(f"📊 [数据集模式报告]: 面积比: {p:.2f}% | 测算深度: {d} cm | 状态: {r}")
        plt.show()

    elif RUN_MODE == "B":
        # 样例：只需指定任意一张图片，系统即可对其进行积水与深度识别
        target_img_path = r"G:\code\schoolnet\net\Dataset_Cleaned\val\images\image_10.JPG"

        raw_img, out_img, d, r, p = predict_single_image(model, target_img_path)

        save_path = os.path.join(OUTPUT_RESULT_DIR, "custom_test_result.jpg")
        cv2.imwrite(save_path, out_img)
        print(f"💾 自由测试完成！高清渲染图已存入: {save_path}")
        print(f"📊 [外部模式报告]: 面积比: {p:.2f}% | 测算深度: {d} cm | 状态: {r}")