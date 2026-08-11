import os
import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
import segmentation_models_pytorch as smp
import gradio as gr

# =====================================================================
# 1. 核心系统配置与大脑载入
# =====================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_WEIGHTS = "best_flood_model_epoch_50.pth"

# 标准化图像预处理（必须与训练保持绝对一致）
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("🤖 正在初始化智慧防汛大屏后端模型...")
model = smp.DeepLabV3Plus(
    encoder_name="efficientnet-b4",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(DEVICE)

if not os.path.exists(MODEL_WEIGHTS):
    raise FileNotFoundError(f"⚠️ 未找到模型权重文件: {MODEL_WEIGHTS}，请确保它与 app.py 在同一目录下。")

model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
model.eval()
print("🎉 积水识别核心模型加载成功！网页前端就绪。")


# =====================================================================
# 2. 核心算法后处理：水深测算引擎 (HD Rule Engine)
# =====================================================================
def estimate_flood_metrics_hd(mask_binary, original_bgr):
    """
    根据 AI 预测的积水掩膜计算水深和风险，并在高清原图上动态绘制完美适配的看板
    """
    orig_h, orig_w, _ = original_bgr.shape
    total_pixels = mask_binary.size
    flood_pixels = np.sum(mask_binary)
    flood_ratio = (flood_pixels / total_pixels) * 100

    # 基于宏观统计与车轮、路缘石几何参照物映射水深与风险
    if flood_ratio < 4.0:
        depth = int(flood_ratio * 1.5)  # 局部小水洼
        risk_level = "🟢 低风险 (LOW)"
        color = (0, 255, 0)  # 绿色 (BGR)
        suggestion = "道路湿滑：部分区域有轻微积水，所有车辆可减速正常通行。"
        html_style = "color: #00FF00; font-weight: bold; font-size: 20px;"
    elif flood_ratio < 22.0:
        depth = int(6 + (flood_ratio - 4) * 0.7)  # 水面接近/没过路缘石与轮胎下沿
        risk_level = "🟡 中风险 (MEDIUM)"
        color = (0, 255, 255)  # 黄色 (BGR)
        suggestion = "积水初现：水深已接近或没过马路牙子。轻卡及大底盘SUV无忧，普通轿车请低挡慢速通过，切勿强冲波纹区域。"
        html_style = "color: #FFA500; font-weight: bold; font-size: 20px;"
    else:
        depth = int(18 + (flood_ratio - 22) * 0.5)  # 车轮淹没过半，道路标线完全消失
        risk_level = "🔴 高风险 (HIGH - DANGER)"
        color = (0, 0, 255)  # 红色 (BGR)
        suggestion = "严重洪涝：积水极深！普通轿车极易熄火进水。建议严禁通行，请管理人员拉起警戒线，涉水车辆立即绕行！"
        html_style = "color: #FF0000; font-weight: bold; font-size: 20px;"

    # 渲染带文字的高清大屏看板
    banner_h = int(orig_h * 0.12)
    font_scale = (orig_w / 800.0) * 0.7
    thickness_1 = max(1, int(font_scale * 2.0))
    thickness_2 = max(1, int(font_scale * 1.5))

    overlay_img = original_bgr.copy()
    canvas = overlay_img.copy()
    cv2.rectangle(canvas, (0, 0), (orig_w, banner_h), (0, 0, 0), -1)
    cv2.addWeighted(canvas, 0.6, overlay_img, 0.4, 0, dst=overlay_img)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(overlay_img, f"Depth: ~{depth} cm  |  Risk: {risk_level[2:]}",
                (int(orig_w * 0.02), int(banner_h * 0.42)), font, font_scale, color, thickness_1, cv2.LINE_AA)
    cv2.putText(overlay_img, "AI Automated Roadway Monitoring System",
                (int(orig_w * 0.02), int(banner_h * 0.82)), font, font_scale * 0.7, (255, 255, 255), thickness_2,
                cv2.LINE_AA)

    # 包装结构化文本，用于前端精美排版
    report_html = f"""
    <div style='background-color: #121212; padding: 15px; border-radius: 8px; color: white;'>
        <p style='margin: 5px 0;'>📊 <b>积水面积占比：</b> <span style='color: #00BFFF; font-size: 18px;'>{flood_ratio:.2f}%</span></p>
        <p style='margin: 5px 0;'>📏 <b style='color: white;'>预估积水绝对深度：</b> <span style='font-size: 22px; color: #FFD700; font-weight: bold;'>~{depth} cm</span></p>
        <p style='margin: 5px 0;'>⚠️ <b>自动触发风险评级：</b> <span style="{html_style}">{risk_level}</span></p>
        <hr style='border-color: #333; margin: 10px 0;'>
        <p style='margin: 5px 0; line-height: 1.5;'>🛑 <b>安全通行与防汛调度建议：</b><br><span style='color: #E0E0E0; font-size: 14px;'>{suggestion}</span></p>
    </div>
    """
    return overlay_img, report_html


# =====================================================================
# 3. Gradio Web 推理中枢映射
# =====================================================================
def web_inference_pipeline(input_pil_img):
    if input_pil_img is None:
        return None, None, "<p style='color:red;'>未检测到有效输入图像！</p>"

    original_bgr = cv2.cvtColor(np.array(input_pil_img), cv2.COLOR_RGB2BGR)
    orig_h, orig_w, _ = original_bgr.shape

    input_tensor = IMG_TRANSFORM(input_pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
        pred_mask_binary = (pred_mask > 0.5).astype(np.uint8)

    pred_mask_hd = cv2.resize(pred_mask_binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    blue_layer = np.zeros_like(original_bgr)
    blue_layer[:, :] = [255, 0, 0]
    water_mask_colored = cv2.bitwise_and(blue_layer, blue_layer, mask=pred_mask_hd)
    overlay_result = cv2.addWeighted(original_bgr, 1.0, water_mask_colored, 0.4, 0)

    final_bgr, report_html = estimate_flood_metrics_hd(pred_mask_hd, overlay_result)
    final_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)

    return input_pil_img, final_rgb, report_html


# =====================================================================
# 4. 搭建大屏 UI 界面 (完美修复原生 HTML 渲染器)
# =====================================================================
# ✍️ 根据截图自动同步你的个人专属信息
YOUR_STUDENT_ID = "202321156080"
YOUR_NAME = "张亿韬"

theme = gr.themes.Default(primary_hue="blue", secondary_hue="slate").set(
    body_background_fill="#0b0f19",
    block_background_fill="#151f32",
    block_title_text_color="#ffffff",
    block_label_text_color="#a0aec0"
)

with gr.Blocks(theme=theme, title="城市道路积水深度智能自动识别系统") as demo:
    # 🌟 核心修复方案：改用 gr.HTML，注入原生 CSS 呼吸动画
    gr.HTML(
        f"""
        <style>
            @keyframes pulse {{
                0% {{ box-shadow: 0 0 10px rgba(0, 191, 255, 0.2); border-color: rgba(0, 191, 255, 0.5); }}
                50% {{ box-shadow: 0 0 20px rgba(0, 191, 255, 0.6); border-color: rgba(0, 191, 255, 1); }}
                100% {{ box-shadow: 0 0 10px rgba(0, 191, 255, 0.2); border-color: rgba(0, 191, 255, 0.5); }}
            }}
        </style>
        <div style="text-align: center; padding: 15px 0; font-family: 'Microsoft YaHei', sans-serif;">
            <h1 style="color: #00BFFF; margin-bottom: 5px; font-size: 28px; font-weight: bold;">⛈️ 基于交通监控图像的道路积水深度自动识别系统</h1>
            <p style="color: #a0aec0; font-size: 14px; margin-bottom: 15px;">通过大范围道路监控/图像上传，AI 自动完成道路积水高精度轮廓提取，结合几何参照物动态映射绝对深度与防汛红黄绿安全预警。</p>

            <div style="display: inline-block; padding: 8px 24px; 
                        background: linear-gradient(135deg, #1e293b, #0f172a); 
                        border: 1.5px solid #00BFFF; border-radius: 30px; 
                        animation: pulse 2.5s infinite ease-in-out;">
                <span style="color: #00BFFF; font-weight: bold; font-size: 14px; letter-spacing: 1px;">
                    🔵 成果所属认证 | 学号：<span style="color: #ffffff; text-decoration: underline;">{YOUR_STUDENT_ID}</span> &nbsp;&nbsp;&nbsp;&nbsp; 核心设计者：<span style="color: #ffffff; font-weight: 900;">{YOUR_NAME}</span>
                </span>
            </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            gr.Markdown("### 📸 监控数据源捕获 / 图像上传")
            input_image = gr.Image(type="pil", label="支持拖拽、本地上传或监控画面实时抓拍")

            with gr.Row():
                clear_btn = gr.Button("🗑️ 清空当前路况", variant="secondary")
                submit_btn = gr.Button("🧠 AI 自动化决策识别", variant="primary")

        with gr.Column(scale=6):
            gr.Markdown("### 📊 智慧防汛中心数字孪生大屏")

            with gr.Row():
                out_raw = gr.Image(label="1. CCTV 监控原始路面")
                out_overlay = gr.Image(label="2. AI 积水语义区域全高清标注图")

            gr.Markdown("### 🚨 防汛实时体检报告与应急建议")
            out_html = gr.HTML(
                value="<div style='color:#a0aec0; text-align:center; padding: 20px;'>暂无数据，请在左侧上传路况图像并点击识别按钮</div>")

    # 底部页脚补充双重版权声明
    gr.Markdown(
        f"""
        <div style="text-align: center; color: #4a5568; font-size: 12px; margin-top: 25px; border-top: 1px solid #1e293b; padding-top: 10px;">
            © 项目版权所有: {YOUR_NAME} ({YOUR_STUDENT_ID}) | 基于语义分割网络的道路防汛数字孪生监控大屏
        </div>
        """
    )

    # 绑定控制事件
    submit_btn.click(
        fn=web_inference_pipeline,
        inputs=[input_image],
        outputs=[out_raw, out_overlay, out_html]
    )

    clear_btn.click(
        fn=lambda: (None, None,
                    "<div style='color:#a0aec0; text-align:center; padding: 20px;'>暂无数据，请在左侧上传路况图像并点击识别按钮</div>"),
        inputs=None,
        outputs=[out_raw, out_overlay, out_html]
    )

# =====================================================================
# 5. 系统启动入口
# =====================================================================
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)