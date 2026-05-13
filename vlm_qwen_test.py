import os
import re
import json
import cv2
import numpy as np
import dashscope
from dashscope import MultiModalConversation

# ================= 配置区 =================
dashscope.api_key = "sk-e143e91c3aa54b8fa1a28276ec36f43e"
IMAGE_PATH = "/home/agx/ssd/chao_ws/robot_arm_ws/graspnet-baseline/input/image.png"
SCREEN_W = 1280
SCREEN_H = 720
# ==========================================

def parse_all_bbox(text):
    """
    解析 Qwen3.6-Plus 返回的所有 bbox_2d 坐标
    返回：列表 [ {"bbox_2d": [...], "label": "..."}, ... ]
    完全适配模型原生返回格式
    """
    try:
        # 提取 json 代码块
        json_match = re.search(r'```json\n(.*?)\n```', text, re.DOTALL)
        if json_match:
            json_data = json_match.group(1).strip()
        else:
            json_data = text.strip()
        
        # 解析所有检测目标
        bbox_list = json.loads(json_data)
        if isinstance(bbox_list, list):
            return bbox_list
    except Exception as e:
        print(f"解析失败: {e}")
    return []

def get_qwen_all_bbox(image_path, target_name):
    """
    调用 Qwen3.6-Plus 获取所有目标检测框
    """
    print(f"正在识别: {target_name} ...")
    
    # 强制模型输出标准格式
    prompt = f"""
检测图片中的所有【{target_name}】
只输出json，无多余文字，格式：
[{{"bbox_2d": [x1,y1,x2,y2], "label": "{target_name}"}}, ...]
bbox_2d 为 0~1000 归一化坐标
    """.strip()

    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"file://{image_path}"},
                {"text": prompt}
            ]
        }
    ]

    # 调用 Qwen3.6-Plus 多模态模型
    response = MultiModalConversation.call(
        model="qwen3.6-flash",
        messages=messages,
        result_format="message"
    )

    if response.status_code == 200:
        raw_content = response.output.choices[0].message.content[0]["text"]
        print(f"\n模型返回:\n{raw_content}")
        return parse_all_bbox(raw_content)
    else:
        print(f"API调用失败: {response.message}")
        return []

def visualize_all_bbox(bbox_list):
    """
    【参考你的代码】批量可视化所有检测框
    绘制所有目标，绿色框 + 标签
    """
    if not os.path.exists(IMAGE_PATH):
        print("错误：找不到图片")
        return

    # 读取并缩放图片
    img = cv2.imread(IMAGE_PATH)
    canvas = cv2.resize(img, (SCREEN_W, SCREEN_H))

    print(f"\n检测到 {len(bbox_list)} 个目标，开始绘制...")

    for idx, item in enumerate(bbox_list):
        if "bbox_2d" not in item:
            continue
        
        # Qwen3.6-Plus 标准格式：[x1, y1, x2, y2] 0~1000
        x1_n, y1_n, x2_n, y2_n = item["bbox_2d"]
        label = item.get("label", "target")

        # 转换为像素坐标（核心正确逻辑）
        x1 = int(x1_n * SCREEN_W / 1000)
        y1 = int(y1_n * SCREEN_H / 1000)
        x2 = int(x2_n * SCREEN_W / 1000)
        y2 = int(y2_n * SCREEN_H / 1000)

        # 绘制绿色框
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 绘制标签
        cv2.putText(canvas, f"{idx+1}.{label}", 
                    (x1, max(20, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 标题标注
    cv2.putText(canvas, "Qwen3.6-Plus 检测结果", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 显示窗口
    cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
    cv2.imshow("Result", canvas)
    print("\n绘制完成！按任意键退出窗口")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 输入要检测的物体（如：人、人脸、杯子、眼镜）
    target = input("请输入要检测的物体名称: ")
    # 获取所有检测框
    bbox_list = get_qwen_all_bbox(IMAGE_PATH, target)
    # 可视化所有框
    visualize_all_bbox(bbox_list)
