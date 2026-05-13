import cv2
import numpy as np
import os

# ================= 配置区 =================
IMAGE_PATH = "/home/agx/ssd/chao_ws/robot_arm_ws/graspnet-baseline/input/11.jpg"
SCREEN_W = 1280
SCREEN_H = 720

# 你的归一化原始数据（列表嵌套字典）
RAW_COORDS = [
  {"bbox_2d": [0, 235, 85, 375], "label": "人脸"},
  {"bbox_2d": [145, 190, 250, 355], "label": "人脸"},
  {"bbox_2d": [270, 165, 365, 355], "label": "人脸"},
  {"bbox_2d": [460, 170, 555, 330], "label": "人脸"},
  {"bbox_2d": [620, 160, 755, 340], "label": "人脸"},
  {"bbox_2d": [780, 40, 935, 265], "label": "人脸"},
  {"bbox_2d": [970, 60, 1000, 220], "label": "人脸"},
  {"bbox_2d": [60, 360, 175, 535], "label": "人脸"},
  {"bbox_2d": [245, 340, 345, 510], "label": "人脸"},
  {"bbox_2d": [415, 365, 525, 550], "label": "人脸"},
  {"bbox_2d": [555, 315, 665, 530], "label": "人脸"},
  {"bbox_2d": [735, 325, 865, 545], "label": "人脸"}
]
# ==========================================

def verify_normalization():
    if not os.path.exists(IMAGE_PATH):
        print("错误: 找不到图片")
        return

    img = cv2.imread(IMAGE_PATH)
    # 创建两张画布进行对比
    canvas_std = cv2.resize(img, (SCREEN_W, SCREEN_H))
    canvas_yours = canvas_std.copy()

    print(f"开始验证 {len(RAW_COORDS)} 个目标点...")

    for item in RAW_COORDS:
        coords = item["bbox_2d"]
        
        # --- 逻辑 A: Qwen 官方标准 [ymin, xmin, ymax, xmax] ---
        ymin_a, xmin_a, ymax_a, xmax_a = coords
        ax1 = int(xmin_a * SCREEN_W / 1000)
        ay1 = int(ymin_a * SCREEN_H / 1000)
        ax2 = int(xmax_a * SCREEN_W / 1000)
        ay2 = int(ymax_a * SCREEN_H / 1000)

        # --- 逻辑 B: 假设顺序为 [xmin, ymin, xmax, ymax] ---
        xmin_b, ymin_b, xmax_b, ymax_b = coords
        bx1 = int(xmin_b * SCREEN_W / 1000)
        by1 = int(ymin_b * SCREEN_H / 1000)
        bx2 = int(xmax_b * SCREEN_W / 1000)
        by2 = int(ymax_b * SCREEN_H / 1000)

        # 绘制逻辑 A (蓝色)
        cv2.rectangle(canvas_std, (ax1, ay1), (ax2, ay2), (255, 0, 0), 2)
        
        # 绘制逻辑 B (绿色)
        cv2.rectangle(canvas_yours, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

    # 标注说明
    cv2.putText(canvas_std, "Standard: [ymin, xmin, ymax, xmax]", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(canvas_yours, "Flipped: [xmin, ymin, xmax, ymax]", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 水平拼接对比显示
    result = np.hstack((canvas_std, canvas_yours))
    
    # 窗口自适应缩放以便查看全貌
    cv2.namedWindow("Comparison", cv2.WINDOW_NORMAL)
    cv2.imshow("Comparison", result)
    
    print("对比完成。观察哪一侧的框能准确框住人脸。按任意键退出。")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    verify_normalization()