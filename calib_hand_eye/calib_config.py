# calib_config.py
import os

# ================= 标定板与物理参数 =================
CHESSBOARD_SIZE = (7, 10)  # 内部角点数，请务必核对
SQUARE_SIZE = 0.02         # 格子真实边长 20mm (单位：米)

# ================= 数据存储 =================
SAVE_DIR = "calib_data"
os.makedirs(SAVE_DIR, exist_ok=True)

# ================= 安全与质量阈值 =================
QUALITY_THRESHOLD = 30.0   # 清晰度阈值 (Laplacian方差)
MIN_DISTANCE_M = 0.25       # 最小安全深度测距 (米)，防畸变盲区
REPROJ_ERR_MAX = 0.4        # 最大允许重投影误差 (像素)，防异常点

# ================= 相机配置 =================
RESOLUTION = (848, 480)
FPS = 30