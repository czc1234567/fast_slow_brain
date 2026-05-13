#!/usr/bin/env python3
# -*-coding:utf8-*-
import cv2
import numpy as np
import os
import time
import pyrealsense2 as rs
from piper_sdk import *
from scipy.spatial.transform import Rotation as R
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ================= 配置区 =================
SAVE_DIR = "calib_data"
TAG_SIZE = 0.100  # ⚠️ 100mm，必须严格等于你打印的黑色方块边长(米)
TARGET_ID = 10  # 你要检测的 Marker ID


# ==========================================

def verify_calibration():
    print("🚀 启动【终极精度验证雷达】...")

    # 1. 检查并加载所有必要的标定矩阵
    try:
        K = np.load(f"{SAVE_DIR}/camera_K.npy")
        dist = np.load(f"{SAVE_DIR}/camera_dist.npy")
        # 🌟 加载我们刚才千辛万苦选出来的最优魔法矩阵
        T_cam2gripper = np.load(f"{SAVE_DIR}/T_cam2gripper_check.npy")
        print("✅ 成功加载内参及手眼魔法矩阵！")
    except Exception as e:
        print(f"❌ 找不到标定文件，请确认路径！报错: {e}")
        return

    # 2. 启动机械臂 (仅读取状态，并将其软化方便拖动)
    piper = C_PiperInterface("can2")
    piper.ConnectPort()
    time.sleep(1)
    piper.DisableArm(7)  # 软化机械臂，方便人工任意角度拖动测试
    print("✅ 机械臂已连接并软化，可以自由拖动！")

    # 3. 启动 RealSense 相机
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    print("✅ RealSense 视觉引擎已启动！")

    # 4. 初始化 AprilTag 36h11 检测器 (适配新版 OpenCV 4.7+ API)
    try:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    except AttributeError:
        # 兼容老版本 OpenCV
        aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
        parameters = cv2.aruco.DetectorParameters_create()
        detector = None

    # 定义 3D 空间中的 Tag 四个角点
    half_s = TAG_SIZE / 2.0
    obj_points = np.array([
        [-half_s, half_s, 0],
        [half_s, half_s, 0],
        [half_s, -half_s, 0],
        [-half_s, -half_s, 0]
    ], dtype=np.float32)

    print("\n🎯 开始实时侦测... 请用手拖动机械臂改变视角！")
    print("👉 提示：按 'Q' 键退出程序")

    try:
        while True:
            # --- A. 获取相机画面 ---
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            img = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # --- B. 获取机械臂实时坐标 ---
            _ = piper.GetArmStatus()
            pms = piper.GetArmEndPoseMsgs()

            rx, ry, rz = pms.end_pose.RX_axis / 1000.0, pms.end_pose.RY_axis / 1000.0, pms.end_pose.RZ_axis / 1000.0
            tx, ty, tz = pms.end_pose.X_axis / 1000.0, pms.end_pose.Y_axis / 1000.0, pms.end_pose.Z_axis / 1000.0

            T_g2b = np.eye(4)
            T_g2b[:3, :3] = R.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix()
            T_g2b[:3, 3] = [tx, ty, tz]

            # --- C. 检测 AprilTag ---
            if detector:
                corners, ids, rejected = detector.detectMarkers(gray)
            else:
                corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

            if ids is not None and TARGET_ID in ids:
                # 找到指定的 ID
                idx = np.where(ids == TARGET_ID)[0][0]
                target_corners = corners[idx][0]

                # 画框标注
                cv2.polylines(img, [target_corners.astype(np.int32)], True, (0, 255, 255), 2)

                # 解算 Tag 相对相机的位姿 T_target2cam
                ret, rvec, tvec = cv2.solvePnP(obj_points, target_corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)

                if ret:
                    cv2.drawFrameAxes(img, K, dist, rvec, tvec, 0.05)

                    T_t2c = np.eye(4)
                    T_t2c[:3, :3], _ = cv2.Rodrigues(rvec)
                    T_t2c[:3, 3] = tvec.flatten()

                    # --- D. 核心空间解算 ---
                    # 标签在基座下的绝对坐标 = 法兰->基座 * 相机->法兰 * 标签->相机
                    T_b2t = T_g2b @ T_cam2gripper @ T_t2c

                    base_x = T_b2t[0, 3] * 1000
                    base_y = T_b2t[1, 3] * 1000
                    base_z = T_b2t[2, 3] * 1000

                    cam_x = tvec[0][0] * 1000
                    cam_y = tvec[1][0] * 1000
                    cam_z = tvec[2][0] * 1000

                    # --- E. 屏幕显示 ---
                    cv2.putText(img, f"Cam Z (Depth): {cam_z:.1f} mm", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 165, 255), 2)
                    cv2.putText(img, f"Base X: {base_x:.1f} mm", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0),
                                2)
                    cv2.putText(img, f"Base Y: {base_y:.1f} mm", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0),
                                2)
                    cv2.putText(img, f"Base Z: {base_z:.1f} mm", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0),
                                2)

            else:
                cv2.putText(img, "Tag Not Found...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Accuracy Verification Radar", img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("✅ 退出程序。")


if __name__ == "__main__":
    verify_calibration()