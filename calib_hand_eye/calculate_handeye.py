#!/usr/bin/env python3
# -*-coding:utf8-*-
import cv2
import numpy as np
import glob
import os

# ================= 1. 棋盘格参数设置 =================
# 【警告】这里填的是内部角点数！请严格核对！
CHESSBOARD_SIZE = (7, 10)
SQUARE_SIZE = 0.02  # 格子真实边长 20mm = 0.02米

data_dir = "calib_data"

# 生成棋盘格在世界坐标系下的 3D 坐标 (Z=0)
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

# ================= 2. 读取数据准备求解 =================
K = np.load(f"{data_dir}/camera_K.npy")
dist = np.load(f"{data_dir}/camera_dist.npy")

R_gripper2base_list = []
t_gripper2base_list = []
R_target2cam_list = []
t_target2cam_list = []

image_files = sorted(glob.glob(f"{data_dir}/image_*.png"))

print(f"🔍 找到 {len(image_files)} 组标定数据，开始角点检测...")

valid_count = 0
for img_path in image_files:
    idx = img_path.split('_')[-1].split('.')[0]

    # 1. 读取对应时刻的机械臂位姿
    R_g2b = np.load(f"{data_dir}/R_gripper2base_{idx}.npy")
    t_g2b = np.load(f"{data_dir}/t_gripper2base_{idx}.npy")

    # 2. 读取图像寻找角点
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    if ret:
        # 亚像素级角点优化，提高精度
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # 求解 PnP：计算相机到棋盘格靶标的变换矩阵
        ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners_subpix, K, dist)

        if ret_pnp:
            R_t2c, _ = cv2.Rodrigues(rvec)  # 将旋转向量转为旋转矩阵

            # 将合法的数据全部装入列表
            R_gripper2base_list.append(R_g2b)
            t_gripper2base_list.append(t_g2b)
            R_target2cam_list.append(R_t2c)
            t_target2cam_list.append(tvec)
            valid_count += 1

            print(f"  ✅ 图像 {idx} 棋盘格提取成功")
    else:
        print(f"  ❌ 图像 {idx} 未能检测到完整棋盘格，已跳过！")

print(f"\n=================================================")
print(f"✅ 角点检测完成！有效数据对：{valid_count} 组")

if valid_count < 5:
    print("❌ 有效数据太少，标定会极度不准，请重新采集！")
    exit()

# ================= 3. 执行手眼标定 (Tsai-Lenz 算法) =================
print("⏳ 正在进行手眼标定求解 (AX = XB)...")

R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
    R_gripper2base_list,
    t_gripper2base_list,
    R_target2cam_list,
    t_target2cam_list,
    method=cv2.CALIB_HAND_EYE_TSAI
)

print(f"\n🎉 标定成功！这就是你的最终魔法矩阵：")
print("=================================================")
print("旋转矩阵 R_cam2gripper:")
print(R_cam2gripper)
print("\n平移向量 t_cam2gripper (单位: 米):")
print(t_cam2gripper)

# 拼装成 4x4 齐次变换矩阵并保存
T_cam2gripper = np.eye(4)
T_cam2gripper[:3, :3] = R_cam2gripper
T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)

np.save(f"{data_dir}/T_cam2gripper.npy", T_cam2gripper)
print(f"\n📁 齐次变换矩阵已保存至 {data_dir}/T_cam2gripper.npy")
print("=================================================")