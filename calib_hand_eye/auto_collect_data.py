#!/usr/bin/env python3
# -*-coding:utf8-*-
import pyrealsense2 as rs
import numpy as np
import cv2
import time
import os
from piper_sdk import *
from scipy.spatial.transform import Rotation as R

SAVE_DIR = "calib/calib_data"


def enable_fun(piper: C_PiperInterface):
    """确保机械臂安全使能"""
    enable_flag = False
    start_time = time.time()
    while not enable_flag:
        enable_flag = piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status
        piper.EnableArm(7)
        piper.GripperCtrl(0, 1000, 0x01, 0)
        if time.time() - start_time > 5:
            print("❌ 使能超时退出！")
            exit(0)
        time.sleep(0.5)


def main():
    if not os.path.exists(f"{SAVE_DIR}/taught_joints.npy"):
        print("❌ 找不到路点文件，请先运行 1.teach_points.py！")
        return

    taught_joints = np.load(f"{SAVE_DIR}/taught_joints.npy")

    print("⏳ 正在启动 RealSense 相机并提取内参...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    # 保存相机内参
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]])
    dist = np.array(intrinsics.coeffs)
    np.save(f"{SAVE_DIR}/camera_K.npy", K)
    np.save(f"{SAVE_DIR}/camera_dist.npy", dist)

    print("⏳ 正在激活 Piper 机械臂...")
    piper = C_PiperInterface("can2")
    piper.ConnectPort()
    enable_fun(piper)
    print("✅ 机械臂已进入主动控制模式！")

    print(f"🚀 开始全自动采集 {len(taught_joints)} 组数据...")

    try:
        for idx, joints in enumerate(taught_joints):
            print(f"▶️ 正在移动至点位 {idx}...")
            # 持续发送控制指令让机械臂移动到目标关节
            start_move = time.time()
            while time.time() - start_move < 3.0:  # 给予3秒钟的运动和稳定时间
                piper.JointCtrl(int(joints[0]), int(joints[1]), int(joints[2]),
                                int(joints[3]), int(joints[4]), int(joints[5]))
                time.sleep(0.01)

            # === 此时机械臂已绝对静止，开始采集 ===

            # 1. 采集图像
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            img = np.asanyarray(color_frame.get_data())
            cv2.imwrite(f"{SAVE_DIR}/image_{idx:02d}.png", img)

            # 2. 采集当前的末端位姿
            msg_package = piper.GetArmEndPoseMsgs()

            # 提取平移并转为米 (Piper SDK返回的是微米 10^-6 米)
            tx = msg_package.end_pose.X_axis / 1000.0 / 1000.0
            ty = msg_package.end_pose.Y_axis / 1000.0 / 1000.0
            tz = msg_package.end_pose.Z_axis / 1000.0 / 1000.0

            # 提取欧拉角并转为度 (Piper SDK返回的是毫度 10^-3 度)
            rx = msg_package.end_pose.RX_axis / 1000.0
            ry = msg_package.end_pose.RY_axis / 1000.0
            rz = msg_package.end_pose.RZ_axis / 1000.0

            # 转换成旋转矩阵和位移向量 (注意确认机械臂欧拉角顺规，这里暂用 xyz)
            R_gripper2base = R.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix()
            t_gripper2base = np.array([[tx], [ty], [tz]])

            np.save(f"{SAVE_DIR}/R_gripper2base_{idx:02d}.npy", R_gripper2base)
            np.save(f"{SAVE_DIR}/t_gripper2base_{idx:02d}.npy", t_gripper2base)

            print(f"✅ 点位 {idx} 采集完毕！")

    finally:
        pipeline.stop()
        print("🎉 全部数据采集完成！")


if __name__ == "__main__":
    main()