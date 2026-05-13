#!/usr/bin/env python3
# -*-coding:utf8-*-
import pyrealsense2 as rs
import numpy as np
import cv2
import os
from piper_sdk import *

# 棋盘格内角点尺寸
CHESSBOARD_SIZE = (7, 10)
SAVE_DIR = "calib_data"
QUALITY_THRESHOLD = 150.0  # 清晰度阈值，低于此值视为模糊（可根据实际光线调整）
os.makedirs(SAVE_DIR, exist_ok=True)


def assess_image_quality(image):
    """
    评估图像清晰度 (利用拉普拉斯算子计算方差)
    方差越大，边缘越锐利，图像越清晰。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def main():
    print("⏳ 正在启动 RealSense 相机...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipeline.start(config)

    print("⏳ 正在连接 Piper 机械臂...")
    piper = C_PiperInterface("can2")
    piper.ConnectPort()

    # 禁用机械臂，进入拖动示教模式
    piper.DisableArm(7)
    print("✅ 机械臂已软化！请托举机械臂对准标定板。")
    print("👉 按 [空格键] 记录当前可用姿态。")
    print("👉 按 [s 键] 保存所有路点并退出。")

    taught_joints = []

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame: continue
            img = np.asanyarray(color_frame.get_data())
            display_img = img.copy()

            # 实时检测棋盘格
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

            # 实时计算当前画面的清晰度得分
            quality_score = assess_image_quality(img)

            if ret:
                cv2.drawChessboardCorners(display_img, CHESSBOARD_SIZE, corners, ret)
                if quality_score >= QUALITY_THRESHOLD:
                    cv2.putText(display_img, f"Status: PERFECT! (Score: {quality_score:.1f})", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(display_img, f"Status: BLURRY (Score: {quality_score:.1f})", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)  # 橙色警告
            else:
                cv2.putText(display_img, "Status: NOT FOUND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(display_img, f"Saved Points: {len(taught_joints)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 0, 0), 2)
            cv2.imshow("Teach Mode - Point Planning", display_img)

            key = cv2.waitKey(1)

            if key == 32:  # 空格键
                if not ret:
                    print("❌ 当前角度看不全棋盘格，不予记录！请调整。")
                    continue

                # 图像质量拦截机制
                if quality_score < QUALITY_THRESHOLD:
                    print(
                        f"⚠️ 画面太模糊 (得分: {quality_score:.1f} < 阈值 {QUALITY_THRESHOLD})！请让机械臂完全静止后再按空格。")
                    continue

                # 获取底层各关节原始脉冲/角度值
                joint_state = piper.GetArmJointMsgs().joint_state
                joints = [joint_state.joint_1, joint_state.joint_2, joint_state.joint_3,
                          joint_state.joint_4, joint_state.joint_5, joint_state.joint_6]

                taught_joints.append(joints)
                print(f"✅ 已记录第 {len(taught_joints)} 个路点 (清晰度: {quality_score:.1f})")

            elif key == ord('s') or key == ord('S'):  # S 键保存并退出
                if len(taught_joints) > 0:
                    np.save(f"{SAVE_DIR}/taught_joints.npy", np.array(taught_joints))
                    print(f"🎉 成功保存 {len(taught_joints)} 个路点至 {SAVE_DIR}/taught_joints.npy")
                else:
                    print("⚠️ 未记录任何点，退出程序。")
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()