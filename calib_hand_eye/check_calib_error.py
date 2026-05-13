#!/usr/bin/env python3
# -*-coding:utf8-*-
import cv2
import numpy as np
import os
import glob

# ================= 配置区 =================
SAVE_DIR = "calib_data"  # 根据你的实际保存路径修改
CHESSBOARD_SIZE = (10, 7)
SQUARE_SIZE = 0.02


# ==========================================

def evaluate_calibration_with_outlier_detection():
    print("🔍 开始【单点误差排查】，已锁定最佳组合：xyz + DANIILIDIS 算法...\n")

    if not os.path.exists(f"{SAVE_DIR}/camera_K.npy"):
        print(f"❌ 错误：找不到 {SAVE_DIR} 目录或内参文件！")
        return

    K = np.load(f"{SAVE_DIR}/camera_K.npy")
    dist = np.load(f"{SAVE_DIR}/camera_dist.npy")

    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    R_g2b_list = []
    t_g2b_list = []
    R_t2c_list = []
    t_t2c_list = []
    valid_indices = []

    img_files = sorted(glob.glob(f"{SAVE_DIR}/image_*.png"))
    if not img_files:
        print("❌ 没有找到任何标定图片！")
        return

    for img_file in img_files:
        idx = img_file.split('_')[-1].split('.')[0]
        img = cv2.imread(img_file)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)
        if ret:
            corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners_sub, K, dist)

            if ret_pnp:
                R_t2c, _ = cv2.Rodrigues(rvec)
                try:
                    R_g2b = np.load(f"{SAVE_DIR}/R_gripper2base_{idx}.npy")
                    t_g2b = np.load(f"{SAVE_DIR}/t_gripper2base_{idx}.npy")

                    R_g2b_list.append(R_g2b)
                    t_g2b_list.append(t_g2b)
                    R_t2c_list.append(R_t2c)
                    t_t2c_list.append(tvec)
                    valid_indices.append(idx)
                except Exception as e:
                    continue

    print(f"✅ 成功提取了 {len(valid_indices)} 组有效图文数据！\n")

    if len(valid_indices) < 5:
        print("❌ 有效数据少于 5 组，无法解算！请保留至少 8-10 组数据。")
        return

    # 🌟 使用排行榜第一的 DANIILIDIS 算法
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_g2b_list, t_g2b_list,
        R_t2c_list, t_t2c_list,
        method=cv2.CALIB_HAND_EYE_DANIILIDIS
    )

    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.flatten()

    target_positions_in_base = []
    for i in range(len(valid_indices)):
        T_g2b = np.eye(4)
        T_g2b[:3, :3] = R_g2b_list[i]
        T_g2b[:3, 3] = t_g2b_list[i].flatten()

        T_t2c = np.eye(4)
        T_t2c[:3, :3] = R_t2c_list[i]
        T_t2c[:3, 3] = t_t2c_list[i].flatten()

        T_b2t = T_g2b @ T_cam2gripper @ T_t2c
        target_positions_in_base.append(T_b2t[:3, 3])

    target_positions_in_base = np.array(target_positions_in_base)
    mean_pos = np.mean(target_positions_in_base, axis=0)
    errors = np.linalg.norm(target_positions_in_base - mean_pos, axis=1) * 1000

    rms_error = np.sqrt(np.mean(errors ** 2))
    max_error = np.max(errors)

    print("📊【标定精度终极诊断报告】")
    print(f"🏆 当前均方根误差 (RMS): {rms_error:.3f} mm")
    print(f"⚠️ 当前最大单点偏差:   {max_error:.3f} mm\n")

    print("--- 🗑️ 差生淘汰排行榜 (按误差从大到小排序) ---")

    # 将索引和误差打包并排序
    error_list = list(zip(valid_indices, errors))
    error_list.sort(key=lambda x: x[1], reverse=True)

    for idx, err in error_list:
        # 如果单点误差超过 RMS 的 1.2 倍，就强烈建议删掉
        if err > rms_error * 1.2:
            print(f"  ❌ 点位 {idx} : {err:6.3f} mm  <-- 建议去文件夹删除 image_{idx}.png 及对应的 npy")
        else:
            print(f"  ✅ 点位 {idx} : {err:6.3f} mm")

    print("\n========================================")
    print("🪄 当前算出的魔法矩阵 (T_cam2gripper):")
    print(np.round(T_cam2gripper, 4))
    print("========================================\n")

    # 只要 RMS 小于 15mm，就存为可用矩阵；如果小于 5mm，就是神仙矩阵！
    if rms_error <= 15.0:
        save_path = f"{SAVE_DIR}/T_cam2gripper_check.npy"
        np.save(save_path, T_cam2gripper)
        print(f"💾 RMS 已压进及格线！已保存更新至: {save_path}")
        if rms_error <= 5.0:
            print("🌟 极品标定！此矩阵已可用于高精度抓取！")


if __name__ == "__main__":
    evaluate_calibration_with_outlier_detection()