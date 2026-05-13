# handeye_solver.py
import cv2
import numpy as np
import glob
import os
# from calib_hand_eye.calib_config import *
from calib_config import *

def run_calibration():
    """执行手眼标定解算 (Park 算法)"""
    matrix_k_path = f"{SAVE_DIR}/camera_K.npy"
    if not os.path.exists(matrix_k_path):
        return False, "❌ 找不到相机内参文件，请先进行数据采集！"

    K = np.load(matrix_k_path)
    dist = np.load(f"{SAVE_DIR}/camera_dist.npy")

    objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

    R_gripper2base_list, t_gripper2base_list = [], []
    R_target2cam_list, t_target2cam_list = [], []

    image_files = sorted(glob.glob(f"{SAVE_DIR}/image_*.png"))
    if not image_files:
        return False, "❌ 找不到图像数据！"

    valid_count = 0
    log_text = f"🔍 找到 {len(image_files)} 组数据，开始解算...\n"

    for img_path in image_files:
        idx = img_path.split('_')[-1].split('.')[0]
        try:
            R_g2b = np.load(f"{SAVE_DIR}/R_gripper2base_{idx}.npy")
            t_g2b = np.load(f"{SAVE_DIR}/t_gripper2base_{idx}.npy")
        except FileNotFoundError:
            continue

        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            ret_pnp, rvec, tvec = cv2.solvePnP(objp, corners_subpix, K, dist)

            if ret_pnp:
                R_t2c, _ = cv2.Rodrigues(rvec)
                R_gripper2base_list.append(R_g2b)
                t_gripper2base_list.append(t_g2b)
                R_target2cam_list.append(R_t2c)
                t_target2cam_list.append(tvec)
                valid_count += 1
                log_text += f"  ✅ 图像 {idx} 有效\n"

    log_text += f"=================================\n✅ 最终有效对：{valid_count} 组\n"

    if valid_count < 5:
        return False, log_text + "❌ 有效数据低于 5 组，无法标定！"

    # 执行标定
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=cv2.CALIB_HAND_EYE_PARK
    )

    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.reshape(3)
    np.save(f"{SAVE_DIR}/T_cam2gripper.npy", T_cam2gripper)

    log_text += "\n🎉 标定成功！T_cam2gripper 已保存:\n"
    log_text += str(np.round(T_cam2gripper, 5)) + "\n"
    return True, log_text