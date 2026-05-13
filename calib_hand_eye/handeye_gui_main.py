#!/usr/bin/env python3
# -*-coding:utf8-*-
import sys
import time
import os
import cv2
import threading
import numpy as np
import warnings
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QGroupBox,
                               QTextEdit, QMessageBox, QGridLayout)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor

import pyrealsense2 as rs
from piper_sdk import *
from scipy.spatial.transform import Rotation as R

from calib_config import *
from handeye_solver import run_calibration

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ================= 1. 交互式视频控件 =================
class VideoLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)


# ================= 2. 工作线程 =================
class PiperHeartbeatWorker(QThread):
    def __init__(self, piper):
        super().__init__()
        self.piper = piper
        self.running = True
        self.target_joints = [0.0] * 6
        self.target_gripper = 80000
        self.factor = 57324.840764

    def run(self):
        while self.running:
            j = [round(q * self.factor) for q in self.target_joints]
            self.piper.MotionCtrl_2(0x01, 0x01, 40, 0x00)
            self.piper.JointCtrl(*j)
            self.piper.GripperCtrl(abs(self.target_gripper), 1000, 0x01, 0)
            self.piper.MotionCtrl_2(0x01, 0x01, 40, 0x00)
            time.sleep(0.005)


class VisionWorker(QThread):
    frame_ready = Signal(dict)
    log_msg = Signal(str)

    def __init__(self, piper):
        super().__init__()
        self.piper = piper
        self.running = True
        self.pipeline = self.align = None
        self.K = self.dist = None
        self.last_payload = {}

    def run(self):
        self.log_msg.emit("⏳ 加载 RealSense 视觉引擎...")
        try:
            self.pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.depth, RESOLUTION[0], RESOLUTION[1], rs.format.z16, FPS)
            config.enable_stream(rs.stream.color, RESOLUTION[0], RESOLUTION[1], rs.format.bgr8, FPS)
            profile = self.pipeline.start(config)
            for s in profile.get_device().sensors:
                if s.is_color_sensor(): s.set_option(rs.option.enable_auto_white_balance, True)
            self.align = rs.align(rs.stream.color)

            intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.K = np.array([[intrinsics.fx, 0, intrinsics.ppx], [0, intrinsics.fy, intrinsics.ppy], [0, 0, 1]])
            self.dist = np.array(intrinsics.coeffs)

            os.makedirs(SAVE_DIR, exist_ok=True)
            np.save(f"{SAVE_DIR}/camera_K.npy", self.K)
            np.save(f"{SAVE_DIR}/camera_dist.npy", self.dist)
            self.log_msg.emit("✅ 视觉引擎就绪！开始持续侦测棋盘格。")
        except Exception as e:
            self.log_msg.emit(f"❌ 视觉启动失败: {e}")
            return

        while self.running:
            frames = self.pipeline.wait_for_frames()
            aligned = self.align.process(frames)
            df, cf = aligned.get_depth_frame(), aligned.get_color_frame()
            if not df or not cf: continue

            c_img = np.asanyarray(cf.get_data())

            payload = {"color_img": c_img, "color_raw": c_img.copy()}

            # 抓取当前机械臂姿态
            _ = self.piper.GetArmStatus()
            jms = self.piper.GetArmJointMsgs()
            pms = self.piper.GetArmEndPoseMsgs()
            try:
                payload["joints"] = [jms.joint_state.joint_1, jms.joint_state.joint_2, jms.joint_state.joint_3,
                                     jms.joint_state.joint_4, jms.joint_state.joint_5, jms.joint_state.joint_6]
                payload["pose"] = (pms.end_pose.X_axis / 1e3, pms.end_pose.Y_axis / 1e3, pms.end_pose.Z_axis / 1e3,
                                   pms.end_pose.RX_axis / 1e3, pms.end_pose.RY_axis / 1e3, pms.end_pose.RZ_axis / 1e3)
            except:
                payload["joints"] = payload["pose"] = None

            # 侦测棋盘格与角点
            gray = cv2.cvtColor(c_img, cv2.COLOR_BGR2GRAY)
            payload["blur"] = cv2.Laplacian(gray, cv2.CV_64F).var()
            ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)
            payload["cb_found"], payload["reproj"], payload["corners_found"] = ret, 999.0, 0

            if ret:
                payload["corners_found"] = CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1]
                corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                cv2.drawChessboardCorners(c_img, CHESSBOARD_SIZE, corners_sub, ret)

                # 重投影误差计算
                objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
                objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE
                r_pnp, rvec, tvec = cv2.solvePnP(objp, corners_sub, self.K, self.dist)
                if r_pnp:
                    imgp2, _ = cv2.projectPoints(objp, rvec, tvec, self.K, self.dist)
                    payload["reproj"] = cv2.norm(corners_sub, imgp2, cv2.NORM_L2) / len(imgp2)
                    err_color = (0, 255, 0) if payload["reproj"] <= REPROJ_ERR_MAX else (0, 0, 255)
                    cv2.putText(c_img, f"Reproj Err: {payload['reproj']:.3f}px", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, err_color, 2)

            self.last_payload = payload
            self.frame_ready.emit(payload)


class CollectWorker(QThread):
    log_msg = Signal(str)
    finished = Signal()
    wait_auth = Signal(int, int)  # 发送当前点位索引和总数，用于触发 UI 按钮

    def __init__(self, hb, vision, taught_joints, is_auto=True):
        super().__init__()
        self.hb = hb
        self.vision = vision
        self.taught_joints = taught_joints
        self.is_auto = is_auto
        self.step_event = threading.Event()
        self.abort = False

    def run(self):
        self.hb.piper.EnableArm(7)
        self.hb.target_gripper = 80000
        time.sleep(1)

        for idx, q in enumerate(self.taught_joints):
            if self.abort: break

            self.log_msg.emit(f"▶️ 正在移动至路点 {idx + 1}/{len(self.taught_joints)}...")
            self.hb.target_joints = [q[i] / self.hb.factor for i in range(6)]
            time.sleep(3.5)  # 给定充分的稳定时间

            if not self.is_auto:
                self.log_msg.emit(f"⏳ 机械臂已就位，请确认角点和误差正常后，点击【放行采集】。")
                self.wait_auth.emit(idx + 1, len(self.taught_joints))
                self.step_event.clear()
                self.step_event.wait()  # 核心：阻塞等待 UI 线程放行
                if self.abort: break

            # 执行安全数据捕获 (直接从Vision线程获取最新完整帧，避免相机锁死)
            payload = self.vision.last_payload

            # 1. 存图
            cv2.imwrite(f"{SAVE_DIR}/image_{idx:02d}.png", payload["color_raw"])

            # 2. 存位姿
            rx, ry, rz = payload["pose"][3], payload["pose"][4], payload["pose"][5]
            tx, ty, tz = payload["pose"][0] / 1000.0, payload["pose"][1] / 1000.0, payload["pose"][2] / 1000.0

            np.save(f"{SAVE_DIR}/R_gripper2base_{idx:02d}.npy",
                    R.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix())
            np.save(f"{SAVE_DIR}/t_gripper2base_{idx:02d}.npy", np.array([[tx], [ty], [tz]]))

            self.log_msg.emit(f"✅ 点位 {idx + 1} 采集并保存成功！(误差: {payload.get('reproj', 999):.3f}px)")

        self.log_msg.emit("🎉 所有指定点位采集流程结束！")
        self.finished.emit()


# ================= 3. 主系统 GUI =================
class CyberCalibStationGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CyberGrasp Calibration Station v5.0")
        self.resize(1300, 800)
        self.setStyleSheet(
            "QMainWindow {background-color:#0f111a; color:#00E5FF;} QLabel{color:#00E5FF; font-weight:bold; font-size:14px;} "
            "QGroupBox{border:1px solid #1f2233; color:#ff2a6d; margin-top:15px; font-weight:bold; padding-top:15px;} "
            "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; } "
            "QPushButton{background-color:#1f2233; color:#05d9e8; border:1px solid #05d9e8; padding:8px; font-weight:bold; border-radius:4px;} "
            "QPushButton:hover{background-color:#05d9e8; color:#0f111a;} QPushButton:disabled{background:#2a2d3d; color:#555; border:1px solid #444;} "
            "QTextEdit{background:#1a1c29; color:#d1d5db; border:1px solid #333; font-family: 'Consolas';}"
        )

        self.piper = self.hb_thread = self.vision_thread = self.collect_worker = None
        self.taught_joints = []
        self.home_joints = [0.0, 0.2559, -0.1264, 0.0, 0.2842, 0.0]

        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # ========== 左侧：视频与日志 ==========
        left_layout = QVBoxLayout()
        self.lbl_video = VideoLabel()
        self.lbl_video.setMinimumSize(800, 600)
        self.lbl_video.setStyleSheet("border: 2px dashed #333; background: #050505;")
        left_layout.addWidget(self.lbl_video, stretch=4)

        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.append("欢迎进入手眼标定专属工作站！请先点击右上角【连接硬件核心】。")
        left_layout.addWidget(self.log_txt, stretch=1)
        main_layout.addLayout(left_layout, stretch=2)

        # ========== 右侧：控制与状态 ==========
        right_layout = QVBoxLayout()

        self.btn_connect = QPushButton("🔌 1. 连接硬件核心 (Arm + Cam)")
        self.btn_connect.setMinimumHeight(50)
        self.btn_connect.setStyleSheet("font-size: 16px;")
        self.btn_connect.clicked.connect(self.connect_hardware)
        right_layout.addWidget(self.btn_connect)

        # --- 状态监控仪 ---
        grp_status = QGroupBox("📡 实时状态监控仪")
        l_status = QVBoxLayout(grp_status)
        self.lbl_pose = QLabel("法兰坐标: 等待连接...")
        self.lbl_corner = QLabel("侦测角点: 0 个")
        self.lbl_corner.setStyleSheet("color: #ff9800;")
        self.lbl_reproj = QLabel("投影误差: -- px")
        self.lbl_reproj.setStyleSheet("color: #00ff00;")
        self.lbl_points = QLabel("已录入路点: 0 个")
        l_status.addWidget(self.lbl_pose)
        l_status.addWidget(self.lbl_corner)
        l_status.addWidget(self.lbl_reproj)
        l_status.addWidget(self.lbl_points)
        right_layout.addWidget(grp_status)

        # --- 核心操作区 ---
        grp_action = QGroupBox("🛠️ 核心操作阵列")
        l_action = QVBoxLayout(grp_action)

        self.btn_soft = QPushButton("🔓 2. 软化机械臂 (拖动示教)")
        self.btn_soft.clicked.connect(lambda: self.piper.DisableArm(7) if self.piper else None)

        self.btn_rec = QPushButton("🎯 3. 手动存入当前姿态路点")
        self.btn_rec.clicked.connect(self.record_calib_point)

        self.btn_load = QPushButton("📂 (可选) 加载历史录入路点")
        self.btn_load.clicked.connect(self.load_history)

        for b in [self.btn_soft, self.btn_rec, self.btn_load]:
            b.setMinimumHeight(40)
            b.setEnabled(False)
            l_action.addWidget(b)
        right_layout.addWidget(grp_action)

        # --- 自动化采集区 ---
        grp_collect = QGroupBox("🤖 历史路点全景采集")
        l_collect = QVBoxLayout(grp_collect)

        self.btn_auto = QPushButton("▶️ 全自动连续采集")
        self.btn_auto.clicked.connect(lambda: self.start_collect(is_auto=True))

        self.btn_manual = QPushButton("⏸️ 手动分布采集 (需要放行)")
        self.btn_manual.clicked.connect(lambda: self.start_collect(is_auto=False))

        self.btn_auth = QPushButton("✔️ 误差达标，放行采集下一张")
        self.btn_auth.setStyleSheet("background-color: #4CAF50; color: white; font-size: 14px;")
        self.btn_auth.clicked.connect(self.auth_next_step)
        self.btn_auth.setVisible(False)  # 默认隐藏

        for b in [self.btn_auto, self.btn_manual]:
            b.setMinimumHeight(45)
            b.setEnabled(False)
            l_collect.addWidget(b)
        l_collect.addWidget(self.btn_auth)
        right_layout.addWidget(grp_collect)

        # --- 解算区 ---
        self.btn_calc = QPushButton("🧮 4. 执行手眼矩阵解算 (魔法矩阵)")
        self.btn_calc.setMinimumHeight(55)
        self.btn_calc.setStyleSheet("font-size: 16px; background-color: #ff9800; color: white; border: none;")
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calc_matrix)
        right_layout.addWidget(self.btn_calc)

        right_layout.addStretch()
        main_layout.addLayout(right_layout, stretch=1)

    def print_log(self, msg):
        self.log_txt.append(msg)
        self.log_txt.verticalScrollBar().setValue(self.log_txt.verticalScrollBar().maximum())

    def connect_hardware(self):
        self.btn_connect.setEnabled(False)
        self.btn_connect.setText("🔗 硬件连接中...")
        self.piper = C_PiperInterface("can2")
        self.piper.ConnectPort()
        time.sleep(1)
        self.piper.EnableArm(7)
        self.piper.GripperCtrl(0, 1000, 0x01, 0)

        self.hb_thread = PiperHeartbeatWorker(self.piper)
        self.hb_thread.target_joints = self.home_joints.copy()
        self.hb_thread.start()

        self.vision_thread = VisionWorker(self.piper)
        self.vision_thread.log_msg.connect(self.print_log)
        self.vision_thread.frame_ready.connect(self.update_ui)
        self.vision_thread.start()

        for b in [self.btn_soft, self.btn_rec, self.btn_load]: b.setEnabled(True)
        self.btn_connect.setText("✅ 硬件已连接并锁定")

    def update_ui(self, p):
        # 视频渲染
        rgb = cv2.cvtColor(p["color_img"], cv2.COLOR_BGR2RGB)
        self.lbl_video.setPixmap(QPixmap.fromImage(
            QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)).scaled(800, 600,
                                                                                                         Qt.KeepAspectRatio))

        # 机械臂状态更新
        if p["pose"]:
            self.lbl_pose.setText(
                f"法兰: X:{p['pose'][0]:.1f} Y:{p['pose'][1]:.1f} Z:{p['pose'][2]:.1f} | R: {p['pose'][3]:.1f}, {p['pose'][4]:.1f}, {p['pose'][5]:.1f}°")

        # 视觉数据更新
        corners = p.get("corners_found", 0)
        reproj = p.get("reproj", 999.0)

        c_color = "#00ff00" if corners > 0 else "#ff9800"
        self.lbl_corner.setText(f"<span style='color:{c_color}'>侦测角点: {corners} 个</span>")

        r_color = "#00ff00" if reproj <= REPROJ_ERR_MAX else "#ff2a6d"
        reproj_txt = f"{reproj:.3f}" if reproj != 999.0 else "--"
        self.lbl_reproj.setText(f"<span style='color:{r_color}'>投影误差: {reproj_txt} px</span>")

    def record_calib_point(self):
        p = self.vision_thread.last_payload
        if not p.get("cb_found"): return QMessageBox.warning(self, "警告", "未检测到棋盘格！请调整视野。")
        if p["blur"] < QUALITY_THRESHOLD: return QMessageBox.warning(self, "警告", "画面过于模糊，请重新对焦！")
        if p["reproj"] > REPROJ_ERR_MAX: return QMessageBox.warning(self, "警告",
                                                                    f"重投影误差过大 ({p['reproj']:.2f})，容易污染矩阵！")

        self.taught_joints.append(p["joints"])
        os.makedirs(SAVE_DIR, exist_ok=True)
        np.save(f"{SAVE_DIR}/taught_joints.npy", np.array(self.taught_joints))

        self.lbl_points.setText(f"已录入路点: {len(self.taught_joints)} 个")
        self.print_log(f"✅ 保存路点 {len(self.taught_joints)} 成功！(当前误差: {p['reproj']:.2f})")

        if len(self.taught_joints) >= 5:
            self.btn_auto.setEnabled(True)
            self.btn_manual.setEnabled(True)

    def load_history(self):
        file_path = f"{SAVE_DIR}/taught_joints.npy"
        try:
            self.taught_joints = np.load(file_path).tolist()
            self.lbl_points.setText(f"已录入路点: {len(self.taught_joints)} 个")
            self.print_log(f"📂 成功加载 {len(self.taught_joints)} 个历史示教路点。")
            if len(self.taught_joints) >= 5:
                self.btn_auto.setEnabled(True)
                self.btn_manual.setEnabled(True)
        except FileNotFoundError:
            QMessageBox.warning(self, "提示", f"找不到文件！请检查路径:\n{os.path.abspath(file_path)}")
            self.print_log(f"❌ 错误: 目标文件不存在 -> {os.path.abspath(file_path)}")
        except Exception as e:
            QMessageBox.warning(self, "报错", f"加载失败，详细报错:\n{e}")
            self.print_log(f"❌ 加载异常: {e}")

    def start_collect(self, is_auto):
        mode_str = "全自动" if is_auto else "手动分步"
        if QMessageBox.question(self, "执行确认",
                                f"机械臂即将执行【{mode_str}】采集，确认周边环境安全？") == QMessageBox.Yes:
            # 锁定操作UI
            for b in [self.btn_soft, self.btn_rec, self.btn_load, self.btn_auto, self.btn_manual]: b.setEnabled(False)

            self.collect_worker = CollectWorker(self.hb_thread, self.vision_thread, self.taught_joints, is_auto)
            self.collect_worker.log_msg.connect(self.print_log)
            self.collect_worker.wait_auth.connect(self.show_auth_button)

            def on_finish():
                self.btn_calc.setEnabled(True)
                self.btn_auth.setVisible(False)
                for b in [self.btn_soft, self.btn_rec, self.btn_load, self.btn_auto, self.btn_manual]: b.setEnabled(
                    True)

            self.collect_worker.finished.connect(on_finish)
            self.collect_worker.start()

    def show_auth_button(self, current, total):
        self.btn_auth.setText(f"✔️ 误差达标，放行采集 ( {current}/{total} )")
        self.btn_auth.setVisible(True)

    def auth_next_step(self):
        self.btn_auth.setVisible(False)
        self.print_log("🚦 授权通过，执行拍照并前往下一位点...")
        if self.collect_worker:
            self.collect_worker.step_event.set()

    def calc_matrix(self):
        ok, msg = run_calibration()
        self.print_log(msg)
        if ok:
            QMessageBox.information(self, "成功", "魔法矩阵解算成功并已保存！")

    def closeEvent(self, e):
        if self.collect_worker: self.collect_worker.abort = True
        if self.hb_thread: self.hb_thread.running = False
        if self.vision_thread: self.vision_thread.running = False
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CyberCalibStationGUI()
    window.show()
    sys.exit(app.exec())