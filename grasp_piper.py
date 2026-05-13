#!/usr/bin/env python3
# -*-coding:utf8-*-
import sys
import time
import os
import cv2
import json
import numpy as np
import torch
import open3d as o3d
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QGroupBox, QInputDialog,
                               QDoubleSpinBox, QSpinBox, QTextEdit, QMessageBox, QGridLayout, QComboBox)
from PySide6.QtCore import QThread, Signal, Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QPen

# 机械臂与相机相关 SDK
import pyrealsense2 as rs
from piper_sdk import *
from scipy.spatial.transform import Rotation as R

# ================= 路径配置 (解决 VSCode 相对路径报错) =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))

# GraspNet 相关模型导入
from graspnet import GraspNet, pred_decode
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image
from graspnetAPI import GraspGroup

# ================= 1. 交互式视频显示控件 =================
class VideoLabel(QLabel):
    bbox_selected = Signal(list) # 发送 [x1, y1, x2, y2]
    clear_bbox = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.drawing = False
        self.start_p = self.end_p = None
        self.setAlignment(Qt.AlignCenter)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.start_p = self.end_p = event.position().toPoint()
        elif event.button() == Qt.RightButton:
            self.clear_bbox.emit()
            self.start_p = self.end_p = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.drawing:
            self.end_p = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False
            self.end_p = event.position().toPoint()
            if self.pixmap():
                orig_x1, orig_y1, orig_x2, orig_y2 = self.map_to_original()
                if abs(orig_x2 - orig_x1) > 10:
                    self.bbox_selected.emit([orig_x1, orig_y1, orig_x2, orig_y2])
            self.start_p = self.end_p = None
            self.update()

    def map_to_original(self):
        label_w, label_h = self.width(), self.height()
        pix_w, pix_h = self.pixmap().width(), self.pixmap().height()
        offset_x = (label_w - pix_w) / 2.0
        offset_y = (label_h - pix_h) / 2.0
        
        def scale(val, offset, scaled, orig):
            return int(max(0, min(orig, (val - offset) / scaled * orig)))

        x1 = scale(min(self.start_p.x(), self.end_p.x()), offset_x, pix_w, 1280)
        y1 = scale(min(self.start_p.y(), self.end_p.y()), offset_y, pix_h, 720)
        x2 = scale(max(self.start_p.x(), self.end_p.x()), offset_x, pix_w, 1280)
        y2 = scale(max(self.start_p.y(), self.end_p.y()), offset_y, pix_h, 720)
        return x1, y1, x2, y2

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.start_p and self.end_p:
            painter = QPainter(self)
            painter.setPen(QPen(QColor(0, 255, 0), 2, Qt.DashLine))
            painter.drawRect(min(self.start_p.x(), self.end_p.x()), min(self.start_p.y(), self.end_p.y()),
                             abs(self.end_p.x() - self.start_p.x()), abs(self.end_p.y() - self.start_p.y()))

# ================= 2. 工作线程 =================
class PiperHeartbeatWorker(QThread):
    def __init__(self, piper):
        super().__init__()
        self.piper = piper
        self.running = True
        self.ctrl_mode = 'joint'
        self.target_joints = [0.0] * 6
        self.target_pose = [0.0] * 6 
        self.target_gripper = 0
        self.arm_speed = 30

    def run(self):
        while self.running:
            if self.ctrl_mode == 'joint':
                j = [round(q * 57324.84) for q in self.target_joints]
                self.piper.MotionCtrl_2(0x01, 0x01, self.arm_speed, 0x00)
                self.piper.JointCtrl(*j)
            else:
                p = [round(val * 1000) for val in self.target_pose]
                self.piper.MotionCtrl_2(0x01, 0x00, self.arm_speed, 0x00)
                self.piper.EndPoseCtrl(*p)
            
            self.piper.GripperCtrl(abs(self.target_gripper), 1000, 0x01, 0)
            time.sleep(0.005)

class VisionWorker(QThread):
    frame_ready = Signal(dict)
    
    def __init__(self):
        super().__init__()
        self.running = True
        self.manual_bbox = None

    def run(self):
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        profile = pipeline.start(config)
        align = rs.align(rs.stream.color)

        while self.running:
            try:
                frames = pipeline.wait_for_frames()
                aligned = align.process(frames)
                df, cf = aligned.get_depth_frame(), aligned.get_color_frame()
                if not df or not cf: continue

                c_img = np.asanyarray(cf.get_data())
                d_img = np.asanyarray(df.get_data())
                
                if self.manual_bbox:
                    b = self.manual_bbox
                    cv2.rectangle(c_img, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
                
                self.frame_ready.emit({"color": c_img, "depth": d_img, "intrinsics": cf.profile.as_video_stream_profile().intrinsics})
            
            except RuntimeError:
                continue
            except Exception as e:
                print(f"Vision Worker Error: {e}")
                continue

        pipeline.stop()

# ================= 3. 主界面 UI =================
class SimplifiedGraspGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CyberGrasp - 视觉抓取与标定微调中心")
        self.resize(1500, 950)
        
        self.presets = {}
        self.preset_file = os.path.join(ROOT_DIR, "presets.json")
        self.load_presets_from_file()
        
        self.setup_ui()
        self.setup_graspnet()
        self.load_calibration()
        
        self.piper = None
        self.hb_thread = None
        self.current_data = None
        self.is_gripper_open = True

    # ---------------- 预设位保存功能 ----------------
    def load_presets_from_file(self):
        if os.path.exists(self.preset_file):
            try:
                with open(self.preset_file, 'r', encoding='utf-8') as f:
                    self.presets = json.load(f)
            except Exception:
                pass
        
        if not self.presets:
            self.presets = {"默认起始观测位": [0.0, 0.25, -0.12, 0.0, 0.28, 0.0]}

    def save_presets_to_file(self):
        try:
            with open(self.preset_file, 'w', encoding='utf-8') as f:
                json.dump(self.presets, f, indent=4, ensure_ascii=False)
        except Exception as e:
            self.log(f"❌ 保存预设位文件失败: {e}")

    def update_preset_ui(self):
        self.combo_presets.clear()
        self.combo_presets.addItems(list(self.presets.keys()))

    def save_current_preset(self):
        if not self.piper:
            QMessageBox.warning(self, "错误", "请先启动硬件连接以获取真实位姿！")
            return
            
        name, ok = QInputDialog.getText(self, "保存当前位姿", "为当前观测点命名:")
        if ok and name:
            self.piper.GetArmStatus()
            jms = self.piper.GetArmJointMsgs().joint_state
            factor = 57324.84
            joints = [
                jms.joint_1 / factor, jms.joint_2 / factor, jms.joint_3 / factor,
                jms.joint_4 / factor, jms.joint_5 / factor, jms.joint_6 / factor
            ]
            self.presets[name] = joints
            self.save_presets_to_file()
            self.update_preset_ui()
            self.combo_presets.setCurrentText(name)
            self.log(f"💾 已保存当前物理姿态为观测点: [{name}]")

    def go_selected_preset(self):
        if not self.hb_thread: return
        name = self.combo_presets.currentText()
        if name in self.presets:
            self.sync_physical_to_target()
            self.combo_mode.setCurrentIndex(0) # 为了防碰撞，切换为关节模式飞行
            self.hb_thread.target_joints = self.presets[name].copy()
            self.log(f"🏠 正在前往观测点: [{name}]")

    def delete_selected_preset(self):
        name = self.combo_presets.currentText()
        if name in self.presets:
            del self.presets[name]
            self.save_presets_to_file()
            self.update_preset_ui()
            self.log(f"🗑️ 已删除观测点: [{name}]")
    # ----------------------------------------------

    def setup_graspnet(self):
        self.log("⏳ 正在加载 GraspNet 权重...")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4, is_training=False)
        
        ckpt_path = os.path.join(ROOT_DIR, 'logs', 'checkpoint-rs', 'checkpoint.tar')
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(ROOT_DIR, 'logs', 'log_rs', 'checkpoint.tar') 
            
        try:
            checkpoint = torch.load(ckpt_path) 
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.net.to(self.device)
            self.net.eval()
            self.log("✅ GraspNet 模型加载成功")
        except Exception as e:
            self.log(f"❌ 权重加载失败: {e}")

    def load_calibration(self):
        json_path = os.path.join(ROOT_DIR, "calib_data", "2026-04-13_15-12-11_calibration.json")
        if not os.path.exists(json_path):
            json_path = os.path.join(ROOT_DIR, "calib_hand_eye", "calib_data", "2026-04-13_15-12-11_calibration.json")

        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    calib_data = json.load(f)
                    
                translation = calib_data["position"]
                quaternion = calib_data["orientation"]
                
                T_cam2end = np.eye(4)
                T_cam2end[:3, :3] = R.from_quat(quaternion).as_matrix() 
                T_cam2end[:3, 3] = translation
                
                self.T_cam2end = T_cam2end
                self.log(f"✅ 成功加载 JSON 手眼标定数据: {os.path.basename(json_path)}")
            except Exception as e:
                self.log(f"❌ 解析 JSON 标定文件失败: {e}")
                self.T_cam2end = np.eye(4)
        else:
            self.T_cam2end = np.eye(4)
            self.log(f"⚠️ 未找到 JSON 标定文件，将使用单位阵替代")

    def setup_ui(self):
        self.setStyleSheet("QMainWindow { background-color: #121212; color: #E0E0E0; } QLabel { color: #00FFCC; }")
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # 左侧：视频显示
        v_layout = QVBoxLayout()
        self.lbl_video = VideoLabel()
        self.lbl_video.setFixedSize(1100, 620)
        self.lbl_video.bbox_selected.connect(self.on_bbox)
        self.lbl_video.clear_bbox.connect(self.on_clear_bbox)
        v_layout.addWidget(self.lbl_video)
        
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setStyleSheet("background: #1E1E1E; color: #AAA; font-family: Consolas;")
        v_layout.addWidget(self.log_txt)
        layout.addLayout(v_layout, 3)

        # 右侧：控制面板
        ctrl_layout = QVBoxLayout()
        
        status_group = QGroupBox("📊 实时姿态反馈")
        sg_layout = QGridLayout(status_group)
        self.lbl_arm_pose = QLabel("末端位姿: 等待连接...")
        self.lbl_joint_pose = QLabel("关节状态: 等待连接...")
        sg_layout.addWidget(self.lbl_arm_pose, 0, 0)
        sg_layout.addWidget(self.lbl_joint_pose, 1, 0)
        ctrl_layout.addWidget(status_group)

        # 抓取参数设置 UI
        param_group = QGroupBox("⚙️ 抓取参数设置 (TCP 补偿)")
        pg_layout = QGridLayout(param_group)
        
        self.spin_tcp = QDoubleSpinBox()
        self.spin_tcp.setRange(0, 300)
        self.spin_tcp.setValue(135.8) 
        
        self.spin_hover = QDoubleSpinBox()
        self.spin_hover.setRange(0, 300)
        self.spin_hover.setValue(50.0) 
        
        pg_layout.addWidget(QLabel("夹爪 TCP 长度 (mm):"), 0, 0)
        pg_layout.addWidget(self.spin_tcp, 0, 1)
        pg_layout.addWidget(QLabel("抓取上方悬停 (mm):"), 1, 0)
        pg_layout.addWidget(self.spin_hover, 1, 1)
        ctrl_layout.addWidget(param_group)

        mode_group = QGroupBox("🕹️ 模式与调节")
        mg_layout = QGridLayout(mode_group)
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["轴模式 (Joint)", "点位模式 (Pose)"])
        self.combo_mode.currentIndexChanged.connect(self.change_mode)
        mg_layout.addWidget(QLabel("控制模式:"), 0, 0)
        mg_layout.addWidget(self.combo_mode, 0, 1)
        
        self.spin_speed = QSpinBox()
        self.spin_speed.setRange(1, 100)
        self.spin_speed.setValue(30)
        mg_layout.addWidget(QLabel("运行速度 %:"), 1, 0)
        mg_layout.addWidget(self.spin_speed, 1, 1)
        ctrl_layout.addWidget(mode_group)

        # 动态观测点与夹爪控制
        preset_group = QGroupBox("🏠 动态观测点管理")
        preset_layout = QGridLayout(preset_group)
        
        self.combo_presets = QComboBox()
        self.update_preset_ui() # 刷新下拉框
        
        self.btn_go_preset = QPushButton("🚀 前往")
        self.btn_go_preset.clicked.connect(self.go_selected_preset)
        
        self.btn_add_preset = QPushButton("💾 保存当前")
        self.btn_add_preset.clicked.connect(self.save_current_preset)
        
        self.btn_del_preset = QPushButton("🗑️ 删除")
        self.btn_del_preset.clicked.connect(self.delete_selected_preset)
        
        preset_layout.addWidget(self.combo_presets, 0, 0, 1, 2)
        preset_layout.addWidget(self.btn_go_preset, 0, 2)
        preset_layout.addWidget(self.btn_add_preset, 1, 0)
        preset_layout.addWidget(self.btn_del_preset, 1, 1)
        
        self.btn_gripper = QPushButton("🤏 切换夹爪")
        self.btn_gripper.clicked.connect(self.toggle_gripper)
        preset_layout.addWidget(self.btn_gripper, 1, 2)
        
        ctrl_layout.addWidget(preset_group)

        manual_ctrl_group = QGroupBox("🛠️ 手动微调控制台")
        mc_layout = QVBoxLayout(manual_ctrl_group)
        jog_layout = QGridLayout()
        self.lbl_jog_names = []
        jog_labels = ["J1 (X)", "J2 (Y)", "J3 (Z)", "J4 (RX)", "J5 (RY)", "J6 (RZ)"]
        for i in range(6):
            b_m = QPushButton("◀ -")
            b_p = QPushButton("+ ▶")
            lbl = QLabel(jog_labels[i])
            lbl.setAlignment(Qt.AlignCenter)
            self.lbl_jog_names.append(lbl)
            b_m.clicked.connect(lambda _, idx=i: self.jog_motion(idx, -1))
            b_p.clicked.connect(lambda _, idx=i: self.jog_motion(idx, 1))
            jog_layout.addWidget(b_m, i, 0)
            jog_layout.addWidget(lbl, i, 1)
            jog_layout.addWidget(b_p, i, 2)
        mc_layout.addLayout(jog_layout)

        self.pose_input_widget = QWidget()
        pi_layout = QGridLayout(self.pose_input_widget)
        labels = ["X:", "Y:", "Z:", "RX:", "RY:", "RZ:"]
        self.spin_manual_poses = []
        for i in range(6):
            sp = QDoubleSpinBox()
            sp.setRange(-1000, 1000)
            sp.setDecimals(1)
            self.spin_manual_poses.append(sp)
            pi_layout.addWidget(QLabel(labels[i]), i // 3, (i % 3) * 2)
            pi_layout.addWidget(sp, i // 3, (i % 3) * 2 + 1)

        self.btn_send_pose = QPushButton("🚀 移动到指定的点位")
        self.btn_send_pose.clicked.connect(self.execute_manual_pose)
        pi_layout.addWidget(self.btn_send_pose, 2, 0, 1, 6)
        
        self.pose_input_widget.setVisible(False)
        mc_layout.addWidget(self.pose_input_widget)
        ctrl_layout.addWidget(manual_ctrl_group)

        self.btn_grasp = QPushButton("🎯 计算并执行抓取")
        self.btn_grasp.setMinimumHeight(50)
        self.btn_grasp.setStyleSheet("background: #FF5722; font-weight: bold; font-size: 16px;")
        self.btn_grasp.clicked.connect(self.process_grasp)
        ctrl_layout.addWidget(self.btn_grasp)

        self.btn_stop = QPushButton("🛑 紧急停止 🛑")
        self.btn_stop.setStyleSheet("background: #D32F2F; color: white; font-weight: bold; font-size: 16px;")
        self.btn_stop.clicked.connect(self.emergency_stop)
        ctrl_layout.addWidget(self.btn_stop)

        self.btn_start = QPushButton("🔌 启动硬件连接")
        self.btn_start.clicked.connect(self.start_hw)
        ctrl_layout.addWidget(self.btn_start)

        layout.addLayout(ctrl_layout, 1)

    # ================= 业务逻辑 =================
    def start_hw(self):
        try:
            self.piper = C_PiperInterface("can2") 
            self.piper.ConnectPort()
            self.piper.EnableArm(7)
            
            self.hb_thread = PiperHeartbeatWorker(self.piper)
            self.hb_thread.start()
            
            self.vis_thread = VisionWorker()
            self.vis_thread.frame_ready.connect(self.update_video)
            self.vis_thread.start()
            
            self.timer = QTimer()
            self.timer.timeout.connect(self.update_feedback)
            self.timer.start(100)
            self.btn_start.setEnabled(False)
            self.log("✅ 相机与机械臂通讯已建立")
        except Exception as e:
            self.log(f"❌ 启动硬件失败: {str(e)}")

    def update_video(self, data):
        self.current_data = data
        rgb = cv2.cvtColor(data["color"], cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.lbl_video.setPixmap(QPixmap.fromImage(img).scaled(1100, 620, Qt.KeepAspectRatio))

    def update_feedback(self):
        self.piper.GetArmStatus()
        p = self.piper.GetArmEndPoseMsgs().end_pose
        j = self.piper.GetArmJointMsgs().joint_state
        factor = 57324.84
        
        self.lbl_arm_pose.setText(f"末端位姿: X:{p.X_axis/1000:.1f} Y:{p.Y_axis/1000:.1f} Z:{p.Z_axis/1000:.1f}")
        self.lbl_joint_pose.setText(f"关节状态: J1:{j.joint_1/factor:.2f} J2:{j.joint_2/factor:.2f} J3:{j.joint_3/factor:.2f}")
        self.hb_thread.arm_speed = self.spin_speed.value()

    # ================= 手动微调逻辑 =================
    def sync_physical_to_target(self):
        if not self.piper: return
        self.piper.GetArmStatus()
        jms = self.piper.GetArmJointMsgs().joint_state
        pms = self.piper.GetArmEndPoseMsgs().end_pose
        try:
            factor = 57324.84
            self.hb_thread.target_joints = [
                jms.joint_1 / factor, jms.joint_2 / factor, jms.joint_3 / factor,
                jms.joint_4 / factor, jms.joint_5 / factor, jms.joint_6 / factor
            ]
            self.hb_thread.target_pose = [
                pms.X_axis / 1000.0, pms.Y_axis / 1000.0, pms.Z_axis / 1000.0,
                pms.RX_axis / 1000.0, pms.RY_axis / 1000.0, pms.RZ_axis / 1000.0
            ]
        except Exception:
            pass

    def jog_motion(self, idx, direction):
        if not self.hb_thread: return
        if self.combo_mode.currentIndex() == 0:
            self.hb_thread.target_joints[idx] += direction * 0.05
        else:
            step = 5.0 if idx < 3 else 1.0
            self.hb_thread.target_pose[idx] += direction * step
            self.spin_manual_poses[idx].setValue(self.hb_thread.target_pose[idx])

    def execute_manual_pose(self):
        if not self.hb_thread or self.combo_mode.currentIndex() != 1: return
        for i in range(6): self.hb_thread.target_pose[i] = self.spin_manual_poses[i].value()
        self.log(f"🚀 正前往绝对点位: {self.hb_thread.target_pose}")

    def change_mode(self, idx):
        if not self.hb_thread: return
        self.sync_physical_to_target() 
        
        if idx == 0:
            self.hb_thread.ctrl_mode = 'joint'
            labels = ["J1 (Rad)", "J2 (Rad)", "J3 (Rad)", "J4 (Rad)", "J5 (Rad)", "J6 (Rad)"]
            self.pose_input_widget.setVisible(False)
            self.log("🔀 已切换至：轴控制模式")
        else:
            self.hb_thread.ctrl_mode = 'cartesian'
            labels = ["X (mm)", "Y (mm)", "Z (mm)", "RX (°)", "RY (°)", "RZ (°)"]
            self.pose_input_widget.setVisible(True)
            for i in range(6): self.spin_manual_poses[i].setValue(self.hb_thread.target_pose[i])
            self.log("🔀 已切换至：点位控制模式")

        for i in range(6): self.lbl_jog_names[i].setText(labels[i])

    # ================= 可视化审查 =================
    def preview_grasp_in_open3d(self, best_grasp_group, full_pcd):
        self.log("👁️ 正在弹出 Open3D 窗口，请查验抓取安全性...")
        
        grippers = best_grasp_group.to_open3d_geometry_list()
        
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="请检查抓取安全性 (关闭此窗口后进行下一步)", width=1280, height=720)
        
        vis.add_geometry(full_pcd)
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        vis.add_geometry(coord)
        
        for g in grippers:
            g.paint_uniform_color([0.0, 1.0, 0.0]) # 绿色表示安全
            vis.add_geometry(g)
            
        vc = vis.get_view_control()
        vc.set_up(np.array([0, -1, 0])) 
        
        vis.run()
        vis.destroy_window()

    def process_grasp(self):
        if not self.vis_thread.manual_bbox:
            QMessageBox.warning(self, "提醒", "请先在画面上用鼠标左键画框选中物体！")
            return

        self.log("🧠 正在解算 6D 抓取位姿...")
        end_points, full_pcd = self.prepare_data()
        if end_points is None:
            self.log("❌ 目标区域点云不足，请重新画框！")
            return
        
        with torch.no_grad():
            preds = pred_decode(self.net(end_points))
        gg = GraspGroup(preds[0].detach().cpu().numpy())

        mfcdetector = ModelFreeCollisionDetector(np.asarray(full_pcd.points), voxel_size=0.01)
        collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=0.01)
        gg = gg[~collision_mask]
        
        gg.nms()
        gg.sort_by_score()
        
        world_z = np.array([0, 0, 1])
        dot_products = np.dot(gg.rotation_matrices[:, :, 0], world_z)
        gg = gg[np.degrees(np.arccos(np.clip(dot_products, -1.0, 1.0))) <= 30]

        if len(gg) == 0:
            self.log("❌ 找不到安全的抓取路径 (可能被桌子挡住或角度受限)")
            return

        self.preview_grasp_in_open3d(gg[0:1], full_pcd)

        best_g = gg[0]
        T_g2c = np.eye(4)
        T_g2c[:3,:3] = best_g.rotation_matrix
        T_g2c[:, [0, 2]] = T_g2c[:, [2, 0]]; T_g2c[:, 0] = -T_g2c[:, 0] 
        T_g2c[:3, 3] = best_g.translation

        curr_pose = self.piper.GetArmEndPoseMsgs().end_pose
        T_e2b = np.eye(4)
        T_e2b[:3, :3] = R.from_euler('xyz', [curr_pose.RX_axis/1000.0, curr_pose.RY_axis/1000.0, curr_pose.RZ_axis/1000.0], degrees=True).as_matrix()
        
        T_e2b[:3, 3] = [curr_pose.X_axis/1000000.0, curr_pose.Y_axis/1000000.0, curr_pose.Z_axis/1000000.0]

        T_grasp2base = T_e2b @ self.T_cam2end @ T_g2c
        
        # ================== TCP 逆向推算补偿 (结合 AI 自动深度) ==================
        tcp_offset_m = self.spin_tcp.value() / 1000.0 
        
        # 1. 直接从第一名姿态中提取 AI 预测的抓取深度 (转换为米)
        auto_plunge_m = best_g.depth 
        
        T_offset = np.eye(4)
        # 2. 偏移量 = 夹爪总长 - 深入距离
        # 也就是让机械臂少往后退 auto_plunge_m 这么多，物理指尖就会顺势往前插进物体内部！
        T_offset[2, 3] = -(tcp_offset_m - auto_plunge_m) 
        
        T_flange_target = T_grasp2base @ T_offset
        # ==============================================================================

        # 3. 顺便在左侧日志框里打印出来，让你能实时看到它想插多深、张多大
        self.log(f"💡 AI 建议深入补偿 (Depth): {auto_plunge_m * 1000:.1f} mm")
        self.log(f"💡 AI 建议夹爪张开 (Width): {best_g.width * 1000:.1f} mm")

        pos = T_flange_target[:3, 3] * 1000.0
        rot = R.from_matrix(T_flange_target[:3, :3]).as_euler('xyz', degrees=True)

        hover_z = self.spin_hover.value()
        final_pose = [pos[0], pos[1], pos[2] + hover_z, rot[0], rot[1], rot[2]] 
        
        msg = f"✅ 安全审查完毕。网络置信评分: {best_g.score:.2f}\n\n" \
              f"目標下降高度: {pos[2]:.1f} mm\n" \
              f"機械臂法蘭盤將前往上方懸停點:\n" \
              f"X: {final_pose[0]:.1f}, Y: {final_pose[1]:.1f}, Z: {final_pose[2]:.1f}\n" \
              f"RX: {final_pose[3]:.1f}, RY: {final_pose[4]:.1f}, RZ: {final_pose[5]:.1f}\n\n" \
              f"請確認是否讓機械臂起步前往該座標？"
              
        ans = QMessageBox.question(self, "執行最終確認", msg)
        
        if ans == QMessageBox.Yes:
            self.log("🚀 指令已確認，正在執行移動...")
            self.sync_physical_to_target() 
            self.combo_mode.setCurrentIndex(1) 
            self.hb_thread.target_pose = final_pose
            for i in range(6): self.spin_manual_poses[i].setValue(final_pose[i])
        else:
            self.log("🛑 用戶已取消抓取操作。")

    def prepare_data(self):
        d = self.current_data["depth"].astype(np.float32)
        c = (self.current_data["color"] / 255.0).astype(np.float32)[:,:,[2,1,0]]
        intr = self.current_data["intrinsics"]
        cam = CameraInfo(1280, 720, intr.fx, intr.fy, intr.ppx, intr.ppy, 1000.0)
        
        cloud = create_point_cloud_from_depth_image(d, cam, organized=True)
        
        full_mask = (d > 0) & (cloud[:,:,2] < 0.8)
        full_pcd = o3d.geometry.PointCloud()
        full_pcd.points = o3d.utility.Vector3dVector(cloud[full_mask])
        full_pcd.colors = o3d.utility.Vector3dVector(c[full_mask])
        
        b = self.vis_thread.manual_bbox
        roi_mask = np.zeros((720, 1280), dtype=bool)
        roi_mask[b[1]:b[3], b[0]:b[2]] = True
        
        target_mask = full_mask & roi_mask
        target_cloud = cloud[target_mask]
        
        tpcd = o3d.geometry.PointCloud(); tpcd.points = o3d.utility.Vector3dVector(target_cloud)
        try:
            plane_model, inliers = tpcd.segment_plane(0.015, 3, 1000)
            tpcd = tpcd.select_by_index(inliers, invert=True)
        except Exception:
            pass 
            
        points = np.asarray(tpcd.points)
        if len(points) == 0: return None, None
            
        idxs = np.random.choice(len(points), 20000, replace=(len(points)<20000))
        end_points = {'point_clouds': torch.from_numpy(points[idxs][np.newaxis].astype(np.float32)).to(self.device)}
        return end_points, full_pcd

    def emergency_stop(self):
        self.sync_physical_to_target()
        self.log("🚨 急停已觸發，目標鎖定為當前位姿，運動終止！")

    def toggle_gripper(self):
        if not self.hb_thread: return
        self.is_gripper_open = not self.is_gripper_open
        self.hb_thread.target_gripper = 0 if self.is_gripper_open else 80000

    def on_bbox(self, bbox): self.vis_thread.manual_bbox = bbox
    def on_clear_bbox(self): self.vis_thread.manual_bbox = None
    def log(self, msg): self.log_txt.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SimplifiedGraspGUI()
    win.show()
    sys.exit(app.exec())