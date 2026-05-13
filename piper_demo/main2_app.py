#!/usr/bin/env python3
# -*-coding:utf8-*-
import sys
import os
import time
import json
import cv2
import difflib  # 🌟 引入了字符模糊匹配库
import numpy as np
import open3d as o3d
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QPushButton, QLabel, QGroupBox, QInputDialog,
                               QDoubleSpinBox, QSpinBox, QTextEdit, QMessageBox, QGridLayout, QComboBox)
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor

from hardware_engine import RobotHardware
from slow_brain import SlowBrain
from skills import GraspSkill, ProbeSkill

class VideoLabel(QLabel):
    bbox_selected = Signal(list) 
    def __init__(self, parent=None):
        super().__init__(parent)
        self.drawing = False; self.start_p = self.end_p = None; self.setAlignment(Qt.AlignCenter)
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton: self.drawing = True; self.start_p = self.end_p = event.position().toPoint()
    def mouseMoveEvent(self, event):
        if self.drawing: self.end_p = event.position().toPoint(); self.update()
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False; self.end_p = event.position().toPoint()
            if self.pixmap():
                orig_x1, orig_y1, orig_x2, orig_y2 = self.map_to_original()
                if abs(orig_x2 - orig_x1) > 10: self.bbox_selected.emit([orig_x1, orig_y1, orig_x2, orig_y2])
            self.start_p = self.end_p = None; self.update()
    def map_to_original(self):
        lw, lh = self.width(), self.height(); pw, ph = self.pixmap().width(), self.pixmap().height()
        ox, oy = (lw - pw) / 2.0, (lh - ph) / 2.0
        def sc(val, off, sca, orig): return int(max(0, min(orig, (val - off) / sca * orig)))
        return sc(min(self.start_p.x(), self.end_p.x()), ox, pw, 1280), sc(min(self.start_p.y(), self.end_p.y()), oy, ph, 720), sc(max(self.start_p.x(), self.end_p.x()), ox, pw, 1280), sc(max(self.start_p.y(), self.end_p.y()), oy, ph, 720)
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.start_p and self.end_p:
            painter = QPainter(self); painter.setPen(QPen(QColor(0, 255, 0), 2, Qt.DashLine))
            painter.drawRect(min(self.start_p.x(), self.end_p.x()), min(self.start_p.y(), self.end_p.y()), abs(self.end_p.x() - self.start_p.x()), abs(self.end_p.y() - self.start_p.y()))

class CyberArmGUI(QMainWindow):
    log_signal = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CyberGrasp - 智能全能管家版")
        self.resize(1600, 950)
        self.setStyleSheet("QMainWindow { background-color: #121212; color: #E0E0E0; } QLabel { color: #00FFCC; }")

        self.log_signal.connect(self.update_log_ui)
        self.hw = RobotHardware()
        self.setup_ui()
        
        self.brain = SlowBrain(self.log_signal.emit)
        self.skills = {"grasp": GraspSkill(self.hw, self.log_signal.emit), "probe": ProbeSkill(self.hw, self.log_signal.emit)}

        self.current_frame_data = None; self.pending_grasp_pose = None
        self.is_gripper_open = True
        self.presets = {}; self.load_presets()
        self.status_timer = QTimer(); self.status_timer.timeout.connect(self.update_ui_status)

    def setup_ui(self):
        central = QWidget(); self.setCentralWidget(central); layout = QHBoxLayout(central)

        v_layout = QVBoxLayout()
        self.lbl_video = VideoLabel(); self.lbl_video.setFixedSize(1100, 620); self.lbl_video.bbox_selected.connect(self.on_bbox_selected); v_layout.addWidget(self.lbl_video)
        self.log_txt = QTextEdit(); self.log_txt.setReadOnly(True); self.log_txt.setStyleSheet("background: #1E1E1E; color: #AAA; font-size: 14px;"); v_layout.addWidget(self.log_txt)
        layout.addLayout(v_layout, 3)

        ctrl_layout = QVBoxLayout()
        
        status_group = QGroupBox("📊 实时数据与连接"); sg_layout = QGridLayout(status_group)
        self.lbl_arm_pose = QLabel("末端: 待连接"); self.lbl_joint_pose = QLabel("关节: 待连接")
        sg_layout.addWidget(self.lbl_arm_pose, 0, 0, 1, 6); sg_layout.addWidget(self.lbl_joint_pose, 1, 0, 1, 6)
        self.lbl_efforts = []
        for i in range(6):
            lbl = QLabel(f"J{i+1}: 0.0"); lbl.setStyleSheet("color: #FFC107;"); self.lbl_efforts.append(lbl); sg_layout.addWidget(lbl, 2, i)
        self.btn_hw = QPushButton("🔌 启动硬件"); self.btn_hw.setStyleSheet("background: #009688; color: white; padding: 5px;"); self.btn_hw.clicked.connect(self.start_hardware); sg_layout.addWidget(self.btn_hw, 3, 0, 1, 6)
        ctrl_layout.addWidget(status_group)

        manual_group = QGroupBox("🕹️ 手动控制台"); mg_layout = QVBoxLayout(manual_group)
        top_ctrl_layout = QHBoxLayout()
        self.combo_mode = QComboBox(); self.combo_mode.addItems(["轴模式 (Joint)", "点位模式 (Pose)"]); self.combo_mode.currentIndexChanged.connect(self.change_ctrl_mode)
        self.spin_speed = QSpinBox(); self.spin_speed.setRange(1, 100); self.spin_speed.setValue(30); self.spin_speed.valueChanged.connect(self.update_speed)
        top_ctrl_layout.addWidget(QLabel("模式:")); top_ctrl_layout.addWidget(self.combo_mode); top_ctrl_layout.addWidget(QLabel("速度%: ")); top_ctrl_layout.addWidget(self.spin_speed)
        mg_layout.addLayout(top_ctrl_layout)

        jog_layout = QGridLayout(); jog_labels = ["J1(X)", "J2(Y)", "J3(Z)", "J4(RX)", "J5(RY)", "J6(RZ)"]
        for i in range(6):
            b_m = QPushButton("◀ -"); b_p = QPushButton("+ ▶"); lbl = QLabel(jog_labels[i]); lbl.setAlignment(Qt.AlignCenter)
            b_m.clicked.connect(lambda _, idx=i: self.jog_motion(idx, -1)); b_p.clicked.connect(lambda _, idx=i: self.jog_motion(idx, 1))
            jog_layout.addWidget(b_m, i, 0); jog_layout.addWidget(lbl, i, 1); jog_layout.addWidget(b_p, i, 2)
        mg_layout.addLayout(jog_layout)

        self.pose_input_widget = QWidget(); pi_layout = QGridLayout(self.pose_input_widget)
        self.spin_manual_poses = []
        for i in range(6):
            sp = QDoubleSpinBox(); sp.setRange(-1000, 1000); sp.setDecimals(1); self.spin_manual_poses.append(sp)
            pi_layout.addWidget(QLabel(["X:","Y:","Z:","RX:","RY:","RZ:"][i]), i // 3, (i % 3) * 2); pi_layout.addWidget(sp, i // 3, (i % 3) * 2 + 1)
        self.btn_send_pose = QPushButton("🚀 前往坐标"); self.btn_send_pose.clicked.connect(self.execute_manual_pose); pi_layout.addWidget(self.btn_send_pose, 2, 0, 1, 6)
        self.pose_input_widget.setVisible(False); mg_layout.addWidget(self.pose_input_widget); ctrl_layout.addWidget(manual_group)

        comp_group = QGroupBox("🛠️ 抓取参数 (mm)"); comp_layout = QGridLayout(comp_group)
        self.combo_ik = QComboBox(); self.combo_ik.addItems(["🥇 自动转正垂直下放", "🥈 保持模型原有姿态"]); comp_layout.addWidget(QLabel("姿态:"), 0, 0); comp_layout.addWidget(self.combo_ik, 0, 1, 1, 3)
        self.spin_x = QDoubleSpinBox(); self.spin_x.setRange(-500, 500); self.spin_y = QDoubleSpinBox(); self.spin_y.setRange(-500, 500); self.spin_z_offset = QDoubleSpinBox(); self.spin_z_offset.setRange(-500, 500)
        comp_layout.addWidget(QLabel("XYZ 补偿:"), 1, 0); comp_layout.addWidget(self.spin_x, 1, 1); comp_layout.addWidget(self.spin_y, 1, 2); comp_layout.addWidget(self.spin_z_offset, 1, 3)
        self.spin_tcp = QDoubleSpinBox(); self.spin_tcp.setRange(0, 300); self.spin_tcp.setValue(135.8); self.spin_hover = QDoubleSpinBox(); self.spin_hover.setRange(0, 300); self.spin_hover.setValue(50.0)
        comp_layout.addWidget(QLabel("TCP/悬停Z:"), 2, 0); comp_layout.addWidget(self.spin_tcp, 2, 1); comp_layout.addWidget(self.spin_hover, 2, 2)
        ctrl_layout.addWidget(comp_group)

        preset_group = QGroupBox("🏠 观测点管理"); preset_layout = QGridLayout(preset_group)
        self.combo_presets = QComboBox()
        self.btn_go_preset = QPushButton("🚀 前往"); self.btn_go_preset.clicked.connect(self.go_preset)
        self.btn_save_preset = QPushButton("💾 保存"); self.btn_save_preset.clicked.connect(self.save_preset)
        self.btn_gripper = QPushButton("🤏 切换夹爪"); self.btn_gripper.clicked.connect(self.toggle_gripper)
        preset_layout.addWidget(self.combo_presets, 0, 0, 1, 2); preset_layout.addWidget(self.btn_go_preset, 0, 2)
        preset_layout.addWidget(self.btn_save_preset, 1, 0, 1, 2); preset_layout.addWidget(self.btn_gripper, 1, 2)
        ctrl_layout.addWidget(preset_group)

        self.btn_voice = QPushButton("🎤 唤醒智能大脑 (语音对话)"); self.btn_voice.setStyleSheet("background: #2196F3; color: white; font-size: 16px; padding: 10px;"); self.btn_voice.clicked.connect(self.on_voice_command)
        ctrl_layout.addWidget(self.btn_voice)
        self.btn_grasp = QPushButton("🎯 手动：计算抓取安全路径"); self.btn_grasp.setStyleSheet("background: #FF5722; font-size: 16px; padding: 10px;"); self.btn_grasp.clicked.connect(self.on_manual_grasp_calc)
        ctrl_layout.addWidget(self.btn_grasp)
        self.btn_stop = QPushButton("🛑 紧急制动"); self.btn_stop.setStyleSheet("background: #D32F2F; color: white; font-size: 18px; padding: 15px; font-weight: bold;"); self.btn_stop.clicked.connect(self.emergency_stop)
        ctrl_layout.addWidget(self.btn_stop)

        layout.addLayout(ctrl_layout, 1)

    def log(self, msg): self.log_signal.emit(msg)
    def update_log_ui(self, msg): self.log_txt.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def start_hardware(self):
        ok, msg = self.hw.connect_all()
        if ok:
            calib_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calib_data", "2026-04-13_15-12-11_calibration.json")
            _, c_msg = self.hw.load_calibration(calib_file); self.log(c_msg)
            self.hw.vision_thread.frame_ready.connect(self.update_video); self.status_timer.start(100)
            self.btn_hw.setEnabled(False); self.hw.hb_thread.arm_speed = self.spin_speed.value(); self.log("✅ 控制总线接管。")
        else: QMessageBox.critical(self, "错误", msg)

    def update_video(self, data):
        self.current_frame_data = data
        rgb = cv2.cvtColor(data["color"], cv2.COLOR_BGR2RGB)
        self.lbl_video.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3*rgb.shape[1], QImage.Format_RGB888)).scaled(1100, 620, Qt.KeepAspectRatio))

    def update_ui_status(self):
        status = self.hw.get_arm_status()
        if not status: return
        p, j, m = status["pose"], status["joints"], status["motor"]
        self.lbl_arm_pose.setText(f"法兰: X:{p.X_axis/1000:.1f} Y:{p.Y_axis/1000:.1f} Z:{p.Z_axis/1000:.1f} | R: {p.RX_axis/1000:.1f}, {p.RY_axis/1000:.1f}, {p.RZ_axis/1000:.1f}°")
        self.lbl_joint_pose.setText(f"关节: J1:{j.joint_1/57324.84:.2f} J2:{j.joint_2/57324.84:.2f}")
        efforts = [m.motor_1.effort, m.motor_2.effort, m.motor_3.effort, m.motor_4.effort, m.motor_5.effort, m.motor_6.effort]
        for i in range(6): 
            self.lbl_efforts[i].setText(f"J{i+1}: {efforts[i]:.0f}"); self.lbl_efforts[i].setStyleSheet("color: red;" if abs(efforts[i]) > 1000 else "color: #FFC107;")

    def sync_physical_to_target(self):
        status = self.hw.get_arm_status()
        if status:
            j, p = status["joints"], status["pose"]
            self.hw.hb_thread.target_joints = [j.joint_1/57324.84, j.joint_2/57324.84, j.joint_3/57324.84, j.joint_4/57324.84, j.joint_5/57324.84, j.joint_6/57324.84]
            self.hw.hb_thread.target_pose = [p.X_axis/1000.0, p.Y_axis/1000.0, p.Z_axis/1000.0, p.RX_axis/1000.0, p.RY_axis/1000.0, p.RZ_axis/1000.0]

    def change_ctrl_mode(self, idx):
        if not self.hw.is_connected: return
        self.sync_physical_to_target()
        self.hw.hb_thread.ctrl_mode = 'joint' if idx == 0 else 'cartesian'
        self.pose_input_widget.setVisible(idx != 0)
        if idx != 0:
            for i in range(6): self.spin_manual_poses[i].setValue(self.hw.hb_thread.target_pose[i])

    def jog_motion(self, idx, direction):
        if not self.hw.is_connected: return
        self.sync_physical_to_target() 
        if self.hw.hb_thread.ctrl_mode == 'joint': self.hw.hb_thread.target_joints[idx] += direction * 0.05
        else: self.hw.hb_thread.target_pose[idx] += direction * (5.0 if idx < 3 else 1.0); self.spin_manual_poses[idx].setValue(self.hw.hb_thread.target_pose[idx])

    def execute_manual_pose(self):
        if not self.hw.is_connected or self.hw.hb_thread.ctrl_mode != 'cartesian': return
        for i in range(6): self.hw.hb_thread.target_pose[i] = self.spin_manual_poses[i].value()

    def update_speed(self, val):
        if self.hw.is_connected: self.hw.hb_thread.arm_speed = val

    def toggle_gripper(self):
        if not self.hw.is_connected: return
        self.is_gripper_open = not self.is_gripper_open
        self.hw.hb_thread.target_gripper = 80000 if self.is_gripper_open else 0
        self.log(f"夹爪状态: {'张开' if self.is_gripper_open else '闭合'}")

    # ================= 🌟 高级大脑分发 =================
    def on_voice_command(self):
        self.btn_voice.setText("🎤 正在聆听..."); self.btn_voice.setEnabled(False)
        self.brain.listen_voice(callback_text=self._on_asr_result, callback_status=self.log, callback_error=self._on_asr_error)

    def _on_asr_result(self, text):
        self.btn_voice.setText("🎤 唤醒智能大脑"); self.btn_voice.setEnabled(True)
        self.log(f"👤 听到: {text}"); self.brain.start_voice_interaction(text, self.handle_ai_intent)

    def _on_asr_error(self, err_msg):
        self.btn_voice.setText("🎤 唤醒智能大脑"); self.btn_voice.setEnabled(True); self.log(f"⚠️ 结束: {err_msg}")

    def handle_ai_intent(self, intent_data):
        action = intent_data.get("action", "chat")
        reply_text = intent_data.get("reply", "收到。")
        
        # 1. 聊天/拒答 (只动嘴，不动手)
        if action == "chat":
            self.brain.play_tts(reply_text); self.log(f"💬 对话: {reply_text}"); return

        # 2. 视觉任务
        if action in ["grasp", "probe"]:
            target = intent_data.get("target", "none")
            if target == "none": return self.brain.play_tts("目标不明确，无法执行。")
            self.brain.play_tts(reply_text)
            cv2.imwrite("temp_vlm.jpg", self.current_frame_data["color"])
            
            def on_vlm_done(bboxes):
                if not bboxes: return self.brain.play_tts(f"画面中未找到{target}")
                b = bboxes[0]["bbox_2d"]
                self.hw.vision_thread.manual_bbox = [int(b[0]*1.28), int(b[1]*0.72), int(b[2]*1.28), int(b[3]*0.72)]
                if action == "grasp": self.on_manual_grasp_calc()
                elif action == "probe": self.on_probe_execution()
            self.brain.find_target_vision(target, "temp_vlm.jpg", on_vlm_done)

        # 3. 相对盲操移动
        elif action == "move":
            targets = intent_data.get("targets", {})
            def execute_moves():
                self.sync_physical_to_target(); self.hw.hb_thread.ctrl_mode = 'cartesian'
                mapping = {"X": 0, "Y": 1, "Z": 2, "RX": 3, "RY": 4, "RZ": 5}
                for axis, val in targets.items():
                    if axis.upper() in mapping: self.hw.hb_thread.target_pose[mapping[axis.upper()]] += float(val)
                self.log(f"🚀 盲操移动: {targets}")
            self.brain.play_tts(reply_text, execute_moves)

        # 4. 回预设点 (🌟 加入 difflib 模糊匹配容错机制)
        elif action == "go_preset":
            target_preset = intent_data.get("target_preset", "")
            def execute_preset():
                # 第 1 步：尝试精准/包含匹配
                for key, joints in self.presets.items():
                    if target_preset in key or key in target_preset:
                        self.hw.hb_thread.ctrl_mode = 'joint'; self.hw.hb_thread.target_joints = joints.copy()
                        self.log(f"🏠 回归预设点: {key}"); return
                
                # 第 2 步：智能谐音纠错 (解决 "一号预设点" 被听成 "一号预售点" 等问题)
                keys = list(self.presets.items())
                if keys:
                    key_names = [k[0] for k in keys]
                    matches = difflib.get_close_matches(target_preset, key_names, n=1, cutoff=0.4)
                    if matches:
                        best_key = matches[0]
                        self.hw.hb_thread.ctrl_mode = 'joint'; self.hw.hb_thread.target_joints = self.presets[best_key].copy()
                        self.log(f"🏠 智能纠错: 将 '{target_preset}' 匹配为 '{best_key}'")
                        return

                self.brain.play_tts("找不到此预设点。")
            self.brain.play_tts(reply_text, execute_preset)

        # 5. 开关夹爪
        elif action == "gripper":
            state = intent_data.get("state", "open")
            def execute_grip():
                self.hw.hb_thread.target_gripper = 80000 if state == "open" else 0
            self.brain.play_tts(reply_text, execute_grip)

    def on_bbox_selected(self, bbox):
        if self.hw.vision_thread: self.hw.vision_thread.manual_bbox = bbox

    # ================= 执行逻辑 =================
    def on_manual_grasp_calc(self):
        if self.pending_grasp_pose:
            def exe_g():
                self.skills["grasp"].execute(self.pending_grasp_pose); self.pending_grasp_pose = None
                self.btn_grasp.setText("🎯 手动：计算抓取安全路径"); self.btn_grasp.setStyleSheet("background: #FF5722; font-size: 16px; padding: 10px;")
            return self.brain.play_tts("审查完毕，发车！", exe_g)

        box = self.hw.vision_thread.manual_bbox
        if not box: return QMessageBox.warning(self, "提示", "请画框！")
            
        target_6d, full_pcd, grippers = self.skills["grasp"].calculate_safe_pose(self.current_frame_data["color"], self.current_frame_data["depth"], self.current_frame_data["intrinsics"], box, self.spin_tcp.value())
        if not target_6d: return self.log("❌ 碰撞死胡同！")

        target_6d[0] += self.spin_x.value(); target_6d[1] += self.spin_y.value(); target_6d[2] += self.spin_z_offset.value()
        if "转正" in self.combo_ik.currentText():
            curr_rx = self.hw.get_arm_status()["pose"].RX_axis/1000.0
            target_6d[3] = 180.0 if curr_rx >= 0 else -180.0; target_6d[4] = 0.5 

        vis = o3d.visualization.Visualizer(); vis.create_window(window_name="查验", width=1280, height=720)
        vis.add_geometry(full_pcd)
        for g in grippers.to_open3d_geometry_list(): g.paint_uniform_color([0.0, 1.0, 0.0]); vis.add_geometry(g)
        vis.run(); vis.destroy_window()

        self.pending_grasp_pose = target_6d
        self.btn_grasp.setText("✅ 确认安全，发车"); self.btn_grasp.setStyleSheet("background: #4CAF50; color: white; font-weight:bold;")
        self.brain.play_tts("请检查屏幕，点击执行。")

    def on_probe_execution(self):
        box = self.hw.vision_thread.manual_bbox
        if not box: return QMessageBox.warning(self, "提示", "请画框！")
        try: t_len = self.spin_tcp.value(); h_z = self.spin_hover.value()
        except: t_len = 135.8; h_z = 50.0
        def exe_p(): self.skills["probe"].execute(self.current_frame_data["depth"], self.current_frame_data["intrinsics"], box, t_len, h_z)
        self.brain.play_tts("飞往目标上方进行按压。", exe_p)

    def emergency_stop(self):
        if not self.hw.is_connected: return
        self.log("🚨 急停触发！")
        self.skills["probe"].is_running = False; self.skills["grasp"].is_running = False 
        self.sync_physical_to_target(); self.pending_grasp_pose = None
        self.btn_grasp.setText("🎯 手动：计算抓取安全路径"); self.btn_grasp.setStyleSheet("background: #FF5722; font-size: 16px; padding: 10px;")

    def load_presets(self):
        try:
            with open("presets.json", 'r') as f: self.presets = json.load(f)
            self.combo_presets.addItems(list(self.presets.keys()))
        except: self.presets = {"默认点": [0, 0.25, -0.12, 0, 0.28, 0]}
    
    def save_preset(self):
        name, ok = QInputDialog.getText(self, "保存", "命名:")
        if ok and name:
            j = self.hw.get_arm_status()["joints"]
            self.presets[name] = [j.joint_1/57324.84, j.joint_2/57324.84, j.joint_3/57324.84, j.joint_4/57324.84, j.joint_5/57324.84, j.joint_6/57324.84]
            with open("presets.json", 'w') as f: json.dump(self.presets, f)
            self.combo_presets.addItem(name)

    def go_preset(self):
        name = self.combo_presets.currentText()
        if name in self.presets:
            self.hw.hb_thread.ctrl_mode = 'joint'; self.combo_mode.setCurrentIndex(0); self.hw.hb_thread.target_joints = self.presets[name].copy()

if __name__ == "__main__":
    app = QApplication(sys.argv); win = CyberArmGUI(); win.show(); sys.exit(app.exec())