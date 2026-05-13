#!/usr/bin/env python3
# -*-coding:utf8-*-
import time
import json
import os
import cv2
import numpy as np
import threading
import pyrealsense2 as rs
from piper_sdk import C_PiperInterface
from PySide6.QtCore import QThread, Signal
from scipy.spatial.transform import Rotation as R

class PiperHeartbeatWorker(QThread):
    def __init__(self, piper, hw_lock):
        super().__init__()
        self.piper = piper
        self.hw_lock = hw_lock 
        self.running = True
        self.ctrl_mode = 'joint'
        self.target_joints = [0.0] * 6
        self.target_pose = [0.0] * 6 
        self.target_gripper = 80000  # 默认张开
        self.arm_speed = 30

    def run(self):
        while self.running:
            with self.hw_lock:  # 锁死总线写入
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
                self.frame_ready.emit({
                    "color": c_img, "depth": d_img, 
                    "intrinsics": cf.profile.as_video_stream_profile().intrinsics
                })
            except Exception:
                pass
        pipeline.stop()

class RobotHardware:
    def __init__(self):
        self.piper = None
        self.hb_thread = None
        self.vision_thread = None
        self.is_connected = False
        self.T_cam2end = np.eye(4)
        self.sdk_lock = threading.Lock()

    def load_calibration(self, file_path):
        if not os.path.exists(file_path): return False, f"未找到标定文件: {file_path}"
        try:
            with open(file_path, 'r', encoding='utf-8') as f: calib_data = json.load(f)
            self.T_cam2end = np.eye(4)
            self.T_cam2end[:3, :3] = R.from_quat(calib_data["orientation"]).as_matrix() 
            self.T_cam2end[:3, 3] = calib_data["position"]
            return True, "✅ 手眼标定矩阵加载成功"
        except Exception as e: return False, f"解析标定文件失败: {e}"

    def connect_all(self):
        try:
            self.piper = C_PiperInterface("can2") 
            self.piper.ConnectPort(); self.piper.EnableArm(7)
            self.hb_thread = PiperHeartbeatWorker(self.piper, self.sdk_lock)
            self.hb_thread.start()
            self.vision_thread = VisionWorker(); self.vision_thread.start()
            self.is_connected = True
            return True, "✅ 硬件引擎启动成功"
        except Exception as e: return False, f"❌ 硬件启动失败: {e}"

    def get_arm_status(self):
        if not self.is_connected: return None
        with self.sdk_lock:
            try:
                self.piper.GetArmStatus()
                return {"joints": self.piper.GetArmJointMsgs().joint_state, 
                        "pose": self.piper.GetArmEndPoseMsgs().end_pose, 
                        "motor": self.piper.GetMotorStates()}
            except AttributeError: return None