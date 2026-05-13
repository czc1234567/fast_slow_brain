#!/usr/bin/env python3
# -*-coding:utf8-*-
import sys
import os
import time
import threading
import numpy as np
from scipy.spatial.transform import Rotation as R

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR) 

sys.path.append(PARENT_DIR)
sys.path.append(os.path.join(PARENT_DIR, 'models'))
sys.path.append(os.path.join(PARENT_DIR, 'dataset'))
sys.path.append(os.path.join(PARENT_DIR, 'utils'))

import torch
import open3d as o3d
from graspnet import GraspNet, pred_decode
from collision_detector import ModelFreeCollisionDetector
from graspnetAPI import GraspGroup
from data_utils import CameraInfo, create_point_cloud_from_depth_image

class BaseSkill:
    def __init__(self, hw_engine, ui_logger):
        self.hw = hw_engine
        self.log = ui_logger
        self.is_running = False

    def _wait_for_arrival(self, target_p, timeout=150):
        for _ in range(timeout):
            if not self.is_running: return False 
            curr = self.hw.get_arm_status()["pose"]
            dist = np.sqrt((curr.X_axis/1000.0 - target_p[0])**2 + (curr.Y_axis/1000.0 - target_p[1])**2 + (curr.Z_axis/1000.0 - target_p[2])**2)
            if dist < 8.0: 
                time.sleep(0.5); return True
            time.sleep(0.1)
        self.log("⚠️ 笛卡尔移动超时！")
        return False

    def _wait_for_joint_arrival(self, target_j, timeout=150):
        for _ in range(timeout):
            if not self.is_running: return False 
            curr = self.hw.get_arm_status()["joints"]
            curr_j = [curr.joint_1/57324.84, curr.joint_2/57324.84, curr.joint_3/57324.84, 
                      curr.joint_4/57324.84, curr.joint_5/57324.84, curr.joint_6/57324.84]
            if sum([abs(c - t) for c, t in zip(curr_j, target_j)]) < 0.1: 
                time.sleep(0.5); return True
            time.sleep(0.1)
        self.log("⚠️ 关节复位超时！")
        return False

class GraspSkill(BaseSkill):
    def __init__(self, hw_engine, ui_logger, device_str="cuda:0"):
        super().__init__(hw_engine, ui_logger)
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4, is_training=False)
        try:
            ckpt_path = os.path.join(PARENT_DIR, 'logs', 'log_rs', 'checkpoint.tar')
            if not os.path.exists(ckpt_path): ckpt_path = os.path.join(PARENT_DIR, 'logs', 'checkpoint-rs', 'checkpoint.tar')
            checkpoint = torch.load(ckpt_path) 
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.net.to(self.device); self.net.eval()
            self.log("✅ GraspNet 加载就绪")
        except Exception as e: self.log(f"⚠️ 未找到 GraspNet 权重 - {e}")

    def calculate_safe_pose(self, color_img, depth_img, intrinsics, bbox, tcp_offset):
        self.log("⏳ 正在进行神经网络高算力 6D 解算与碰撞剔除...")
        d = depth_img.astype(np.float32); c = (color_img / 255.0).astype(np.float32)[:,:,[2,1,0]]
        cam = CameraInfo(1280, 720, intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy, 1000.0)
        cloud = create_point_cloud_from_depth_image(d, cam, organized=True)
        
        full_mask = (d > 0) & (cloud[:,:,2] < 0.8)
        full_pcd = o3d.geometry.PointCloud(); full_pcd.points = o3d.utility.Vector3dVector(cloud[full_mask]); full_pcd.colors = o3d.utility.Vector3dVector(c[full_mask])
        
        roi_mask = np.zeros((720, 1280), dtype=bool); roi_mask[bbox[1]:bbox[3], bbox[0]:bbox[2]] = True
        target_cloud = cloud[full_mask & roi_mask]
        
        tpcd = o3d.geometry.PointCloud(); tpcd.points = o3d.utility.Vector3dVector(target_cloud)
        points = np.asarray(tpcd.points)
        if len(points) == 0: return None, None, None

        idxs = np.random.choice(len(points), 20000, replace=(len(points)<20000))
        end_points = {'point_clouds': torch.from_numpy(points[idxs][np.newaxis].astype(np.float32)).to(self.device)}

        with torch.no_grad(): preds = pred_decode(self.net(end_points))
        gg = GraspGroup(preds[0].detach().cpu().numpy())

        mfcdetector = ModelFreeCollisionDetector(np.asarray(full_pcd.points), voxel_size=0.01)
        collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=0.01)
        gg = gg[~collision_mask]; gg.nms(); gg.sort_by_score()
        if len(gg) == 0: return None, None, None
        best_g = gg[0]

        T_g2c = np.eye(4); T_g2c[:3,:3] = best_g.rotation_matrix
        T_g2c[:, [0, 2]] = T_g2c[:, [2, 0]]; T_g2c[:, 0] = -T_g2c[:, 0]; T_g2c[:3, 3] = best_g.translation

        curr_pose = self.hw.get_arm_status()["pose"]
        T_e2b = np.eye(4)
        T_e2b[:3, :3] = R.from_euler('xyz', [curr_pose.RX_axis/1000.0, curr_pose.RY_axis/1000.0, curr_pose.RZ_axis/1000.0], degrees=True).as_matrix()
        T_e2b[:3, 3] = [curr_pose.X_axis/1000000.0, curr_pose.Y_axis/1000000.0, curr_pose.Z_axis/1000000.0]

        T_grasp2base = T_e2b @ self.hw.T_cam2end @ T_g2c
        T_offset = np.eye(4); T_offset[2, 3] = -(tcp_offset / 1000.0 - best_g.depth) 
        T_flange_target = T_grasp2base @ T_offset

        pos = T_flange_target[:3, 3] * 1000.0
        rot = R.from_matrix(T_flange_target[:3, :3]).as_euler('xyz', degrees=True)
        target_6d = [pos[0], pos[1], pos[2], rot[0], rot[1], rot[2]]
        return target_6d, full_pcd, gg[0:1] 

    def execute(self, target_pose):
        if self.is_running: return
        self.is_running = True
        threading.Thread(target=self._grasp_task_thread, args=(target_pose,), daemon=True).start()

    def _grasp_task_thread(self, target_pose):
        curr_j = self.hw.get_arm_status()["joints"]
        start_joints = [curr_j.joint_1/57324.84, curr_j.joint_2/57324.84, curr_j.joint_3/57324.84, curr_j.joint_4/57324.84, curr_j.joint_5/57324.84, curr_j.joint_6/57324.84]

        self.log("🫱 [抓取 1/4] 张开夹爪 (80000)..."); self.hw.hb_thread.target_gripper = 80000; time.sleep(1.0) 
        self.log("🚀 [抓取 2/4] 直奔目标点..."); self.hw.hb_thread.ctrl_mode = 'cartesian'; self.hw.hb_thread.target_pose = target_pose.copy()
        if not self._wait_for_arrival(target_pose): return

        self.log("🤏 [抓取 3/4] 闭合夹爪 (0)..."); self.hw.hb_thread.target_gripper = 0; time.sleep(1.5) 
        self.log("⬆️ [抓取 4/4] 关节模式安全复位..."); self.hw.hb_thread.ctrl_mode = 'joint'; self.hw.hb_thread.target_joints = start_joints
        self._wait_for_joint_arrival(start_joints)

        self.log("✅ 抓取全流程执行完毕！"); self.is_running = False

class ProbeSkill(BaseSkill):
    def execute(self, depth_img, intrinsics, bbox, tcp_offset, hover_z):
        if self.is_running: return
        self.is_running = True
        threading.Thread(target=self._probe_task_thread, args=(depth_img, intrinsics, bbox, tcp_offset, hover_z), daemon=True).start()

    def _probe_task_thread(self, depth_img, intrinsics, bbox, tcp_offset, hover_z):
        self.log("🤏 [按压 0/4] 确保夹爪完全闭合 (0)..."); self.hw.hb_thread.target_gripper = 0; time.sleep(1.0)

        cx = int((bbox[0] + bbox[2]) / 2); cy = int((bbox[1] + bbox[3]) / 2)
        region = depth_img[max(0, cy-10):cy+10, max(0, cx-10):cx+10]
        valid_depths = region[region > 0]
        if len(valid_depths) == 0: self.log("❌ 目标区域深度无效！"); self.is_running = False; return
            
        z_m = np.median(valid_depths) / 1000.0; x_m = (cx - intrinsics.ppx) / intrinsics.fx * z_m; y_m = (cy - intrinsics.ppy) / intrinsics.fy * z_m
        pt_cam = np.array([x_m, y_m, z_m, 1.0])
        
        curr_status = self.hw.get_arm_status()["pose"]
        T_e2b = np.eye(4)
        T_e2b[:3, :3] = R.from_euler('xyz', [curr_status.RX_axis/1000.0, curr_status.RY_axis/1000.0, curr_status.RZ_axis/1000.0], degrees=True).as_matrix()
        T_e2b[:3, 3] = [curr_status.X_axis/1000000.0, curr_status.Y_axis/1000000.0, curr_status.Z_axis/1000000.0]
        
        pt_base = T_e2b @ self.hw.T_cam2end @ pt_cam
        target_rx = 180.0 if curr_status.RX_axis/1000.0 >= 0 else -180.0
        hover_pose = [pt_base[0] * 1000.0, pt_base[1] * 1000.0, (pt_base[2] * 1000.0) + hover_z + tcp_offset, target_rx, 0.5, curr_status.RZ_axis/1000.0]
        
        self.log(f"🚀 飞往目标上方悬停处..."); self.hw.hb_thread.ctrl_mode = 'cartesian'; self.hw.hb_thread.target_pose = hover_pose.copy()
        if not self._wait_for_arrival(hover_pose): return
            
        time.sleep(1.0); self.log("🔘 [按压] 启动微步进碰撞感知 (0.2mm/step)...")
        original_speed = self.hw.hb_thread.arm_speed; self.hw.hb_thread.arm_speed = 2 
        
        m_states = self.hw.get_arm_status()["motor"]
        base_efforts = [m_states.motor_1.effort, m_states.motor_2.effort, m_states.motor_3.effort, m_states.motor_4.effort, m_states.motor_5.effort, m_states.motor_6.effort]
        current_pose = hover_pose.copy(); step_size = 0.2; step_count = 0

        while self.is_running and step_count < 150: 
            curr_m = self.hw.get_arm_status()["motor"]
            curr_efforts = [curr_m.motor_1.effort, curr_m.motor_2.effort, curr_m.motor_3.effort, curr_m.motor_4.effort, curr_m.motor_5.effort, curr_m.motor_6.effort]
            delta_energy = sum([(c - b)**2 for c, b in zip(curr_efforts, base_efforts)])**0.5
            if delta_energy > 800.0:
                self.log(f"💥 接触确认！能量激增(E={delta_energy:.0f})。立即安全召回！")
                self._retract(hover_pose, original_speed); return
            current_pose[2] -= step_size; self.hw.hb_thread.target_pose = current_pose; step_count += 1; time.sleep(0.05)

        if self.is_running: self.log("⚠️ 达到最大下探深度，未触碰。"); self._retract(hover_pose, original_speed)

    def _retract(self, safe_hover_pose, original_speed):
        self.hw.hb_thread.arm_speed = original_speed; self.hw.hb_thread.target_pose = safe_hover_pose.copy(); self.is_running = False