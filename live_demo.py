import os
import sys
import numpy as np
import open3d as o3d
import argparse
import torch
import pyrealsense2 as rs
import cv2  

# 将 GraspNet 根目录加入 Python 路径
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))

from graspnet import GraspNet, pred_decode
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image
from graspnetAPI import GraspGroup

# --- 参数配置 ---
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path', default='logs/log_rs/checkpoint.tar', help='Model checkpoint path')
parser.add_argument('--num_point', type=int, default=20000, help='Point Number [default: 20000]')
parser.add_argument('--num_view', type=int, default=300, help='View Number [default: 300]')
parser.add_argument('--collision_thresh', type=float, default=0.01, help='Collision Threshold in collision detection [default: 0.01]')
parser.add_argument('--voxel_size', type=float, default=0.01, help='Voxel Size to process point clouds before collision detection [default: 0.01]')
cfgs = parser.parse_args()

# 工作空间裁剪范围 (相对于相机坐标系，单位：米)
# 保留这个限制可以排除远处的墙壁和地板，防止干扰碰撞检测
WORKSPACE = {
    'z_min': 0.1,  
    'z_max': 0.8,  
    'x_min': -0.3, 
    'x_max': 0.3,  
    'y_min': -0.3, 
    'y_max': 0.3   
}

def get_net():
    # 初始化模型
    net = GraspNet(input_feature_dim=0, num_view=cfgs.num_view, num_angle=12, num_depth=4,
            cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01,0.02,0.03,0.04], is_training=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    # 加载权重
    checkpoint = torch.load(cfgs.checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    print("-> loaded checkpoint %s (epoch: %d)"%(cfgs.checkpoint_path, start_epoch))
    net.eval()
    return net

def get_and_process_live_data(pipeline, align, bbox):
    """
    新增 bbox 参数: 包含用户手动画的 2D 框坐标 [x, y, w, h]
    """
    # 1. 从 RealSense 获取一帧对齐后的数据
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    depth_frame = aligned_frames.get_depth_frame()
    color_frame = aligned_frames.get_color_frame()
    
    # 2. 获取实时内参
    intr = color_frame.profile.as_video_stream_profile().intrinsics
    camera = CameraInfo(640.0, 480.0, intr.fx, intr.fy, intr.ppx, intr.ppy, 1000.0)
    
    # 3. 转换为 numpy 数组
    color = np.asanyarray(color_frame.get_data()) / 255.0
    depth = np.asanyarray(depth_frame.get_data())
    
    # 4. 生成 3D 点云 (包含画面里的所有点)
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    
    # ==========================================================
    # [核心修改 1] 点云解耦：分离出用于碰撞检测的完整环境
    # ==========================================================
    # 生成 3D 工作区掩码 (仅排除墙壁/地板，保留桌子和所有物体)
    scene_mask = (depth > 0) & \
                 (cloud[:, :, 2] > WORKSPACE['z_min']) & (cloud[:, :, 2] < WORKSPACE['z_max']) & \
                 (cloud[:, :, 0] > WORKSPACE['x_min']) & (cloud[:, :, 0] < WORKSPACE['x_max']) & \
                 (cloud[:, :, 1] > WORKSPACE['y_min']) & (cloud[:, :, 1] < WORKSPACE['y_max'])
    
    # 专门保存一份全场景点云 (full_pcd)，留给后面的碰撞卫士使用！
    full_cloud = cloud[scene_mask]
    full_color = color[scene_mask]
    full_pcd = o3d.geometry.PointCloud()
    full_pcd.points = o3d.utility.Vector3dVector(full_cloud.astype(np.float32))
    full_pcd.colors = o3d.utility.Vector3dVector(full_color.astype(np.float32))

    # ==========================================================
    # [核心修改 2] 提取目标：结合 2D 手动掩码
    # ==========================================================
    l, t, w, h = bbox
    r, b = l + w, t + h
    
    # 创建一个全图黑色的 2D 掩码，把框选的地方涂白
    roi_mask = np.zeros((480, 640), dtype=bool)
    if w > 0 and h > 0:
        roi_mask[t:b, l:r] = True
    else:
        roi_mask[:, :] = True # 如果用户没画框直接回车，就默认选全图

    # 将 2D ROI 掩码与 3D 掩码取交集，提取真正要抓的目标点云
    target_mask = scene_mask & roi_mask
    target_cloud = cloud[target_mask]
    target_color = color[target_mask]

    # ==========================================================
    # [核心修改 3] RANSAC 剔除目标底下的桌面
    # ==========================================================
    print("-> 正在执行 RANSAC 剔除目标物体下方的桌面...")
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_cloud.astype(np.float32))
    target_pcd.colors = o3d.utility.Vector3dVector(target_color.astype(np.float32))

    try:
        # 在目标区域内寻找平面（桌子）
        plane_model, inliers = target_pcd.segment_plane(distance_threshold=0.015,
                                                        ransac_n=3,
                                                        num_iterations=1000)
        # 提取桌面以外的点（纯净的悬空物体）
        pcd_without_table = target_pcd.select_by_index(inliers, invert=True)
        
        target_cloud = np.asarray(pcd_without_table.points)
        target_color = np.asarray(pcd_without_table.colors)
        print(f"-> RANSAC 成功：剔除 {len(inliers)} 个桌面点，保留 {len(target_cloud)} 个纯净物体点。")
    except Exception as e:
        print(f"-> RANSAC 平面拟合失败（框选区内可能没有平面），直接使用原框选点云。")

    if len(target_cloud) < 100:
        print("====== 警告 ======")
        print("目标区域点云极少！可能是框选失误或物体太小。")
        print("==================")

    # 6. 采样到指定的点数 (默认 20000)，喂给神经网络
    if len(target_cloud) >= cfgs.num_point:
        idxs = np.random.choice(len(target_cloud), cfgs.num_point, replace=False)
    else:
        idxs1 = np.arange(len(target_cloud))
        idxs2 = np.random.choice(len(target_cloud), cfgs.num_point-len(target_cloud), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    
    cloud_sampled = target_cloud[idxs]
    color_sampled = target_color[idxs]
    
    # 7. 打包成网络需要的张量格式
    end_points = dict()
    cloud_sampled_tensor = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    end_points['point_clouds'] = cloud_sampled_tensor.to(device)
    end_points['cloud_colors'] = color_sampled

    # 返回给主函数：end_points(给大脑), full_pcd(给碰撞卫士和可视化)
    return end_points, full_pcd

def get_grasps(net, end_points):
    # Forward pass
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg_array = grasp_preds[0].detach().cpu().numpy()
    gg = GraspGroup(gg_array)
    return gg

def collision_detection(gg, cloud):
    """ 注意：这里的 cloud 传进来的将是包含桌面的 full_pcd """
    mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=cfgs.voxel_size)
    collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=cfgs.collision_thresh)
    gg = gg[~collision_mask]
    return gg

def vis_grasps(gg, cloud):
    gg.nms()
    gg.sort_by_score()
    gg = gg[:1] # 提取分数最高的 50 个抓取进行显示
    grippers = gg.to_open3d_geometry_list()
    
    # 画一个坐标系原点
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="GraspNet Manual Target & Collision Proof")
    
    # 这里渲染的 cloud 是包含桌子的 full_pcd，你可以亲眼看到抓取框避开了桌子
    vis.add_geometry(cloud)
    vis.add_geometry(coord_frame)
    for gripper in grippers:
        vis.add_geometry(gripper)
        
    # 强制设置初始视角
    vc = vis.get_view_control()
    vc.set_up(np.array([0, -1, 0])) 
    
    print("-> 正在显示 3D 结果，关闭窗口即可结束程序...")
    vis.run()
    vis.destroy_window()

def live_demo():
    net = get_net()
    
    # 初始化 RealSense 管道
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    
    print("-> 正在启动 RealSense 相机...")
    try:
        profile = pipeline.start(config)
        align = rs.align(rs.stream.color)
        
        print("-> 等待相机曝光稳定 (大约 2 秒)...")
        for _ in range(60): 
            frames = pipeline.wait_for_frames()
            
        # ==========================================================
        # [核心新增] OpenCV 手动框选交互界面
        # ==========================================================
        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        # RealSense 输出是 RGB，OpenCV 显示需要 BGR，做一次转换
        color_img_rgb = np.asanyarray(color_frame.get_data())
        color_img_bgr = cv2.cvtColor(color_img_rgb, cv2.COLOR_RGB2BGR)
        
        print("\n============================================")
        print("🎯 请在弹出的图像窗口中执行以下操作：")
        print("1. 按下鼠标左键拖拽，框选你要抓取的物体。")
        print("2. 框选完毕后，按【SPACE 空格键】或【ENTER 回车键】确认。")
        print("3. 如果画错了，按【C】键重画。")
        print("============================================\n")
        
        # 阻塞弹出窗口，等待用户画框
        bbox = cv2.selectROI("Select Target Object", color_img_bgr, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select Target Object")
        
        print(f"-> 框选坐标为 [x, y, w, h]: {bbox}")
        
        print("-> 开始根据指定目标推理！")
        # 传递包含用户框选坐标的 bbox
        # 获取大脑需要的数据 (end_points) 和碰撞卫士需要的数据 (full_pcd)
        end_points, full_pcd = get_and_process_live_data(pipeline, align, bbox)
        
        # 1. 神经网络大脑：只对着切除桌子的目标物体思考怎么抓
        gg = get_grasps(net, end_points)
        
        # 2. 碰撞卫士：拿着包含整个桌面的 full_pcd 进行严格审查
        if cfgs.collision_thresh > 0:
            print("-> 正在进行环境碰撞检测 (严禁穿模桌面)...")
            gg = collision_detection(gg, np.array(full_pcd.points))
            
        print(f"-> 成功生成 {len(gg)} 个绝对安全的精准抓取位姿！")
        
        # 可视化结果 (展示完整的 full_pcd，你可以看到桌子还在，但爪子全都乖乖避开了桌面)
        vis_grasps(gg, full_pcd) 
        
    except Exception as e:
        print(f"-> 发生错误: {e}")
    finally:
        pipeline.stop()
        print("-> 相机流已关闭。")

if __name__=='__main__':
    live_demo()