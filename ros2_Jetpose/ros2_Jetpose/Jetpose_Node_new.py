#!/usr/bin/env python3
# foundation_pose_node.py
#
# ROS 2 Humble node that estimates 6‑DoF pose of a CAD model
# with FoundationPose + RealSense, and publishes results.

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String, Bool
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster
import os, sys

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}')

import pyrealsense2 as rs
from estimater import *
from datareader import *
from mask import *

def to_quat(R: np.ndarray) -> tuple:
    """Convert 3×3 rotation matrix to (x,y,z,w) quaternion."""
    q = np.empty(4, dtype=np.float64)
    t = np.trace(R)
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q[3] = 0.25 * s
        q[0] = (R[2,1] - R[1,2]) / s
        q[1] = (R[0,2] - R[2,0]) / s
        q[2] = (R[1,0] - R[0,1]) / s
    else:
        i = np.argmax([R[0,0], R[1,1], R[2,2]])
        if i == 0:
            s = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
            q[3] = (R[2,1] - R[1,2]) / s
            q[0] = 0.25 * s
            q[1] = (R[0,1] + R[1,0]) / s
            q[2] = (R[0,2] + R[2,0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
            q[3] = (R[0,2] - R[2,0]) / s
            q[0] = (R[0,1] + R[1,0]) / s
            q[1] = 0.25 * s
            q[2] = (R[1,2] + R[2,1]) / s
        else:
            s = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
            q[3] = (R[1,0] - R[0,1]) / s
            q[0] = (R[0,2] + R[2,0]) / s
            q[1] = (R[1,2] + R[2,1]) / s
            q[2] = 0.25 * s
    return q[0], q[1], q[2], q[3]

class Jetpose_Node(Node):
    def __init__(self):
        super().__init__("Jetpose_Node")

        # --- ROS parameters ---------------------------------------------------
        # self.declare_parameter("mesh_file", "/home/cv_ws/src/ros2_Jetpose/models/connector.obj")
        self.declare_parameter("mesh_file", "/home/cv_ws/src/ros2_Jetpose/models/base_2.obj")
        self.declare_parameter("est_refine_iter", 5)
        self.declare_parameter("track_refine_iter", 4)
        self.declare_parameter("debug", 0)
        # world_T_cam: 16‑element row‑major 4×4 giving world→camera
        

        p = self.get_parameter
        self.mesh_file        = p("mesh_file").get_parameter_value().string_value
        self.est_refine_iter  = p("est_refine_iter").value
        self.track_refine_iter= p("track_refine_iter").value
        self.debug            = p("debug").value
        self.debug_dir        = "/home/cv_ws/src/ros2_Jetpose/debug"
        # self.world_T_cam      = np.array(p("world_T_cam").value).reshape(4,4)
        self.parent_frame     = "camera"        # must match the frame that already exists
        self.child_frame      = "object"
        self.change           = False
        self.change_to        = ""

        # --- Publishers -------------------------------------------------------
        self.rot_pub  = self.create_publisher(Float64MultiArray, "detected_rotation_matrix", 10)
        self.pose_pub = self.create_publisher(PoseStamped,       "detected_object_pose",     10)
        self.tfb      = TransformBroadcaster(self)

        # one‑time mask acquisition (interactive)
        # self.mask = seg_create_mask()
        # if len(self.mask.shape) == 3:
        #     self.mask = cv2.cvtColor(self.mask, cv2.COLOR_BGR2GRAY)
        # self.mask = self.mask.astype(bool)

        # --- RealSense init ----------------------------------------------------
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        self.profile = self.pipeline.start(cfg)
        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.color_profile = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = self.color_profile.get_intrinsics()
        self.cam_K = np.array([[intr.fx, 0, intr.ppx],
                               [0, intr.fy, intr.ppy],
                               [0, 0, 1]], dtype=np.float64)

        # --- FoundationPose init ----------------------------------------------
        torch.backends.cudnn.benchmark = True
        print(self.mesh_file)
        mesh_load = trimesh.load(self.mesh_file, file_type='obj', force='mesh')
        mesh_load.apply_scale(0.01)
        print(f"Mesh loaded: {self.mesh_file}")
        self.bbox_to_origin, ext = trimesh.bounds.oriented_bounds(mesh_load)
        self.bbox = np.stack([-ext/2, ext/2], axis=0).reshape(2,3)
        # mesh = trimesh_add_pure_colored_texture(mesh_load,
        #                                         color=np.array([255,255,255]),
        #                                         resolution=10)
        mesh = mesh_load
        self.to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        self.bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)

        scorer  = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext() if torch.cuda.is_available() else None
        self.estimator = FoundationPose(model_pts=mesh.vertices,
                                        model_normals=mesh.vertex_normals,
                                        mesh=mesh,
                                        scorer=scorer,
                                        refiner=refiner,
                                        debug_dir=self.debug_dir,
                                        debug=self.debug,
                                        glctx=glctx)

        # --- processing loop ---------------------------------------------------
        self.i_frame = -1
        self.timer = self.create_timer(0.05, self.process_frame)

    # -------------------------------------------------------------------------
    def process_frame(self):
        frames = self.pipeline.wait_for_frames()
        f = self.align.process(frames)
        dframe = f.get_depth_frame()
        cframe = f.get_color_frame()
        if not dframe or not cframe:
            self.get_logger().warning("Empty RealSense frame")
            return

        depth = np.asanyarray(dframe.get_data()).astype(np.float32) * self.depth_scale
        color = np.asanyarray(cframe.get_data())

        H, W = color.shape[:2]
        depth[(depth < 1e-3) | (depth > 3.0)] = 0.0  # depth filter

        if self.i_frame == -1:
            # self.mask = seg_create_mask_rgb()
            self.mask = grounded_sam2_create_mask(image=color,
                                                  labels="green pole",
                                                  bbox_threshold=0.3,
                                                  text_threshold=0.2)
            if len(self.mask.shape) == 3:
                self.mask = cv2.cvtColor(self.mask, cv2.COLOR_BGR2GRAY)
            self.mask = self.mask.astype(bool)
        elif self.i_frame == 0:  # register
            pose = self.estimator.register(K=self.cam_K,
                                            rgb=color,
                                            depth=depth,
                                            ob_mask=self.mask,
                                            iteration=self.est_refine_iter)
        elif self.i_frame > 0:                  # track
            pose = self.estimator.track_one(rgb=color,
                                            depth=depth,
                                            K=self.cam_K,
                                            iteration=self.track_refine_iter)

            # ---- publish rotation matrix -----------------------------------------
            rot_msg = Float64MultiArray()
            rot_msg.data = pose.reshape(-1).tolist()
            self.rot_pub.publish(rot_msg)

            # ---- tf broadcast ----------------------------------------------------
            R = pose[:3, :3]
            t = pose[:3, 3]

            tfm = TransformStamped()
            tfm.header.stamp = self.get_clock().now().to_msg()
            tfm.header.frame_id = self.parent_frame      #  camera_frame
            tfm.child_frame_id  = self.child_frame       #  object
            tfm.transform.translation.x = float(t[0])
            tfm.transform.translation.y = float(t[1])
            tfm.transform.translation.z = float(t[2])
            qx,qy,qz,qw = to_quat(R)
            tfm.transform.rotation.x = float(qx)
            tfm.transform.rotation.y = float(qy)
            tfm.transform.rotation.z = float(qz)
            tfm.transform.rotation.w = float(qw)
            self.tfb.sendTransform(tfm)

        self.i_frame += 1

        if self.debug>=1:
            center_pose = pose@np.linalg.inv(self.to_origin)
            vis = draw_posed_3d_box(self.cam_K, img=color, ob_in_cam=center_pose, bbox=self.bbox)
            vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=self.cam_K, thickness=3, transparency=0, is_input_rgb=True)
            cv2.imshow('1', vis[...,::-1])
            cv2.waitKey(1)

def main():
    rclpy.init()
    node = Jetpose_Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pipeline.stop()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.7"
    main()
