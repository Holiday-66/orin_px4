#!/usr/bin/env python3

# --- allow this runner to import the shared modules one level up ---
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.task import Future
from scipy.spatial.transform import Rotation
import numpy as np
import time, sys, traceback

from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint, VehicleCommand,
    VehicleLocalPosition, VehicleStatus, VehicleAttitude, VehicleOdometry,
    VehicleRatesSetpoint
)
from geometry_msgs.msg import Vector3, PoseStamped

from parameters.ROSE_params import quad_params
from control.quadrotor_geoCtrl import QuadGeoCtrl
from traj.stopsign_traj import WaypointTraj


def wait_for_message(msg_type, node, topic, timeout=None, qos_profile=10):
    """
    Subscribe once to *topic* and block until the first message arrives
    or *timeout* (seconds) expires. Returns the message or None.
    """
    future = Future()
    sub = node.create_subscription(
        msg_type, topic,
        lambda msg: (not future.done()) and future.set_result(msg),
        qos_profile
    )
    start = node.get_clock().now()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if future.done():
            node.destroy_subscription(sub)
            return future.result()
        if timeout is not None:
            elapsed = (node.get_clock().now() - start).nanoseconds / 1e9
            if elapsed >= timeout:
                node.get_logger().error(f'Timed out waiting for {topic}')
                node.destroy_subscription(sub)
                return None
    return None


class OffboardControl(Node):
    """Two-stage (connector → stop sign) vision-in-the-loop offboard node."""

    def __init__(self) -> None:
        super().__init__('offboard_control_stop_sign')

        # -------------- 感知：两次前视位姿 --------------
        # 你可以把话题名改成你实际管线输出的名字；若没有，可先用同一个 /obj_pose 做占位
        pose_conn_msg = wait_for_message(PoseStamped, self, '/obj_pose', 200.0)
        if pose_conn_msg is None:
            self.get_logger().error("Failed to receive connector pose; exiting.")
            sys.exit(1)
        self.pose_conn = pose_conn_msg.pose.position  # ENU 坐标假设

        self.get_logger().info(f"Connector target ENU=({self.pose_conn.x:.2f},{self.pose_conn.y:.2f})")

        print("\nPress ENTER to start get stop sign pose...")
        input()

        pose_sign_msg = wait_for_message(PoseStamped, self, '/obj_pose', 200.0)
        if pose_sign_msg is None:
            self.get_logger().error("Failed to receive stop sign pose; exiting.")
            sys.exit(1)
        self.pose_sign = pose_sign_msg.pose.position  # ENU 坐标假设

        self.get_logger().info(f"Connector target ENU=({self.pose_conn.x:.2f},{self.pose_conn.y:.2f}) | "
                               f"StopSign target ENU=({self.pose_sign.x:.2f},{self.pose_sign.y:.2f})")
        
        print("\nPress ENTER to start control init...")
        input()

        # -------------- QoS --------------
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # -------------- Publishers --------------
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, '/fmu/in/vehicle_command', qos_profile)
        self.vehicle_rates_setpoint_publisher = self.create_publisher(
            VehicleRatesSetpoint, '/fmu/in/vehicle_rates_setpoint', qos_profile)

        # -------------- Subscribers --------------
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, '/fmu/out/vehicle_local_position',
            self.vehicle_local_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status',
            self.vehicle_status_callback, qos_profile)
        self.vehicle_attitude_subscriber = self.create_subscription(
            VehicleAttitude, '/fmu/out/vehicle_attitude',
            self.vehicle_attitude_callback, qos_profile)
        self.vehicle_odometry_subscriber = self.create_subscription(
            VehicleOdometry, '/fmu/out/vehicle_odometry',
            self.vehicle_odometry_callback, qos_profile)

        # 两路下视 IBVS 误差（dx,dy,dz），分别用于 connector / stop sign
        self.servo_conn_sub = self.create_subscription(
            Vector3, '/center_offset', self.servo_conn_callback, 10)
        self.servo_sign_sub = self.create_subscription(
            Vector3, '/vs_stop_sign', self.servo_sign_callback, 10)

        # -------------- State / Params --------------
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_status = VehicleStatus()
        self.vehicle_attitude = VehicleAttitude()
        self.vehicle_odometry = VehicleOdometry()

        self.state = [0, 0, 0] + [0, 0, 0] + [1, 0, 0, 0] + [0, 0, 0]
        self.fly_state = "BOOT"
        self.boot_frames = 0

        # 控制/轨迹
        self.control_frequency = quad_params['dt']  # 定时器周期（秒）
        self.controller = QuadGeoCtrl(quad_params, logging=True, L1thrust=True, offset=[0,0,0])

        # 起降与阈值
        self.landing_alt_default = -0.15   # NED：接近地面（示例）
        self.mission_accomplished = False

        # 伺服缓存（两路）
        self.servo_err_conn = np.zeros(3)
        self.servo_ts_conn = self.get_clock().now()
        self.servo_err_sign = np.zeros(2)
        self.servo_yaw = 0.0
        self.servo_ts_sign = self.get_clock().now()
        self.active_servo_source = None  # "conn" or "sign"

        # 伺服参数（可按需要调）
        self.servo_rate_hz = 25.0
        self.last_servo_cmd = self.get_clock().now()
        self.servo_cfg = {
            "conn": {
                "k_xy": 0.6, "step_xy": 0.05, "descent_rate": 0.01,
                "xy_tol": 0.03, "dropout": 0.15, "align_frames": 1,
                "landing_alt": -0.20  # 接近连接器高度时的下限（示例）
            },
            "sign": {
                "k_xy": 0.6, "step_xy": 0.075, "descent_rate": 0.01,
                "xy_tol": 0.03, "dropout": 0.15, "align_frames": 1,
                "landing_alt": -0.15, "yaw_tol": np.deg2rad(10.0), "step_yaw": np.deg2rad(5.0)  # stop sign 顶部附近高度（示例）
            }
        }
        self.align_count = 0  # 连续对准计数

        # 预留上一次 setpoint（hover-hold）
        self.prev_sp = TrajectorySetpoint()
        self.prev_sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
        self.prev_sp.position  = [0.0, 0.0, -1.0]
        self.prev_sp.velocity  = [0.0, 0.0, 0.0]
        self.prev_sp.acceleration = [0.0, 0.0, 0.0]
        self.prev_sp.jerk = [0.0, 0.0, 0.0]
        self.prev_sp.yaw       = 0.0
        self.prev_sp.yawspeed  = 0.0

        # -------------- 生成两段轨迹 --------------
        # 按你的 WaypointTraj 接口生成，h0 是进入几何阶段的“目标高度”
        self.h0_conn = 1.10
        self.h0_sign = 1.80
        self.vx0 = 1.0
        self.vy0 = 1.0

        self.traj_conn = WaypointTraj(
            h0=self.h0_conn, vy0=self.vy0, vx0=self.vx0,
            target_x=self.pose_conn.x, target_y=self.pose_conn.y
        )
        # self.traj_sign = WaypointTraj(
        #     h0=self.h0_sign, vy0=self.vy0, vx0=self.vx0,
        #     target_x=self.pose_sign.x, target_y=self.pose_sign.y
        # )

        # 初始航点用于进入 OFFBOARD 及 MOVE_TO_INITIAL
        init_state = self.traj_conn.update(0.0)
        self.initialReferencePosition = init_state['x']
        self.initial_waypoint = self.get_initiliazation_pos()
        self.reached_initial_waypoint = False

        self.current_traj = None  # 运行时绑定：traj_conn / traj_sign
        self.t_0 = self.get_clock().now().nanoseconds / 1e9  # 当前轨迹起点时间

        self.get_logger().info("Geometric controller initialized.")
        self.get_logger().info(f"Initial waypoint (ENU) = {self.initial_waypoint}")
        self.get_logger().info(f"Connector target ENU=({self.pose_conn.x:.2f},{self.pose_conn.y:.2f}) | "
                               f"StopSign target ENU=({self.pose_sign.x:.2f},{self.pose_sign.y:.2f})")

        print("\nPress ENTER to start control timer...")
        input()

        self.timer = self.create_timer(self.control_frequency, self.timer_callback)

    # ---------------------- Callbacks ----------------------
    def vehicle_local_position_callback(self, msg: VehicleLocalPosition):
        self.vehicle_local_position = msg

    def vehicle_attitude_callback(self, msg: VehicleAttitude):
        self.vehicle_attitude = msg

    def servo_conn_callback(self, msg: Vector3):
        if msg is None:
            self.get_logger().warn("Received None message in servo_conn_callback")
            return
        self.servo_err_conn[:] = [msg.x, msg.y, msg.z]
        self.servo_ts_conn = self.get_clock().now()

    def servo_sign_callback(self, msg: Vector3):
        if msg is None:
            self.get_logger().warn("Received None message in servo_sign_callback")
            return

        sin_theta = np.sin(-self.vehicle_local_position.heading)
        cos_theta = np.cos(-self.vehicle_local_position.heading)
        self.servo_err_sign[:] = [cos_theta*msg.x + sin_theta*msg.y, cos_theta*msg.y - sin_theta*msg.x]
        self.servo_yaw = msg.z
        self.servo_ts_sign = self.get_clock().now()
        

    def vehicle_odometry_callback(self, msg: VehicleOdometry):
        self.vehicle_odometry = msg
        # NED → ENU （注意 y,z 取反）
        self.state[0] = msg.position[0]
        self.state[1] = -msg.position[1]
        self.state[2] = -msg.position[2]
        self.state[3] = msg.velocity[0]
        self.state[4] = -msg.velocity[1]
        self.state[5] = -msg.velocity[2]
        self.state[6] = msg.q[0]
        self.state[7] = msg.q[1]
        self.state[8] = -msg.q[2]
        self.state[9] = -msg.q[3]
        self.state[10] = msg.angular_velocity[0]
        self.state[11] = -msg.angular_velocity[1]
        self.state[12] = -msg.angular_velocity[2]

    def vehicle_status_callback(self, msg: VehicleStatus):
        self.vehicle_status = msg

    # ---------------------- Helpers ----------------------
    def publish_offboard_control_heartbeat_signal(self, pos=False, vel=False, body_rate=False):
        msg = OffboardControlMode()
        msg.position = pos
        msg.velocity = vel
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = body_rate
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_vehicle_command(self, command, **params) -> None:
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.vehicle_command_publisher.publish(msg)

    def arm(self):
        """Send an arm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def disarm(self):
        """Send a disarm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info('Disarm command sent')

    def engage_offboard_mode(self):
        """Switch to offboard mode."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def land(self):
        """Switch to land mode."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Switching to land mode")

    def move_gripper(self, target_position):
        # ROSE: close=1.0, open=-1.0
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_ACTUATOR, param1=target_position)
        self.get_logger().info(f'Gripper -> {target_position:+.1f}')

    def get_initiliazation_pos(self):
        ref = self.initialReferencePosition.reshape(3,)
        return [ref[0], ref[1], ref[2]]  # ENU

    def move_to_initial_waypoint(self, sensitivity=0.3):
        # 当前 ENU 位置
        pos_curr = [self.state[0], self.state[1], self.state[2]]
        dis = np.linalg.norm(np.array(pos_curr) - np.array(self.initial_waypoint))
        self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        if dis >= sensitivity:
            sp = TrajectorySetpoint()
            sp.timestamp = int(self.get_clock().now().nanoseconds/1000)
            # ENU -> NED（y,z 取反）
            sp.position = [ self.initial_waypoint[0],
                           -self.initial_waypoint[1],
                           -self.initial_waypoint[2] ]
            sp.yaw = 0.0
            self.trajectory_setpoint_publisher.publish(sp)
            self.reached_initial_waypoint = False
        else:
            self.get_logger().info("Reached initial waypoint. Starting transit...")
            self.reached_initial_waypoint = True
            self.t_0 = self.get_clock().now().nanoseconds / 1e9

    def start_transit(self, which: str):
        """which in {'CONN','SIGN'}"""
        if which == 'CONN':
            self.fly_state = "TRANSIT_CONN"
            self.traj_conn = WaypointTraj(
                h0=self.h0_conn, vy0=self.vy0, vx0=self.vx0,
                target_x=self.pose_conn.x, target_y=self.pose_conn.y,
                current_x=self.vehicle_local_position.x, current_y=-self.vehicle_local_position.y
            )
            self.current_traj = self.traj_conn
        else:
            self.fly_state = "TRANSIT_SIGN"
            self.traj_sign = WaypointTraj(
                h0=self.h0_sign, vy0=self.vy0, vx0=self.vx0,
                target_x=self.pose_sign.x, target_y=self.pose_sign.y,
                current_x=self.vehicle_local_position.x, current_y=-self.vehicle_local_position.y
            )
            self.current_traj = self.traj_sign
        self.mission_accomplished = False
        self.t_0 = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(f">>> Enter {self.fly_state}")

    def geometric_tracking_control(self):
        """Rate-domain geometric control tracking for current_traj."""
        thrust_max = quad_params['thrust_max']
        self.publish_offboard_control_heartbeat_signal(pos=False, vel=False, body_rate=True)

        t = (self.get_clock().now().nanoseconds / 1e9) - self.t_0
        if self.current_traj is None:
            return 0.0

        if t <= self.current_traj.t_final:
            flat_output = self.current_traj.update(t)
            x = self.state
            control_input = self.controller.update(t, x, flat_output)
            f_cmd = control_input['cmd_thrust'][0]
            w_cmd = control_input['cmd_w'].flatten()

            thrust_ratio = [0.0, 0.0, -f_cmd/thrust_max]
            # ENU->NED on rates
            w_cmd[1] = -w_cmd[1]
            w_cmd[2] = -w_cmd[2]

            msg = VehicleRatesSetpoint()
            msg.roll = w_cmd[0]
            msg.pitch = w_cmd[1]
            msg.yaw = w_cmd[2]
            msg.thrust_body = thrust_ratio
            msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
            self.vehicle_rates_setpoint_publisher.publish(msg)
        else:
            self.mission_accomplished = True

        return t

    # ---------------------- IBVS ----------------------
    def servoing_step(self, source: str):
        """Generate local NED position setpoint using image error from 'conn' or 'sign'."""
        assert source in ("conn", "sign")
        cfg = self.servo_cfg[source]

        # 节流（按伺服频率）
        now = self.get_clock().now()
        dt = (now - self.last_servo_cmd).nanoseconds / 1e9
        if dt < 1.0 / self.servo_rate_hz:
            return

        # 选择误差与时间戳
        if source == "conn":
            err = self.servo_err_conn.copy()
            ts = self.servo_ts_conn
        elif source == "sign":
            err = self.servo_err_sign.copy()
            ts = self.servo_ts_sign
            if err is None or ts is None:
                self.get_logger().warn(f"[{source}] Incomplete servo command")
                err[0] = 1000.0
                err[1] = 1000.0
        else:
            self.get_logger().warn(f"[{source}] Unknown source")
            return

        # 当前 NED 位姿
        px = self.vehicle_local_position.x
        py = self.vehicle_local_position.y
        pz = self.vehicle_local_position.z  # NED: up负
        yaw_rad = self.vehicle_local_position.heading

        # 计算 XY 校正（受步长与比例限幅）
        dx_cmd = float(np.clip(cfg["k_xy"] * err[0], -cfg["step_xy"], cfg["step_xy"]))
        dy_cmd = float(np.clip(cfg["k_xy"] * err[1], -cfg["step_xy"], cfg["step_xy"]))

        # 是否允许下沉（进入容差带后再缓慢下降）
        if source == "conn":
            if (abs(err[0]) < cfg["xy_tol"]) and (abs(err[1]) < cfg["xy_tol"]):
                self.align_count += 1
                dz_target = pz + cfg["descent_rate"]  # 更“负”→下降
            else:
                self.align_count = 0
                dz_target = self.prev_sp.position[2]  # 保持
            yaw_cmd = 0.0
            target = np.array([2249/1000, -904.6/1000, dz_target], dtype=float)
        elif source == "sign":
            if (abs(err[0]) < cfg["xy_tol"]) and (abs(err[1]) < cfg["xy_tol"]) and (abs(self.servo_yaw) < cfg["yaw_tol"]):
                self.align_count += 1
                dz_target = pz + cfg["descent_rate"]
            else:
                self.align_count = 0
                dz_target = self.prev_sp.position[2]  # 保持

            if (abs(self.servo_yaw) < cfg["yaw_tol"]):
                yaw_cmd = yaw_rad
            else:
                yaw_cmd = yaw_rad + np.clip(self.servo_yaw, -cfg["step_yaw"], cfg["step_yaw"])
            
            target = np.array([2314/1000, 922/1000, dz_target], dtype=float)

        # target = np.array([px + dx_cmd, py + dy_cmd, dz_target], dtype=float)
        self.get_logger().info(f"{source}>>> target x: {dx_cmd:.4f}, y: {dy_cmd:.4f}, z: {dz_target:.2f}, yaw: {yaw_cmd:.2f}, d_yaw: {self.servo_yaw:.2f}")

        # 发布 NED setpoint
        self.publish_offboard_control_heartbeat_signal(pos=True)
        sp = TrajectorySetpoint()
        sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
        sp.position  = [float(target[0]), float(target[1]), float(target[2])]
        sp.velocity  = [0.0, 0.0, 0.0]
        sp.acceleration = [0.0, 0.0, 0.0]
        sp.jerk = [0.0, 0.0, 0.0]
        sp.yaw       = yaw_cmd
        sp.yawspeed  = 0.0
        self.trajectory_setpoint_publisher.publish(sp)

        self.prev_sp = sp
        self.last_servo_cmd = now

    # ---------------------- Main Timer (FSM) ----------------------
    def timer_callback(self) -> None:
        """
        BOOT → MOVE_TO_INITIAL → TRANSIT_CONN → SERVO_CONN → TRANSIT_SIGN → SERVO_SIGN → PERCHED / LAND → DISARM_WAIT → DONE
        """

        # 统一心跳
        if self.fly_state in ("TRANSIT_CONN", "TRANSIT_SIGN"):
            self.publish_offboard_control_heartbeat_signal(pos=False, vel=False, body_rate=True)
        else:
            self.publish_offboard_control_heartbeat_signal(pos=True, vel=False, body_rate=False)

        # ========= BOOT =========
        if self.fly_state == "BOOT":
            if not hasattr(self, "boot_frames"):
                self.boot_frames = 0
            # sp = TrajectorySetpoint()
            # sp.timestamp = int(self.get_clock().now().nanoseconds / 1e3)
            # sp.position = [ self.initial_waypoint[0], -self.initial_waypoint[1], -self.initial_waypoint[2] ]
            # sp.yaw = 0.0
            # self.trajectory_setpoint_publisher.publish(sp)
            self.boot_frames += 1
            offboard_bool = self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            arm_bool = self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED

            if self.boot_frames >= 10 and not offboard_bool:
                self.engage_offboard_mode()
            elif self.boot_frames >= 15 and offboard_bool and not arm_bool:
                self.arm()
    
            if offboard_bool and arm_bool:
                self.fly_state = "MOVE_TO_INITIAL"
                self.get_logger().info(">>> BOOT 完成，进入 MOVE_TO_INITIAL")
            return

        # ========= MOVE_TO_INITIAL =========
        if self.fly_state == "MOVE_TO_INITIAL":
            self.move_to_initial_waypoint()
            if self.reached_initial_waypoint:
                # 到达初始点 → 先去 connector
                self.start_transit('CONN')
            return

        # ========= TRANSIT_CONN =========
        if self.fly_state == "TRANSIT_CONN":
            self.geometric_tracking_control()
            if self.mission_accomplished:
                # 切换到 IBVS#1（抓取）
                self.prev_sp = TrajectorySetpoint()
                self.prev_sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
                self.prev_sp.position  = [
                    self.vehicle_local_position.x,
                    self.vehicle_local_position.y,
                    self.vehicle_local_position.z
                ]
                self.prev_sp.velocity = [0.0,0.0,0.0]
                self.prev_sp.acceleration = [0.0,0.0,0.0]
                self.prev_sp.jerk = [0.0,0.0,0.0]
                self.prev_sp.yaw = 0.0
                self.prev_sp.yawspeed = 0.0

                self.active_servo_source = "conn"
                self.align_count = 0
                self.fly_state = "SERVO_CONN"
                self.get_logger().info(">>> TRANSIT_CONN 完成 → SERVO_CONN")
            return

        # ========= SERVO_CONN（抓取）=========
        if self.fly_state == "SERVO_CONN":
            # timeout/hover-hold 在 servoing_step 内部处理
            self.servoing_step("conn")

            # 抓取判据：对准若干帧 + 高度门限（可选）
            cfg = self.servo_cfg["conn"]
            pz = self.vehicle_local_position.z
            # if self.align_count >= cfg["align_frames"] and pz <= cfg["landing_alt"]:
            #     self.get_logger().info(">>> Connector aligned → close gripper")
            #     self.move_gripper(1.0)  # 关夹
            #     # 简单确认：等待片刻（可替换为电流/IMU 触发）
            #     time.sleep(0.5)

            #     # 抓取完成 → 去 stop sign
            #     self.start_transit('SIGN')

            if self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_POSCTL:
                self.publish_offboard_control_heartbeat_signal(pos=False, vel=False, body_rate=True)
                time.sleep(3.0)
                self.publish_offboard_control_heartbeat_signal(pos=False, vel=False, body_rate=True)
                self.fly_state = "SERVO_CONN2"
                self.get_logger().info(">>> Posctl detected → SERVO_CONN2")
            return

        if self.fly_state == "SERVO_CONN2":
            offboard_bool = self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
            arm_bool = self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED

            self.get_logger().info(f">>> Offboard: {offboard_bool}, Armed: {arm_bool}")

            if not offboard_bool:
                self.engage_offboard_mode()
            
            # if offboard_bool and not arm_bool:
            #     self.arm()

            if offboard_bool:
                self.start_transit('SIGN')
                self.get_logger().info(">>> switch 完成，进入 TRANSIT_SIGN")

        # ========= TRANSIT_SIGN =========
        if self.fly_state == "TRANSIT_SIGN":
            self.geometric_tracking_control()
            if self.mission_accomplished:
                # 切换到 IBVS#2（对准 stop sign 顶部/边）
                self.prev_sp = TrajectorySetpoint()
                self.prev_sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
                self.prev_sp.position  = [
                    self.vehicle_local_position.x,
                    self.vehicle_local_position.y,
                    self.vehicle_local_position.z
                ]
                self.prev_sp.velocity = [0.0,0.0,0.0]
                self.prev_sp.acceleration = [0.0,0.0,0.0]
                self.prev_sp.jerk = [0.0,0.0,0.0]
                self.prev_sp.yaw = 0.0
                self.prev_sp.yawspeed = 0.0

                self.active_servo_source = "sign"
                self.align_count = 0
                self.fly_state = "SERVO_SIGN"
                self.get_logger().info(">>> TRANSIT_SIGN 完成 → SERVO_SIGN")
            return

        # ========= SERVO_SIGN（对准 + 栖停/挂靠）=========
        if self.fly_state == "SERVO_SIGN":
            cfg = self.servo_cfg["sign"]
            self.servoing_step("sign")
            pz = self.vehicle_local_position.z

            # 条件满足：进入“PERCHED”而不是直接 LAND/DISARM
            # if self.align_count >= cfg["align_frames"] and pz <= cfg["landing_alt"]:
                # self.fly_state = "PERCHED"
                # self.perch_start_ts = self.get_clock().now()
                # self.get_logger().info(">>> 对准 stop sign 完成 → PERCHED（保持）")
            return

        # ========= PERCHED（保持悬停/挂靠，不断喂同一 setpoint）=========
        if self.fly_state == "PERCHED":
            self.publish_offboard_control_heartbeat_signal(pos=True)
            # 重发 last setpoint 保持
            self.prev_sp.timestamp = int(self.get_clock().now().nanoseconds/1e3)
            self.trajectory_setpoint_publisher.publish(self.prev_sp)
            # 这里不自动 DISARM，避免高处断电；需要时可手动触发 LAND 流程
            return

        # ========= LAND / DISARM_WAIT（若你要在地面试验台落地）=========
        if self.fly_state == "LAND":
            self.land()
            self.fly_state = "DISARM_WAIT"
            self.land_start_ts = self.get_clock().now()
            return

        if self.fly_state == "DISARM_WAIT":
            if ((self.get_clock().now() - self.land_start_ts).nanoseconds > 4e9
                or self.vehicle_local_position.z > -0.05):
                self.disarm()
                self.fly_state = "DONE"
                self.get_logger().info(">>> 着陆并解锁完成，任务结束")
                exit(0)
            return

        if self.fly_state == "DONE":
            return


def main(args=None) -> None:
    print('Starting offboard control node (stop sign + connector)...')
    rclpy.init(args=args)
    offboard_control = OffboardControl()
    rclpy.spin(offboard_control)
    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("An error occurred:", e)
        traceback.print_exc()
