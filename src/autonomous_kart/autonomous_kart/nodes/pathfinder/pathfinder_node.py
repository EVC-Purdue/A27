"""Pathfinder node: publishes the racing line, runs the controller in AUTONOMOUS, forwards laptop commands in MANUAL.

https://github.com/EVC-Purdue/A27/issues/10
https://github.com/EVC-Purdue/A27/issues/13
https://github.com/EVC-Purdue/A27/issues/33
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, Header, String

from autonomous_kart.common import QOS_HIGH, QOS_LOW, QOS_STATE, run_node
from autonomous_kart.nodes.pathfinder.controllers import base, make_controller
from autonomous_kart.nodes.pathfinder.line import load_line
from kart_interfaces.msg import (
    DriveCommand,
    KartTelemetry,
    Line,
    LinePoint,
    Plan,
    TrackedObjectArray,
)

NO_ODOM_WARN_PERIOD_S = 1.0


def to_inputs(
    time_s,
    odom,
    telemetry,
    tracks,
    line,
    telemetry_fresh=True,
    fallback_steering_rad=0.0,
):
    q = odom.pose.pose.orientation
    yaw_rad = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    vx_mps = odom.twist.twist.linear.x
    if telemetry_fresh:
        wheel_speed_mps = telemetry.wheel_speed
        steering_angle_rad = telemetry.steering_angle
        steering_motor_current_a = telemetry.steering_motor_current
    else:
        # When e_comms telemetry is absent or stale, avoid injecting bogus wheel_speed=0 lockup
        wheel_speed_mps = vx_mps
        steering_angle_rad = fallback_steering_rad
        steering_motor_current_a = 0.0
    return base.ControllerInputs(
        time_s=time_s,
        x_m=odom.pose.pose.position.x,
        y_m=odom.pose.pose.position.y,
        yaw_rad=yaw_rad,
        vx_mps=vx_mps,
        vy_mps=odom.twist.twist.linear.y,
        yaw_rate_radps=odom.twist.twist.angular.z,
        wheel_speed_mps=wheel_speed_mps,
        steering_angle_rad=steering_angle_rad,
        steering_motor_current_a=steering_motor_current_a,
        line=tuple(base.LinePoint(p.x, p.y, p.curvature, p.target_speed) for p in line.points),
        tracks=tuple(
            base.Track(
                o.id,
                o.object_class,
                o.footprint_size,
                o.position.x,
                o.position.y,
                o.velocity.x,
                o.velocity.y,
            )
            for o in tracks.objects
        ),
    )


def to_point_msg(point):
    return LinePoint(x=point.x_m, y=point.y_m, curvature=point.curvature_radpm, target_speed=point.target_speed_mps)


def to_plan_msg(header, plan):
    msg = Plan(header=header)
    msg.points = [to_point_msg(p) for p in plan.points]
    msg.cost_terms = list(plan.cost_terms)
    msg.step_costs = [cost for step in plan.step_costs for cost in step]
    msg.best_cost = plan.best_cost
    msg.cost_field_start = plan.cost_field_start_m
    msg.cost_field_step = plan.cost_field_step_m
    msg.cost_field = list(plan.cost_field)
    return msg


class PathfinderNode(Node):
    def __init__(self):
        super().__init__("pathfinder_node", automatically_declare_parameters_from_overrides=True)
        system_frequency_hz = self.get_parameter("system_frequency_hz").value
        self.manual_timeout_s = self.get_parameter("manual_timeout_s").value
        self.odom_timeout_s = self.get_parameter("odom_timeout_s").value
        self.telemetry_timeout_s = self.get_parameter("telemetry_timeout_s").value
        name = self.get_parameter("controller").value
        params = {k: p.value for k, p in self.get_parameters_by_prefix(name).items()}
        if name == "rl":
            params["pure_pursuit"] = {k: p.value for k, p in self.get_parameters_by_prefix("pure_pursuit").items()}
        self.controller = make_controller(name, params)
        self.get_logger().info(f"controller {name}")
        line_path = os.path.join(
            get_package_share_directory("autonomous_kart"), "lines", self.get_parameter("line_path").value
        )
        points = load_line(line_path)
        self.get_logger().info(f"line {line_path}, {len(points)} points")
        self.line_points = [to_point_msg(p) for p in points]

        self.system_state = None
        self.odom = None
        self.odom_time = None
        self.telemetry = KartTelemetry()
        self.telemetry_time = None
        self.tracks = TrackedObjectArray()
        self.manual_cmd = None
        self.manual_time = None
        self.last_cmd_steering = 0.0
        self.reported_crash_cause = None
        self.cmd_count = 0

        self.create_subscription(Odometry, "odom", self.on_odom, QOS_HIGH)
        self.create_subscription(TrackedObjectArray, "localization/tracks", self.on_tracks, QOS_HIGH)
        self.create_subscription(KartTelemetry, "e_comms/telemetry", self.on_telemetry, QOS_HIGH)
        self.create_subscription(String, "system_state", self.on_state, QOS_STATE)
        self.create_subscription(DriveCommand, "manual/command", self.on_manual, QOS_LOW)
        self.line_pub = self.create_publisher(Line, "pathfinder/line", QOS_HIGH)
        self.plan_pub = self.create_publisher(Plan, "pathfinder/plan", QOS_HIGH)
        self.cmd_pub = self.create_publisher(DriveCommand, "cmd_drive", QOS_HIGH)
        self.brake_pub = self.create_publisher(Bool, "mechanical_brake/command", QOS_HIGH)
        # Sim lockstep: one Header per tick, frame_id = cmd_drive messages published so far
        self.tick_pub = self.create_publisher(Header, "pathfinder/tick", QOS_LOW)
        self.planner_pub = self.create_publisher(String, "pathfinder/active_planner", QOS_STATE)
        self.planner_pub.publish(String(data=name))
        self.create_timer(1.0 / system_frequency_hz, self.tick)

    def on_odom(self, msg):
        self.odom = msg
        self.odom_time = self.get_clock().now()

    def on_tracks(self, msg):
        self.tracks = msg

    def on_telemetry(self, msg):
        self.telemetry = msg
        self.telemetry_time = self.get_clock().now()

    def on_manual(self, msg):
        self.manual_cmd = msg
        self.manual_time = self.get_clock().now()

    def on_state(self, msg):
        if msg.data != self.system_state:
            self.controller.reset()
            self.manual_cmd = None
            self.last_cmd_steering = 0.0
            self.reported_crash_cause = None
        self.system_state = msg.data

    def destroy_node(self):
        # A clean shutdown abandons the lap in progress, so a learning controller does not count it as a crash
        self.controller.reset()
        self.controller.close()
        return super().destroy_node()

    def tick(self):
        now = self.get_clock().now()
        line = Line()
        line.header.stamp = now.to_msg()
        line.header.frame_id = "odom"
        line.points = self.line_points
        self.line_pub.publish(line)

        # AUTONOMOUS runs the controller, MANUAL forwards fresh laptop commands, every other state commands no motion
        out = base.ControllerOutput()
        if self.system_state == "AUTONOMOUS":
            odom_fresh = (
                self.odom is not None
                and self.odom_time is not None
                and 0.0 <= (now - self.odom_time).nanoseconds * 1e-9 < self.odom_timeout_s
            )
            if not odom_fresh:
                warn_msg = "AUTONOMOUS but no odom received" if self.odom is None else "AUTONOMOUS but odom is stale"
                self.get_logger().warn(
                    warn_msg,
                    throttle_duration_sec=NO_ODOM_WARN_PERIOD_S,
                )
            else:
                odom_stamp = self.odom.header.stamp
                odom_time_s = odom_stamp.sec + odom_stamp.nanosec * 1e-9
                input_time_s = odom_time_s if odom_time_s > 0.0 else now.nanoseconds * 1e-9
                telemetry_fresh = (
                    self.telemetry_time is not None
                    and 0.0 <= (now - self.telemetry_time).nanoseconds * 1e-9 < self.telemetry_timeout_s
                )
                inputs = to_inputs(
                    input_time_s,
                    self.odom,
                    self.telemetry,
                    self.tracks,
                    line,
                    telemetry_fresh=telemetry_fresh,
                    fallback_steering_rad=self.last_cmd_steering,
                )
                out = self.controller.step(inputs)
                crash_cause = self.controller.crash_cause
                if crash_cause is not None and crash_cause != self.reported_crash_cause:
                    self.reported_crash_cause = crash_cause
                    self.get_logger().error(f"crash detected ({crash_cause}); stopping kart until state reset")
                if out.plan.points:
                    self.plan_pub.publish(to_plan_msg(line.header, out.plan))
        elif self.system_state == "MANUAL" and self.manual_cmd is not None:
            if (now - self.manual_time).nanoseconds * 1e-9 < self.manual_timeout_s:
                out = base.ControllerOutput(
                    speed_setpoint_mps=self.manual_cmd.speed_setpoint,
                    steering_rad=self.manual_cmd.steering,
                )

        self.last_cmd_steering = out.steering_rad
        cmd = DriveCommand()
        cmd.header.stamp = line.header.stamp
        cmd.speed_setpoint = out.speed_setpoint_mps
        cmd.steering = out.steering_rad
        cmd.electrical_brake = out.electrical_brake
        self.cmd_pub.publish(cmd)
        self.cmd_count += 1
        self.brake_pub.publish(Bool(data=out.mechanical_brake))
        self.tick_pub.publish(Header(stamp=line.header.stamp, frame_id=str(self.cmd_count)))


def main(args=None):
    run_node(PathfinderNode, args)


if __name__ == "__main__":
    main()
