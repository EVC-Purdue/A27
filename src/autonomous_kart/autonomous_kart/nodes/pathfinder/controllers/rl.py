"""Online RL controller: the command is (1 - alpha) * pure pursuit + alpha * policy.

Alpha starts at 0, rises one step after each clean lap and falls after a crash. The actor trains online
against an ensemble of critics, using the lower confidence bound of their Q estimates.

https://github.com/EVC-Purdue/A27/issues/36
"""

import csv
import glob
import math
import os
from collections import deque
from typing import NamedTuple

import numpy as np

from autonomous_kart.nodes.pathfinder.controllers.base import (
    Controller,
    ControllerInputs,
    ControllerOutput,
)
from autonomous_kart.nodes.pathfinder.controllers.crash_detector import CrashDetector
from autonomous_kart.nodes.pathfinder.controllers.path import angle_between, clamp, distance
from autonomous_kart.nodes.pathfinder.controllers.pure_pursuit import PurePursuitController
from autonomous_kart.nodes.pathfinder.controllers.rl_net import Mlp
from autonomous_kart.nodes.pathfinder.controllers.rl_risk import CrashRiskModel, zero_nonfinite

LAP_FIELDS = (
    "lap",
    "outcome",
    "lap_time_s",
    "alpha",
    "mean_speed_mps",
    "updates",
    "critic_loss",
    "actor_loss",
    "max_cte_m",
    "q_std",
)

ACTION_DIM = 2  # normalized speed and steering
CRASH_STOP = ControllerOutput(speed_setpoint_mps=0.0, steering_rad=0.0, electrical_brake=1.0, mechanical_brake=True)


class PrevTick(NamedTuple):
    obs: np.ndarray
    action: np.ndarray
    s_m: float
    time_s: float
    prev_action: np.ndarray  # the action one tick before `action`


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _clip(value: float, limit: float) -> float:
    return clamp(value, -limit, limit)


def _finite_or(value: float, fallback: float) -> float:
    return float(value) if math.isfinite(value) else float(fallback)


def _evenly_spaced(idx: np.ndarray, count: int) -> np.ndarray:
    if len(idx) <= count:
        return idx
    return idx[np.linspace(0, len(idx) - 1, count, dtype=int)]


class RlController(Controller):
    name = "rl"

    def __init__(self, params: dict):
        super().__init__(params)
        self.lap_file = None  # file holding the current lap's transitions, so a restart can recover them
        pp_params = dict(params["pure_pursuit"])
        # A rejoin curve would replace the smooth pure pursuit command the policy is blended with
        pp_params["rejoin_start_cte_m"] = math.inf
        self.pure_pursuit = PurePursuitController(pp_params)
        self.wheelbase_m = pp_params["wheelbase_m"]
        self.max_steering_rad = pp_params["max_steering_rad"]
        self.max_speed_mps = params["max_speed_mps"]

        # Observation: kart state, command history, pure pursuit command, then line curvature ahead
        self.obs_scales = np.array(params["obs_scales"])
        self.obs_clips = np.array(params["obs_clips"])
        self.obs_curvature_gain_m = params["obs_curvature_gain_m"]
        self.obs_curvature_clip = params["obs_curvature_clip"]
        self.curvature_window_edges_m = params["curvature_window_edges_m"]
        self.curvature_window_samples = params["curvature_window_samples"]
        self.curvature_time_lookaheads_s = params["curvature_time_lookaheads_s"]
        self.time_lookahead_min_speed_mps = params["time_lookahead_min_speed_mps"]
        self.time_lookahead_min_m = params["time_lookahead_min_m"]
        self.time_lookahead_max_m = params["time_lookahead_max_m"]

        # Kinematic estimates
        self.pose_history_ticks = params["pose_history_ticks"]
        self.max_vy_mps = params["max_vy_mps"]
        self.max_ax_mps2 = params["max_ax_mps2"]
        self.vy_filter_tau_s = params["vy_filter_tau_s"]
        self.ax_filter_tau_s = params["ax_filter_tau_s"]
        self.max_steer_for_kin_rad = params["max_steer_for_kin_rad"]
        self.slip_min_speed_mps = params["slip_min_speed_mps"]
        self.slip_speed_floor_mps = params["slip_speed_floor_mps"]

        # Odom stamps
        self.nominal_dt_s = params["nominal_dt_s"]
        self.stamp_eps_s = params["stamp_eps_s"]
        self.max_tick_gap_s = params["max_tick_gap_s"]

        # Progress along the line above speed * dt * factor + margin is a position jump
        self.jump_min_speed_mps = params["jump_min_speed_mps"]
        self.jump_speed_factor = params["jump_speed_factor"]
        self.jump_margin_m = params["jump_margin_m"]

        # Exploration noise limits
        self.ou_min_dt_s = params["ou_min_dt_s"]
        self.ou_max_dt_s = params["ou_max_dt_s"]

        # Hazard score
        self.hazard_cte_weight = params["hazard_cte_weight"]
        self.hazard_sideslip_weight = params["hazard_sideslip_weight"]
        self.hazard_yaw_weight = params["hazard_yaw_weight"]
        self.hazard_slip_weight = params["hazard_slip_weight"]
        self.hazard_threshold = params["hazard_threshold"]
        self.max_critical_indices = params["max_critical_indices"]

        # Crash risk model fit
        self.risk_feature_max = params["risk_feature_max"]
        self.outward_min_cte_m = params["outward_min_cte_m"]
        self.risk_fit_min_ticks = params["risk_fit_min_ticks"]
        self.risk_fit_min_crash_ticks = params["risk_fit_min_crash_ticks"]
        self.risk_fit_max_clean_ticks = params["risk_fit_max_clean_ticks"]
        self.risk_fit_max_crash_ticks = params["risk_fit_max_crash_ticks"]

        # Learning details
        self.steer_smooth_weight = params["steer_smooth_weight"]
        self.risk_feature_dim = len(self.risk_feature_max)
        self.window_fractions = np.linspace(0.0, 1.0, self.curvature_window_samples).tolist()
        self.window_edges_m = list(zip(self.curvature_window_edges_m, self.curvature_window_edges_m[1:], strict=False))

        # Observation
        self.lookaheads_m = params["curvature_lookaheads_m"]
        self.history_ticks = params["command_history_ticks"]
        self.history_stride = params["command_history_stride"]
        self.history_len = len(range(0, self.history_ticks, self.history_stride))
        pp_col = len(self.obs_scales) + ACTION_DIM * self.history_len
        self.pure_pursuit_cols = list(range(pp_col, pp_col + ACTION_DIM))
        num_curvatures = len(self.lookaheads_m) + len(self.window_edges_m) + len(self.curvature_time_lookaheads_s)
        self.obs_dim = pp_col + ACTION_DIM + num_curvatures

        # Authority schedule
        self.warmup_laps = params["warmup_laps"]
        self.alpha_step = 1.0 / max(params["laps_to_full_authority"], 1)
        self.crash_alpha_steps = params["crash_alpha_steps"]
        self.clean_lap_max_cte_m = params["clean_lap_max_cte_m"]

        # Learning
        self.num_critics = params["num_critics"]
        self.layer_norm = params["layer_norm"]
        self.weight_decay = params["weight_decay"]
        self.gamma = params["gamma"]
        self.n_step = params["n_step"]
        self.target_tau = params["target_tau"]
        self.batch_size = params["batch_size"]
        self.huber_delta = params["huber_delta"]
        self.target_lcb_beta = params["target_lcb_beta"]
        self.actor_lcb_beta = params["actor_lcb_beta"]
        self.q_weight = params["q_weight"]
        self.imitation_weight = params["imitation_weight"]
        self.trust_region_weight = params["trust_region_weight"]
        self.trust_region_max_l2 = params["trust_region_max_l2"]
        self.smoothness_weight = params["smoothness_weight"]
        self.target_noise = params["target_noise"]
        self.target_noise_clip = params["target_noise_clip"]
        self.policy_delay = params["policy_delay"]
        self.update_every_ticks = params["update_every_ticks"]
        self.lap_end_updates = params["lap_end_updates"]
        self.warmup_pretrain_updates = params["warmup_pretrain_updates"]
        self.max_updates_per_tick = params["max_updates_per_tick"]
        self.decision_ticks = max(params["decision_ticks"], 1)
        self.crash_critic_only_fraction = params["crash_critic_only_fraction"]
        self.crash_focus_fraction = params["crash_focus_fraction"]

        # Exploration noise candidates, scored by the critics before one is driven
        self.exploration_candidates = params["exploration_candidates"]
        self.exploration_lcb_beta = params["exploration_lcb_beta"]
        self.exploration_q_margin = params["exploration_q_margin"]

        # Replay sampling
        self.recent_replay_fraction = params["recent_replay_fraction"]
        self.recent_replay_ticks = params["recent_replay_ticks"]
        self.critical_replay_fraction = params["critical_replay_fraction"]
        self.critical_replay_ticks = params["critical_replay_ticks"]

        # Exploration noise (Ornstein-Uhlenbeck, with separate time constants for speed and steering)
        self.exploration_sigma_speed = params["exploration_sigma_speed"]
        self.exploration_sigma_steer = params["exploration_sigma_steer"]
        self.exploration_tau_speed_s = params["exploration_tau_speed_s"]
        self.exploration_tau_steer_s = params["exploration_tau_steer_s"]
        self.exploration_min_scale = params["exploration_min_scale"]
        self.exploration_decay_laps = params["exploration_decay_laps"]
        self.warmup_noise_speed = params["warmup_noise_speed"]
        self.warmup_noise_steer = params["warmup_noise_steer"]

        # Reward
        self.progress_scale_mps = params["progress_scale_mps"]
        self.time_penalty = params["time_penalty"]
        self.cte_free_m = params["cte_free_m"]
        self.cte_base_weight = params["cte_base_weight"]
        self.cte_barrier_weight = params["cte_barrier_weight"]
        self.cte_outward_weight = params["cte_outward_weight"]
        self.sideslip_free_deg = params["sideslip_free_deg"]
        self.sideslip_weight = params["sideslip_weight"]
        self.yaw_excess_free_dps = params["yaw_excess_free_dps"]
        self.yaw_excess_weight = params["yaw_excess_weight"]
        self.wheel_slip_free = params["wheel_slip_free"]
        self.wheel_slip_weight = params["wheel_slip_weight"]
        self.action_smooth_weight = params["action_smooth_weight"]
        self.crash_penalty = params["crash_penalty"]

        # Crash risk model
        self.risk_weight = params["risk_weight"]
        self.risk_horizon_ticks = max(params["risk_horizon_ticks"], 1)
        self.risk_threshold = params["risk_threshold"]
        self.risk_warn_prob = params["risk_warn_prob"]
        self.risk_warn_lap_fraction = params["risk_warn_lap_fraction"]
        self.risk_warn_alpha_steps = params["risk_warn_alpha_steps"]

        # Persistence
        self.checkpoint_dir = os.path.expanduser(params["checkpoint_dir"])
        self.save_period_s = params["save_period_s"]
        self.snapshot_every_laps = params["snapshot_every_laps"]
        self.eval_snapshot = os.path.expanduser(params["eval_snapshot"])
        self.training = not bool(self.eval_snapshot)

        self.rng = np.random.default_rng()
        actor_sizes = [self.obs_dim, *[params["actor_hidden_units"]] * params["hidden_layers"], ACTION_DIM]
        critic_sizes = [self.obs_dim + ACTION_DIM, *[params["critic_hidden_units"]] * params["hidden_layers"], 1]
        critic_lr = params["critic_learning_rate"]
        actor_lr = params["actor_learning_rate"]

        def actor_net(**kwargs):
            return Mlp(actor_sizes, self.rng, params, tanh_out=True, **kwargs)

        self.actor = actor_net(lr=actor_lr)  # the policy being trained
        self.actor_target = actor_net()  # slow copy used in the critic targets
        self.driving_actor = actor_net()  # the policy that drives, updated from actor at lap ends
        self.clean_actor = actor_net()  # the policy from the last clean lap, restored after a crash
        self.best_actor = actor_net()  # the clean-lap policy with the highest alpha, written to snapshots
        self.critics = [
            Mlp(critic_sizes, self.rng, params, lr=critic_lr, weight_decay=self.weight_decay)
            for _ in range(self.num_critics)
        ]
        self.critic_targets = [Mlp(critic_sizes, self.rng, params) for _ in range(self.num_critics)]
        for copy in (self.actor_target, self.driving_actor, self.clean_actor, self.best_actor):
            copy.copy_from(self.actor)
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.copy_from(critic)

        # Replay buffer: a ring indexed by num_stored % capacity; num_stored counts every transition ever stored
        self.capacity = params["buffer_capacity"]
        self.buffer = {
            "obs": np.zeros((self.capacity, self.obs_dim), np.float32),
            "act": np.zeros((self.capacity, ACTION_DIM), np.float32),
            "rew": np.zeros(self.capacity, np.float32),
            "next_obs": np.zeros((self.capacity, self.obs_dim), np.float32),
            "hazard": np.zeros(self.capacity, np.float32),
            "done": np.zeros(self.capacity, np.float32),
            "risk_features": np.zeros((self.capacity, self.risk_feature_dim), np.float32),
            "risk": np.zeros(self.capacity, np.float32),
        }
        # One transition in the lap file: every buffer field except risk, as (name, width in floats)
        self.record_fields = [(k, v[0].size) for k, v in self.buffer.items() if k != "risk"]
        self.record_floats = sum(width for _, width in self.record_fields)
        self.num_stored = 0
        self.lap_start_index = 0  # value of `num_stored` when the current lap started
        self.critical_indices = []  # `num_stored` values of the transitions that ended in a crash or a near miss

        self.risk_model = CrashRiskModel(self.risk_feature_dim, params)
        self.crash_detector = CrashDetector(params)

        # Learner state that survives reset() and is saved in learner.npz
        self.alpha = 0.0
        self.best_alpha = 0.0
        self.has_clean_actor = False
        self.has_best_actor = False
        self.crashed_since_best = False
        self.laps = 0
        self.completed_laps = 0
        self.warmup_done = self.warmup_laps <= 0
        self.updates = 0
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0
        self._cancel_pending()

        self.line_s = None
        self.line_curvature = None
        self.line_length_m = 0.0
        self._cached_line = None
        self.reset()

        if self.eval_snapshot:
            data = np.load(self.eval_snapshot)
            self.driving_actor.load(data, "actor", weights_only=True)
            self.alpha = float(data["alpha"])
            self.risk_model.load(data)
        elif self.checkpoint_dir:
            os.makedirs(os.path.join(self.checkpoint_dir, "snapshots"), exist_ok=True)
            self.load()
            self._open_lap_file()

    def reset(self) -> None:
        self.pure_pursuit.reset()
        self.crash_detector.reset()
        self.crash_cause = None
        self.prev = None
        self.command_history = deque([(0.0, 0.0)] * self.history_ticks, maxlen=self.history_ticks)
        self.command_history_seeded = False
        self.pose_history = deque(maxlen=self.pose_history_ticks)
        self.vy_est = 0.0
        self.ax_est = 0.0
        self.prev_vx = None
        self.prev_steer = None
        self.prev_time = None
        self.ou_noise = np.zeros(ACTION_DIM, dtype=np.float64)
        self.lap_progress_m = 0.0
        self.lap_start_s = None
        self.last_save_s = None
        self.tick = 0
        self.held_policy = None
        self._reset_lap_stats()
        self._start_decision(None)
        if self.num_stored > self.lap_start_index:
            # Reset in the middle of a lap: its transitions stay in the buffer but the lap is abandoned
            self.lap_start_index = self.num_stored
            self._restart_lap_file()

    def _reset_lap_stats(self) -> None:
        self.lap_speed_sum = 0.0
        self.lap_ticks = 0
        self.lap_high_risk_ticks = 0
        self.lap_max_cte = 0.0

    def _start_decision(self, decision) -> None:
        # `decision` is the (obs, action) a transition is being accumulated for, or None to drop the current one
        self.decision = decision
        self.decision_reward = 0.0
        self.decision_hazard = 0.0
        self.decision_risk_features = np.zeros(self.risk_feature_dim, dtype=np.float32)

    # Kinematics & observation

    def _update_kinematics(
        self,
        t: float,
        x_m: float,
        y_m: float,
        yaw_rad: float,
        vx_mps: float,
        vy_mps: float,
        steering_angle_rad: float,
    ):
        dt = (t - self.prev_time) if self.prev_time is not None else 0.0
        if self.prev_time is not None and abs(dt) <= self.stamp_eps_s:
            # Duplicate odom stamp: the estimates and the pose history stay as they are
            return self.vy_est, self.ax_est, 0.0
        if self.prev_time is None or dt < -self.stamp_eps_s or dt > self.max_tick_gap_s:
            self.pose_history.clear()
            self.pose_history.append((t, x_m, y_m, yaw_rad))
            self.vy_est = _clip(vy_mps, self.max_vy_mps)
            self.ax_est = 0.0
            steer_rate = 0.0
        else:
            # With no measured vy, differentiate position over the pose history to smooth GPS jitter
            t0, x0, y0, yaw0 = self.pose_history[0]
            span = t - t0
            if vy_mps != 0.0:
                self.vy_est = _clip(vy_mps, self.max_vy_mps)
            elif span > 0.0:
                world_vx = (x_m - x0) / span
                world_vy = (y_m - y0) / span
                yaw_mid = yaw0 + 0.5 * _wrap_angle(yaw_rad - yaw0)
                vy_raw = -world_vx * math.sin(yaw_mid) + world_vy * math.cos(yaw_mid)
                vy_gain = dt / (self.vy_filter_tau_s + dt)
                self.vy_est = (1.0 - vy_gain) * self.vy_est + vy_gain * _clip(vy_raw, self.max_vy_mps)
            ax_gain = dt / (self.ax_filter_tau_s + dt)
            ax_raw = (vx_mps - self.prev_vx) / dt if self.prev_vx is not None else 0.0
            self.ax_est = (1.0 - ax_gain) * self.ax_est + ax_gain * _clip(ax_raw, self.max_ax_mps2)
            steer_rate = (steering_angle_rad - self.prev_steer) / dt if self.prev_steer is not None else 0.0
            self.pose_history.append((t, x_m, y_m, yaw_rad))
        self.prev_time = t
        self.prev_vx = vx_mps
        self.prev_steer = steering_angle_rad
        return self.vy_est, self.ax_est, steer_rate

    def _init_line_cache(self, line):
        gaps = [distance(a, b) for a, b in zip(line.points, line.points[1:], strict=False)]
        self.line_s = np.concatenate([[0.0], np.cumsum(gaps)])
        closing_m = distance(line.points[-1], line.points[0]) if line.is_loop else 0.0
        self.line_length_m = float(self.line_s[-1] + closing_m)
        self.line_curvature = np.array([p.curvature_radpm for p in line.points], dtype=np.float64)
        self._cached_line = line

    def _curvature_at_s(self, s_m: float, is_loop: bool) -> float:
        if is_loop and self.line_length_m > 0.0:
            s_m = s_m % self.line_length_m
        else:
            s_m = clamp(s_m, 0.0, float(self.line_s[-1]))
        idx = int(np.searchsorted(self.line_s, s_m, side="left"))
        if idx >= len(self.line_curvature):
            idx = 0 if is_loop else len(self.line_curvature) - 1
        return float(self.line_curvature[idx])

    def _window_peak_curvature(self, s0: float, d_start: float, d_end: float, is_loop: bool) -> float:
        # Sample points across the window and keep the signed curvature with largest magnitude
        best = 0.0
        for frac in self.window_fractions:
            k = self._curvature_at_s(s0 + d_start + frac * (d_end - d_start), is_loop)
            if abs(k) > abs(best):
                best = k
        return best

    def _curvature_preview(self, s_m: float, vx: float, is_loop: bool) -> list:
        # Line curvature at fixed distances ahead, its peak over distance windows, and at fixed times ahead
        at_distance = [self._curvature_at_s(s_m + d, is_loop) for d in self.lookaheads_m]
        window_peak = [self._window_peak_curvature(s_m, d0, d1, is_loop) for d0, d1 in self.window_edges_m]
        speed = max(vx, self.time_lookahead_min_speed_mps)
        time_distances_m = [
            clamp(speed * t, self.time_lookahead_min_m, self.time_lookahead_max_m)
            for t in self.curvature_time_lookaheads_s
        ]
        at_time = [self._curvature_at_s(s_m + d, is_loop) for d in time_distances_m]
        curvatures = (*at_distance, *window_peak, *at_time)
        return [_clip(self.obs_curvature_gain_m * k, self.obs_curvature_clip) for k in curvatures]

    def observe(self, inputs: ControllerInputs, pp_out: ControllerOutput, s_m: float):
        line, i = self.pure_pursuit.line, self.pure_pursuit.line_index
        p = line.points[i]
        heading = line.heading(i)
        vx = inputs.vx_mps
        vy_in = _finite_or(inputs.vy_mps, 0.0)
        yaw_rate = _finite_or(inputs.yaw_rate_radps, 0.0)
        wheel_speed = _finite_or(inputs.wheel_speed_mps, vx)
        steer_angle = _finite_or(inputs.steering_angle_rad, 0.0)
        steer_current = _finite_or(inputs.steering_motor_current_a, 0.0)

        vy, ax, steer_rate = self._update_kinematics(
            inputs.time_s, inputs.x_m, inputs.y_m, inputs.yaw_rad, vx, vy_in, steer_angle
        )
        cte = -(inputs.x_m - p.x_m) * math.sin(heading) + (inputs.y_m - p.y_m) * math.cos(heading)
        heading_error = math.copysign(angle_between(inputs.yaw_rad, heading), math.sin(inputs.yaw_rad - heading))
        cte_dot = vx * math.sin(heading_error) + vy * math.cos(heading_error)
        moving = abs(vx) > self.slip_min_speed_mps
        slip_speed = max(abs(vx), self.slip_speed_floor_mps)
        sideslip_rad = math.atan2(vy, slip_speed) if moving else 0.0
        ay_mps2 = vx * yaw_rate
        steer_kin = _clip(steer_angle, self.max_steer_for_kin_rad)
        steer_yaw_rate = vx * math.tan(steer_kin) / self.wheelbase_m
        yaw_excess_radps = yaw_rate - steer_yaw_rate
        # Only yaw rate the steering explains in the direction of the turn is subtracted, so countersteer adds none
        steer_yaw_rate_in_turn = max(0.0, math.copysign(1.0, yaw_rate) * steer_yaw_rate)
        yaw_excess_abs_radps = max(0.0, abs(yaw_rate) - steer_yaw_rate_in_turn)
        rear_slip = (wheel_speed - vx) / slip_speed if moving else 0.0

        pp_speed_norm = self._speed_to_action(pp_out.speed_setpoint_mps)
        pp_steer_norm = clamp(pp_out.steering_rad / self.max_steering_rad, -1.0, 1.0)
        if not self.command_history_seeded:
            # Fill the command history with the kart's speed and steering at the first tick
            init_cmd = (
                self._speed_to_action(vx),
                clamp(steer_angle / self.max_steering_rad, -1.0, 1.0),
            )
            self.command_history = deque([init_cmd] * self.history_ticks, maxlen=self.history_ticks)
            self.command_history_seeded = True
        hist = [v for k in range(0, self.history_ticks, self.history_stride) for v in self.command_history[-1 - k]]

        state = [
            vx,
            vy,
            sideslip_rad,
            yaw_rate,
            yaw_excess_radps,
            ax,
            ay_mps2,
            cte,
            cte_dot,
            heading_error,
            steer_angle / self.max_steering_rad,
            steer_rate,
            steer_current,
            rear_slip,
        ]
        state = np.clip(state / self.obs_scales, -self.obs_clips, self.obs_clips)
        curvatures = self._curvature_preview(s_m, vx, line.is_loop)
        obs = np.array([*state, *hist, pp_speed_norm, pp_steer_norm, *curvatures], dtype=np.float32)
        diag = {
            "cte": cte,
            "cte_dot": cte_dot,
            "heading_error": heading_error,
            "sideslip_deg": math.degrees(sideslip_rad),
            "yaw_excess_dps": math.degrees(yaw_excess_abs_radps),
            "rear_slip": rear_slip,
            "ay_mps2": ay_mps2,
            "yaw_rate": yaw_rate,
            "steer_angle": steer_angle,
            "steer_rate": steer_rate,
            "vx": vx,
        }
        return zero_nonfinite(obs), diag

    def _speed_to_action(self, speed_mps: float) -> float:
        # Speeds from 0 to max_speed_mps map to actions from -1 to 1
        return clamp(2.0 * speed_mps / self.max_speed_mps - 1.0, -1.0, 1.0)

    def _action_to_speed(self, action: float) -> float:
        return float((action + 1.0) * 0.5 * self.max_speed_mps)

    def arc_position(self, line, i, x, y):
        p = line.points[i]
        for j, sign in ((line.next(i), 1.0), (line.previous(i), -1.0)):
            if j is None:
                continue
            q = line.points[j]
            seg_m = distance(p, q)
            if seg_m == 0.0:
                continue
            along_m = ((x - p.x_m) * (q.x_m - p.x_m) + (y - p.y_m) * (q.y_m - p.y_m)) / seg_m
            if along_m >= 0.0:
                return float(self.line_s[i] + sign * min(along_m, seg_m))
        return float(self.line_s[i])

    # Control & exploration

    def _step_ou_noise(self, dt: float) -> np.ndarray:
        dt = clamp(dt, self.ou_min_dt_s, self.ou_max_dt_s)
        taus = np.array([self.exploration_tau_speed_s, self.exploration_tau_steer_s])
        decay = np.exp(-dt / taus)
        scale = np.sqrt(np.maximum(0.0, 1.0 - decay * decay))
        self.ou_noise = decay * self.ou_noise + scale * self.rng.normal(0.0, 1.0, ACTION_DIM)
        return self.ou_noise

    def _filter_exploration(
        self, obs: np.ndarray, pp_action: np.ndarray, policy: np.ndarray, noise: np.ndarray
    ) -> np.ndarray:
        # Candidates scale the noise from 0 to 1; keep the largest whose Q lower bound stays near the noise-free one
        scales = np.linspace(0.0, 1.0, self.exploration_candidates, dtype=np.float64)
        candidates = np.clip(policy[None, :] + scales[:, None] * noise[None, :], -1.0, 1.0)
        pp_actions = np.broadcast_to(pp_action[None, :], candidates.shape)
        blended = ((1.0 - self.alpha) * pp_actions + self.alpha * candidates).astype(np.float32)
        obs_rows = np.repeat(obs[None, :], len(scales), axis=0)
        critic_in = np.concatenate([obs_rows, blended], axis=1)
        q_stack = np.stack([c(critic_in)[:, 0] for c in self.critics], axis=0)
        q_lcb = np.mean(q_stack, axis=0) - self.exploration_lcb_beta * np.std(q_stack, axis=0)
        safe = q_lcb >= q_lcb[0] - self.exploration_q_margin
        safe[0] = True
        best = int(np.flatnonzero(safe)[-1])
        return candidates[best]

    def _blend(self, pp_action: np.ndarray, policy: np.ndarray) -> np.ndarray:
        return np.clip((1.0 - self.alpha) * pp_action + self.alpha * policy, -1.0, 1.0)

    def _warmup_action(self, pp_action: np.ndarray, dt: float) -> np.ndarray:
        # The first warmup lap is plain pure pursuit; later warmup laps add mild noise until a lap fails
        perturb = (
            self.training
            and (not self.warmup_done)
            and (1 <= self.completed_laps < self.warmup_laps)
            and (self.laps == self.completed_laps)
            and (self.warmup_noise_speed > 0.0 or self.warmup_noise_steer > 0.0)
        )
        if not perturb:
            return pp_action
        z = self._step_ou_noise(dt)
        noise = np.array([z[0] * self.warmup_noise_speed, z[1] * self.warmup_noise_steer], dtype=np.float64)
        return np.clip(pp_action + noise, -1.0, 1.0)

    def _explore(self, obs: np.ndarray, pp_action: np.ndarray, policy: np.ndarray, dt: float) -> np.ndarray:
        post_warmup = max(0, self.completed_laps - self.warmup_laps)
        decay_frac = min(1.0, post_warmup / max(self.exploration_decay_laps, 1.0))
        scale = 1.0 - (1.0 - self.exploration_min_scale) * decay_frac
        z = self._step_ou_noise(dt * self.decision_ticks)
        noise = np.array(
            [z[0] * self.exploration_sigma_speed * scale, z[1] * self.exploration_sigma_steer * scale],
            dtype=np.float64,
        )
        if self.exploration_candidates > 1 and self.updates > 0:
            return self._filter_exploration(obs, pp_action, policy, noise)
        return np.clip(policy + noise, -1.0, 1.0)

    def act(self, obs: np.ndarray, dt: float) -> np.ndarray:
        pp_action = obs[self.pure_pursuit_cols].astype(np.float64)
        if self.alpha <= 0.0:
            return self._warmup_action(pp_action, dt)
        # The policy output is held between decisions
        if self.tick % self.decision_ticks and self.held_policy is not None:
            return self._blend(pp_action, self.held_policy)
        policy = self.driving_actor(obs[None])[0].astype(np.float64)
        if self.training:
            policy = self._explore(obs, pp_action, policy, dt)
        self.held_policy = policy
        return self._blend(pp_action, policy)

    # Reward & safety

    def _hazard_score(self, diag: dict) -> float:
        cte_over = max(0.0, abs(diag["cte"]) - self.cte_free_m)
        sideslip_excess = max(0.0, abs(diag["sideslip_deg"]) - self.sideslip_free_deg)
        yaw_excess = max(0.0, diag["yaw_excess_dps"] - self.yaw_excess_free_dps)
        slip_excess = max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free)
        return float(
            self.hazard_cte_weight * cte_over * cte_over
            + self.hazard_sideslip_weight * sideslip_excess * sideslip_excess
            + self.hazard_yaw_weight * yaw_excess * yaw_excess
            + self.hazard_slip_weight * slip_excess * slip_excess
        )

    def _risk_features(self, diag: dict, action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        # Speed and alpha are left out so the risk model stays valid as both change over training
        cte_abs = abs(diag["cte"])
        outward_v = 0.0
        if cte_abs > self.outward_min_cte_m:
            outward_v = max(0.0, math.copysign(1.0, diag["cte"]) * diag["cte_dot"])
        da = action - prev_action
        values = [
            cte_abs,
            outward_v,
            abs(diag["heading_error"]),
            abs(diag["sideslip_deg"]),
            diag["yaw_excess_dps"],
            abs(diag["ay_mps2"]),
            abs(diag["rear_slip"]),
            max(0.0, -diag["rear_slip"]),
            abs(diag["steer_angle"]),
            abs(diag["steer_rate"]),
            abs(float(da[0])),
            abs(float(da[1])),
        ]
        feat = [clamp(v, 0.0, limit) for v, limit in zip(values, self.risk_feature_max, strict=True)]
        return zero_nonfinite(np.array(feat, dtype=np.float32))

    def _compute_reward(
        self,
        ds_m: float,
        dt: float,
        diag: dict,
        action: np.ndarray,
        prev_action: np.ndarray,
    ) -> float:
        r_prog = ds_m / (dt * self.progress_scale_mps) - self.time_penalty
        cte_abs = abs(diag["cte"])
        cte_excess = max(0.0, cte_abs - self.cte_free_m)
        r_cte = self.cte_base_weight * (cte_abs * cte_abs) + self.cte_barrier_weight * (cte_excess * cte_excess)
        outward_v = max(0.0, math.copysign(1.0, diag["cte"]) * diag["cte_dot"]) if cte_excess > 0.0 else 0.0
        r_outward = self.cte_outward_weight * cte_excess * outward_v
        sideslip_excess = max(0.0, abs(diag["sideslip_deg"]) - self.sideslip_free_deg)
        yaw_excess = max(0.0, diag["yaw_excess_dps"] - self.yaw_excess_free_dps)
        slip_excess = max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free)
        r_slip = (
            self.sideslip_weight * (sideslip_excess * sideslip_excess)
            + self.yaw_excess_weight * (yaw_excess * yaw_excess)
            + self.wheel_slip_weight * (slip_excess * slip_excess)
        )
        da = action - prev_action
        r_smooth = self.action_smooth_weight * float(da[0] * da[0] + self.steer_smooth_weight * da[1] * da[1])
        return float(r_prog - r_cte - r_outward - r_slip - r_smooth)

    def _chronological_indices(self) -> np.ndarray:
        if self.num_stored <= self.capacity:
            return np.arange(self.num_stored)
        start = self.num_stored % self.capacity
        return np.concatenate([np.arange(start, self.capacity), np.arange(0, start)])

    def _crash_labels(self, order: np.ndarray) -> np.ndarray:
        # True for the ticks of the same episode within the risk horizon before each crash
        done = self.buffer["done"][order] > 0.0
        obs, next_obs = self.buffer["obs"], self.buffer["next_obs"]
        labels = np.zeros(len(order), dtype=bool)
        for crash in np.flatnonzero(done):
            lo = max(0, int(crash) - self.risk_horizon_ticks + 1)
            if lo < crash:
                # A transition whose next_obs is not the next transition's obs ended an earlier episode
                follows = np.all(obs[order[lo + 1 : crash + 1]] == next_obs[order[lo:crash]], axis=1)
                episode_end = done[lo:crash] | ~follows
                if np.any(episode_end):
                    lo = lo + int(np.flatnonzero(episode_end)[-1]) + 1
            labels[lo : crash + 1] = True
        return labels

    def _fit_risk_model(self) -> None:
        if min(self.num_stored, self.capacity) < self.risk_fit_min_ticks:
            return
        order = self._chronological_indices()
        labels = self._crash_labels(order)
        crash_idx = np.flatnonzero(labels)
        clean_idx = np.flatnonzero(~labels)
        if len(crash_idx) < self.risk_fit_min_crash_ticks or len(clean_idx) < self.risk_fit_min_ticks:
            self.risk_model.ready = False
        else:
            # Subsampling bounds the fit time for any buffer size
            crash_idx = _evenly_spaced(crash_idx, self.risk_fit_max_crash_ticks)
            clean_idx = _evenly_spaced(clean_idx, self.risk_fit_max_clean_ticks)
            sel = np.concatenate([crash_idx, clean_idx])
            self.risk_model.fit(self.buffer["risk_features"][order[sel]], labels[sel])
        self._refresh_buffer_risk()

    def _refresh_buffer_risk(self) -> None:
        n = min(self.num_stored, self.capacity)
        if n <= 0:
            return
        if not self.risk_model.ready:
            self.buffer["risk"][:n] = 0.0
            return
        probs = self.risk_model.predict(self.buffer["risk_features"][:n])
        self.buffer["risk"][:n] = np.maximum(np.float32(0.0), probs - np.float32(self.risk_threshold))

    # Stepping

    def step(self, inputs: ControllerInputs) -> ControllerOutput:
        if self.crash_detector.cause is not None:
            return CRASH_STOP
        pose = (inputs.time_s, inputs.x_m, inputs.y_m, inputs.yaw_rad, inputs.vx_mps)
        if not all(math.isfinite(v) for v in pose):
            return ControllerOutput()

        pp_out = self.pure_pursuit.step(inputs)
        line = self.pure_pursuit.line
        if line is None:
            return pp_out
        if self._cached_line is not line:
            self._init_line_cache(line)

        t = inputs.time_s
        s_m = self.arc_position(line, self.pure_pursuit.line_index, inputs.x_m, inputs.y_m)
        obs, diag = self.observe(inputs, pp_out, s_m)
        if self.lap_start_s is None:
            self.lap_start_s = self.last_save_s = t

        # How this odom stamp compares with the previous tick's
        first_tick = self.prev is None
        dt = self.nominal_dt_s if first_tick else t - self.prev.time_s
        clock_reset = not first_tick and t < self.prev.time_s - self.stamp_eps_s
        duplicate_stamp = not first_tick and abs(t - self.prev.time_s) <= self.stamp_eps_s
        advanced = not first_tick and t > self.prev.time_s + self.stamp_eps_s

        cause = self.crash_detector.update(t, diag["cte"], diag["heading_error"], inputs.vx_mps)
        if cause is not None:
            self.crash_cause = cause
            if self.training:
                usable_tick = not clock_reset and not duplicate_stamp
                self._record_crash(inputs, obs, diag, s_m, dt, line.is_loop, usable_tick)
            return CRASH_STOP

        if clock_reset:
            # The clock jumped backwards (e.g. wall clock to sim clock): restart timing from this tick
            self._start_decision(None)
            self.held_policy = None
            self.lap_start_s = self.last_save_s = t
            dt = self.nominal_dt_s
        elif advanced and self._record_tick(inputs, obs, diag, s_m, dt, line.is_loop):
            self._learn_and_save(t, line.is_loop)

        if duplicate_stamp:
            # Repeat the previous command and leave the exploration noise where it was
            action = self.prev.action
        else:
            action = self.act(obs, dt)

        if first_tick or clock_reset or advanced:
            prev_action = action if first_tick or clock_reset else self.prev.action
            self.prev = PrevTick(obs, action, s_m, t, prev_action)
            if self.tick % self.decision_ticks == 0:
                self._start_decision((obs, action))
            self.tick += 1
            self.command_history.append((float(action[0]), float(action[1])))
        return ControllerOutput(
            speed_setpoint_mps=self._action_to_speed(action[0]),
            steering_rad=float(action[1] * self.max_steering_rad),
            plan=pp_out.plan,
        )

    def _progress_since_prev(self, s_m: float, vx_mps: float, dt: float, is_loop: bool) -> float | None:
        # Distance along the line since the previous tick, or None across a pause or a position jump
        if dt > self.max_tick_gap_s:
            return None
        ds_m = s_m - self.prev.s_m
        if is_loop and self.line_length_m > 0.0:
            if ds_m < -0.5 * self.line_length_m:
                ds_m += self.line_length_m
            elif ds_m > 0.5 * self.line_length_m:
                ds_m -= self.line_length_m
        if abs(ds_m) > max(abs(vx_mps), self.jump_min_speed_mps) * dt * self.jump_speed_factor + self.jump_margin_m:
            return None
        return ds_m

    def _score_prev_action(self, ds_m: float, dt: float, diag: dict):
        action, prev_action = self.prev.action, self.prev.prev_action
        reward = self._compute_reward(ds_m, dt, diag, action, prev_action)
        return reward, self._hazard_score(diag), self._risk_features(diag, action, prev_action)

    def _add_to_decision(self, reward: float, hazard: float, risk_features: np.ndarray) -> None:
        self.decision_reward += reward
        self.decision_hazard = max(self.decision_hazard, hazard)
        self.decision_risk_features = np.maximum(self.decision_risk_features, risk_features)

    def _record_tick(self, inputs, obs, diag, s_m, dt, is_loop) -> bool:
        # Scores the previous action and stores a transition when its decision ends; False if nothing was scored
        ds_m = self._progress_since_prev(s_m, inputs.vx_mps, dt, is_loop)
        if ds_m is None:
            self._start_decision(None)
            return False
        self.lap_progress_m += ds_m
        if not self.training:
            return False
        reward, hazard, risk_features = self._score_prev_action(ds_m, dt, diag)
        if not math.isfinite(reward):
            return False

        self._add_to_decision(reward, hazard, risk_features)
        if self.tick % self.decision_ticks == 0 and self.decision is not None:
            mean_reward = self.decision_reward / self.decision_ticks
            self.store(*self.decision, mean_reward, obs, self.decision_hazard, 0.0, self.decision_risk_features)

        self.lap_ticks += 1
        self.lap_speed_sum += inputs.vx_mps
        self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
        if self.risk_model.ready and self.risk_model.predict(risk_features) >= self.risk_warn_prob:
            self.lap_high_risk_ticks += 1
        return True

    def _learn_and_save(self, t: float, is_loop: bool) -> None:
        if self.pending_updates > 0:
            self._drain_pending_updates(t)
        elif self.lap_ticks % self.update_every_ticks == 0:
            self.update(warmup_only=self.pending_warmup_only)

        if is_loop and self.line_length_m > 0.0 and self.lap_progress_m >= self.line_length_m:
            self.end_lap(completed=True, lap_time_s=t - self.lap_start_s)
            self.lap_progress_m -= self.line_length_m
            self.lap_start_s = t
            self.last_save_s = t
        elif self.checkpoint_dir and t - self.last_save_s >= self.save_period_s:
            self.save_learner()
            self.last_save_s = t

    def _record_crash(self, inputs, obs, diag, s_m, dt, is_loop, usable_tick: bool) -> None:
        stored = usable_tick and self._store_crash_transition(inputs, obs, diag, s_m, dt, is_loop)
        if not stored and self.num_stored > self.lap_start_index:
            # This tick gave no transition, so the last stored one becomes the crash
            last = self.num_stored - 1
            i = last % self.capacity
            self.buffer["done"][i] = 1.0
            self.buffer["rew"][i] -= self.crash_penalty
            self.critical_indices.append(last)
        if self.num_stored > self.lap_start_index:
            self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)

    def _store_crash_transition(self, inputs, obs, diag, s_m, dt, is_loop) -> bool:
        if self.prev is None or self.decision is None:
            return False
        ds_m = self._progress_since_prev(s_m, inputs.vx_mps, dt, is_loop)
        if ds_m is None:
            return False
        reward, hazard, risk_features = self._score_prev_action(ds_m, dt, diag)
        if not math.isfinite(reward):
            return False

        self._add_to_decision(reward, max(hazard, 1.0), risk_features)
        ticks_in_decision = (self.tick % self.decision_ticks) or self.decision_ticks
        reward = self.decision_reward / ticks_in_decision - self.crash_penalty
        self.store(*self.decision, reward, obs, self.decision_hazard, 1.0, self.decision_risk_features)
        self.lap_ticks += 1
        self.lap_speed_sum += inputs.vx_mps
        self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
        return True

    # Replay buffer

    def store(self, obs, action, reward, next_obs, hazard, done, risk_features=None):
        i = self.num_stored % self.capacity
        if risk_features is None:
            risk_features = np.zeros(self.risk_feature_dim, dtype=np.float32)
        else:
            risk_features = np.asarray(risk_features, dtype=np.float32)
        self.buffer["obs"][i] = obs
        self.buffer["act"][i] = action
        self.buffer["rew"][i] = reward
        self.buffer["next_obs"][i] = next_obs
        self.buffer["hazard"][i] = hazard
        self.buffer["done"][i] = done
        self.buffer["risk_features"][i] = risk_features
        if self.risk_model.ready:
            self.buffer["risk"][i] = max(0.0, self.risk_model.predict(risk_features) - self.risk_threshold)
        else:
            self.buffer["risk"][i] = 0.0
        if done > 0.0 or hazard > self.hazard_threshold:
            self.critical_indices.append(self.num_stored)
            self._trim_critical_ends()
        self.num_stored += 1
        if self.lap_file is not None:
            rec = np.concatenate([np.ravel(self.buffer[k][i]) for k, _ in self.record_fields])
            self.lap_file.write(rec.tobytes())
            self.lap_file.flush()

    def append_buffer(self, data):
        n = len(data["rew"])
        if n <= 0:
            return
        counts = np.arange(self.num_stored, self.num_stored + n)
        idx = counts % self.capacity
        for k in self.buffer:
            self.buffer[k][idx] = data[k] if k in data else 0.0
        hazard = data["hazard"] if "hazard" in data else np.zeros(n, dtype=np.float32)
        critical = (data["done"] > 0.0) | (hazard > self.hazard_threshold)
        self.critical_indices.extend(counts[critical].tolist())
        self._trim_critical_ends()
        self.num_stored += n

    def buffer_slice(self, start, stop):
        idx = np.arange(start, stop) % self.capacity
        return {k: v[idx] for k, v in self.buffer.items()}

    def _trim_critical_ends(self) -> None:
        # Past the limit only the newer half is kept
        if len(self.critical_indices) > self.max_critical_indices:
            self.critical_indices = self.critical_indices[len(self.critical_indices) // 2 :]

    def _sample_batch_indices(self, n: int, focus_end: int | None = None, focus_start: int = 0) -> np.ndarray:
        # Uniform over the buffer, with the front of the batch replaced by crash, near-miss and recent transitions
        cap = self.capacity
        b = self.batch_size
        idx = self.rng.integers(0, n, b)
        pos = 0
        oldest = max(0, self.num_stored - cap)

        # After a crash: the last ticks of the episode that crashed
        if focus_end is not None and n > 0:
            lo = max(oldest, focus_start, focus_end - self.critical_replay_ticks + 1)
            hi = min(self.num_stored - 1, focus_end)
            if hi >= lo:
                num_focus = min(int(self.crash_focus_fraction * b), b)
                idx[pos : pos + num_focus] = self.rng.integers(lo, hi + 1, num_focus) % cap
                pos += num_focus

        # The ticks leading up to any crash or near miss
        if self.critical_indices and self.critical_indices[0] < oldest:
            self.critical_indices = [e for e in self.critical_indices if e >= oldest]
        num_critical = min(int(self.critical_replay_fraction * b), b - pos) if self.critical_indices else 0
        if num_critical > 0:
            ends = self.rng.choice(self.critical_indices, num_critical)
            offsets = self.rng.integers(0, min(self.critical_replay_ticks, max(n, 1)), num_critical)
            idx[pos : pos + num_critical] = np.maximum(oldest, ends - offsets) % cap
            pos += num_critical

        # The most recent ticks, driven at the current speed and alpha
        num_recent = min(int(self.recent_replay_fraction * b), b - pos)
        if num_recent > 0 and n > 0:
            offsets = self.rng.integers(1, min(self.recent_replay_ticks, n) + 1, num_recent)
            idx[pos : pos + num_recent] = (self.num_stored - offsets) % cap
        return idx

    def n_step_returns(self, idx: np.ndarray, key: str = "rew", gamma: float | None = None, n_step: int | None = None):
        b, cap = self.buffer, self.capacity
        g = self.gamma if gamma is None else gamma
        steps = self.n_step if n_step is None else n_step
        use_risk = key == "rew" and self.risk_weight > 0.0 and self.risk_model.ready

        def value(i):
            # The reward of a tick, less the penalty for its predicted crash risk
            val = b[key][i].astype(np.float64)
            if use_risk:
                val = val - self.risk_weight * b["risk"][i].astype(np.float64)
            return val

        stored_after = (self.num_stored - 1 - idx) % cap
        last = idx.copy()
        ret = value(idx)
        discount = np.full(len(idx), g, dtype=np.float64)
        alive = b["done"][idx] == 0
        for k in range(1, steps):
            j = (idx + k) % cap
            # The return ends at the newest transition, at a crash, and where slot j does not follow slot `last`
            alive &= (stored_after >= k) & np.all(b["obs"][j] == b["next_obs"][last], axis=1)
            ret += np.where(alive, discount * value(j), 0.0)
            discount = np.where(alive, discount * g, discount)
            last = np.where(alive, j, last)
            alive &= b["done"][j] == 0
        return (
            ret[:, None].astype(np.float32),
            b["next_obs"][last],
            b["done"][last, None],
            discount[:, None].astype(np.float32),
        )

    # Learning

    def update(
        self,
        critic_only: bool = False,
        focus_end: int | None = None,
        focus_start: int = 0,
        warmup_only: bool = False,
    ):
        n = min(self.num_stored, self.capacity)
        if n < self.batch_size:
            return
        idx = self._sample_batch_indices(n, focus_end=focus_end, focus_start=focus_start)
        obs = self.buffer["obs"][idx]
        self._update_critics(idx, obs)
        self.updates += 1
        self.critic_loss_n += 1
        if critic_only:
            self._soft_update_critic_targets()
            return
        if self.updates % self.policy_delay:
            return
        self._update_actor(idx, obs, in_warmup=warmup_only or not self.warmup_done)
        self.actor_target.soft_update(self.actor, self.target_tau)
        self._soft_update_critic_targets()

    def _soft_update_critic_targets(self) -> None:
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.soft_update(critic, self.target_tau)

    def _target_critic_in(self, next_obs: np.ndarray, alpha: np.float32) -> np.ndarray:
        noise = np.clip(
            self.rng.normal(0.0, self.target_noise, (len(next_obs), ACTION_DIM)),
            -self.target_noise_clip,
            self.target_noise_clip,
        ).astype(np.float32)
        next_policy = np.clip(self.actor_target(next_obs) + noise, -1.0, 1.0)
        next_pp_action = next_obs[:, self.pure_pursuit_cols]
        next_action = (np.float32(1.0) - alpha) * next_pp_action + alpha * next_policy
        return np.concatenate([next_obs, next_action], axis=1)

    def _update_critics(self, idx: np.ndarray, obs: np.ndarray) -> None:
        act = self.buffer["act"][idx]
        rew, next_obs, done, discount = self.n_step_returns(idx)
        # The target action is blended at the current alpha, so transitions from every earlier alpha stay usable
        next_in = self._target_critic_in(next_obs, np.float32(self.alpha))
        target_qs = np.stack([t(next_in) for t in self.critic_targets], axis=0)
        next_q = np.mean(target_qs, axis=0) - np.float32(self.target_lcb_beta) * np.std(target_qs, axis=0)
        target = rew + discount * (np.float32(1.0) - done) * next_q

        critic_in = np.concatenate([obs, act], axis=1)
        num_samples = np.float32(len(idx))
        huber_delta = np.float32(self.huber_delta)
        for critic in self.critics:
            q, cache = critic.forward(critic_in)
            err = q - target
            self.critic_loss_sum += float(np.mean(err * err)) / self.num_critics
            # Huber gradient: the error is clipped so a crash transition cannot swamp the batch
            grad_q = np.where(np.abs(err) <= huber_delta, err, huber_delta * np.sign(err)) / num_samples
            grads, _ = critic.backward(cache, grad_q)
            critic.apply(grads)

    def _update_actor(self, idx: np.ndarray, obs: np.ndarray, in_warmup: bool) -> None:
        num_samples = np.float32(len(idx))
        policy, actor_cache = self.actor.forward(obs)
        pp_act = obs[:, self.pure_pursuit_cols]

        # Imitate pure pursuit, in full during warmup and then in proportion to its share of the command
        imitation_weight_now = self.imitation_weight if in_warmup else (1.0 - self.alpha) * self.imitation_weight
        imitation_w = np.float32(imitation_weight_now)
        pp_error = policy - pp_act
        grad_pi = (np.float32(2.0) * imitation_w / num_samples) * pp_error
        loss = float(imitation_w * np.mean(np.sum(pp_error * pp_error, axis=1)))

        # Keep the output close to the output at the next observation
        if self.smoothness_weight > 0.0:
            same = np.float32(1.0) - self.buffer["done"][idx, None]
            next_error = same * (policy - self.actor(self.buffer["next_obs"][idx]))
            smoothness_w = np.float32(self.smoothness_weight)
            grad_pi = grad_pi + (np.float32(2.0) * smoothness_w / num_samples) * next_error
            loss += float(smoothness_w * np.mean(np.sum(next_error * next_error, axis=1)))

        if not in_warmup and self.alpha > 0.0:
            # Stay close to the policy that is driving; too far from it, the Q term is skipped for this update
            use_q = True
            if self.trust_region_weight > 0.0 or self.trust_region_max_l2 > 0.0:
                driving_error = policy - self.driving_actor(obs)
                driving_error_l2 = float(np.mean(np.sum(driving_error * driving_error, axis=1)))
                if self.trust_region_max_l2 > 0.0 and driving_error_l2 > self.trust_region_max_l2:
                    use_q = False
                if self.trust_region_weight > 0.0:
                    trust_region_w = np.float32(self.trust_region_weight)
                    grad_pi = grad_pi + (np.float32(2.0) * trust_region_w / num_samples) * driving_error
                    loss += float(trust_region_w * driving_error_l2)
            if use_q:
                q_loss, q_grad = self._q_loss_and_grad(obs, pp_act, policy)
                loss += q_loss
                grad_pi = grad_pi + q_grad

        self.actor_loss_sum += loss
        self.actor_loss_n += 1
        grads, _ = self.actor.backward(actor_cache, grad_pi)
        self.actor.apply(grads)

    def _q_loss_and_grad(self, obs: np.ndarray, pp_act: np.ndarray, policy: np.ndarray):
        # Loss -q_weight * mean(Q_mean - beta * Q_std) / q_scale of the blended command, and its policy gradient
        alpha = np.float32(self.alpha)
        num_samples = np.float32(len(obs))
        blended_action = (np.float32(1.0) - alpha) * pp_act + alpha * policy
        critic_in = np.concatenate([obs, blended_action], axis=1)
        qs = []
        caches = []
        for critic in self.critics:
            q_k, c_k = critic.forward(critic_in)
            qs.append(q_k)
            caches.append(c_k)
        q_stack = np.stack(qs, axis=0)
        q_mean = np.mean(q_stack, axis=0)
        q_std = np.sqrt(np.mean(np.square(q_stack - q_mean), axis=0) + np.finfo(np.float32).eps)
        q_lcb = q_mean - np.float32(self.actor_lcb_beta) * q_std
        q_scale = np.float32(max(float(np.mean(np.abs(q_mean))), 1.0))
        q_w = np.float32(self.q_weight)
        objective = float(q_w * np.mean(q_lcb) / q_scale)
        self.q_std_sum += float(np.mean(q_std))
        self.q_std_n += 1

        per_critic = np.float32(1.0 / self.num_critics)
        lcb_beta = np.float32(self.actor_lcb_beta)
        grad_action = np.zeros_like(policy)
        for k, critic in enumerate(self.critics):
            grad_q = (
                -q_w * (per_critic - lcb_beta * (q_stack[k] - q_mean) * per_critic / q_std) / (q_scale * num_samples)
            )
            _, grad_critic_in = critic.backward(caches[k], grad_q)
            grad_action += grad_critic_in[:, -ACTION_DIM:]
        return -objective, alpha * grad_action

    # Lap ends

    def _cancel_pending(self) -> None:
        self.pending_updates = 0  # lap-end updates still to run, a few per tick
        self.pending_warmup_only = False  # those updates only imitate pure pursuit
        self.pending_warmup_end = False  # warmup ends when they finish
        self.pending_next_alpha = None  # alpha to apply when they finish

    def _commit_lap_end(self, warmup_end: bool, next_alpha: float | None) -> None:
        if warmup_end:
            self.warmup_done = True
            self.clean_actor.copy_from(self.actor)
            self.has_clean_actor = True
        if next_alpha is not None:
            self.alpha = next_alpha
        self.driving_actor.copy_from(self.actor)
        self._cancel_pending()

    def _drain_pending_updates(self, t: float) -> None:
        num_updates = min(self.pending_updates, self.max_updates_per_tick)
        for _ in range(num_updates):
            self.update(warmup_only=self.pending_warmup_only)
        self.pending_updates -= num_updates
        if self.pending_updates == 0:
            self._commit_lap_end(self.pending_warmup_end, self.pending_next_alpha)
            if self.checkpoint_dir:
                self.save_learner()
                self.last_save_s = t

    def end_lap(self, completed: bool, lap_time_s: float, synchronous_updates: bool = False):
        self.laps += 1
        alpha_driven = self.alpha
        was_risk_model_ready = self.risk_model.ready
        # The risk model is refitted before the lap-end updates so they all train on the same risk penalties
        if self.training:
            self._fit_risk_model()

        if completed:
            self._finish_completed_lap(alpha_driven, was_risk_model_ready, synchronous_updates)
        else:
            self._finish_crashed_lap(synchronous_updates)

        if self.checkpoint_dir:
            mean_speed = self.lap_speed_sum / max(self.lap_ticks, 1)
            self.log_lap(completed, lap_time_s, alpha_driven, mean_speed, self.lap_max_cte)
            self.save_lap_buffer()
            self.save_learner()
            if self.laps % self.snapshot_every_laps == 0:
                self.save_snapshot(alpha_driven if completed else self.alpha)
        self.lap_start_index = self.num_stored
        self._reset_lap_stats()
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0

    def _finish_completed_lap(self, alpha_driven: float, was_risk_model_ready: bool, synchronous_updates: bool) -> None:
        self.completed_laps += 1
        ticks = max(self.lap_ticks, 1)
        risk_warning = (
            was_risk_model_ready
            and self.risk_warn_alpha_steps > 0.0
            and self.lap_high_risk_ticks / ticks > self.risk_warn_lap_fraction
        )
        is_clean = not risk_warning and self.lap_max_cte <= self.clean_lap_max_cte_m
        if alpha_driven > 0.0 and is_clean:
            self.clean_actor.copy_from(self.driving_actor)
            self.has_clean_actor = True
            # The best policy is replaced after a crash, or by a clean lap at an alpha at least as high
            if not self.has_best_actor or self.crashed_since_best or alpha_driven >= self.best_alpha:
                self.best_actor.copy_from(self.driving_actor)
                self.best_alpha = alpha_driven
                self.has_best_actor = True
                self.crashed_since_best = False

        is_warmup_end = (not self.warmup_done) and (self.completed_laps >= self.warmup_laps)
        step_up = min(self.alpha + self.alpha_step, 1.0)
        if is_warmup_end:
            next_alpha = step_up
        elif not self.warmup_done:
            next_alpha = self.alpha
        elif risk_warning and alpha_driven > 0.0:
            step_down = self.alpha - self.risk_warn_alpha_steps * self.alpha_step
            next_alpha = max(step_down, self.alpha_step)
        elif alpha_driven <= 0.0 or is_clean:
            next_alpha = step_up
        else:
            next_alpha = self.alpha

        extra = self.warmup_pretrain_updates if is_warmup_end else self.lap_end_updates
        if synchronous_updates or extra <= 0:
            for _ in range(extra):
                self.update(warmup_only=is_warmup_end)
            self._commit_lap_end(is_warmup_end, next_alpha)
        else:
            # Spread the updates over the next ticks; alpha and driving_actor change when they finish
            self.pending_updates += extra
            self.pending_next_alpha = next_alpha
            if is_warmup_end:
                self.pending_warmup_only = True
                self.pending_warmup_end = True

    def _finish_crashed_lap(self, synchronous_updates: bool) -> None:
        self._cancel_pending()
        # Alpha drops before the updates below, so they train at the alpha the next lap is driven with
        if self.warmup_done:
            self.alpha = max(self.alpha - self.crash_alpha_steps * self.alpha_step, 0.0)
        self.crashed_since_best = True

        if self.has_clean_actor:
            self.actor.copy_from(self.clean_actor)
            self.driving_actor.copy_from(self.clean_actor)
            self.actor_target.copy_from(self.clean_actor)
        else:
            self.actor.soft_update(self.driving_actor, 0.5)

        extra = self.lap_end_updates
        if extra <= 0:
            return
        if not synchronous_updates:
            self.pending_updates = extra
            return
        # The critics learn the crash first, then the actor is updated against them
        focus_start = self.lap_start_index
        focus_end = (self.num_stored - 1) if self.num_stored > self.lap_start_index else None
        num_critic_only = int(extra * self.crash_critic_only_fraction)
        for _ in range(num_critic_only):
            self.update(critic_only=True, focus_end=focus_end, focus_start=focus_start)
        for _ in range(extra - num_critic_only):
            self.update(focus_end=focus_end, focus_start=focus_start)
        self.driving_actor.copy_from(self.actor)

    # Persistence

    def close(self) -> None:
        if self.lap_file is not None:
            self.lap_file.close()
            self.lap_file = None

    def __del__(self):
        self.close()

    def _lap_file_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "lap_in_progress.bin")

    def _open_lap_file(self):
        self.close()
        self.lap_file = open(self._lap_file_path(), "ab")

    def _restart_lap_file(self):
        self.close()
        if self.checkpoint_dir:
            self.lap_file = open(self._lap_file_path(), "wb")

    def log_lap(self, completed, lap_time_s, alpha, mean_speed, max_cte):
        path = os.path.join(self.checkpoint_dir, "laps.csv")
        new = not os.path.exists(path)
        critic_loss = self.critic_loss_sum / self.critic_loss_n if self.critic_loss_n else float("nan")
        actor_loss = self.actor_loss_sum / self.actor_loss_n if self.actor_loss_n else float("nan")
        q_std = self.q_std_sum / self.q_std_n if self.q_std_n else float("nan")
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(LAP_FIELDS)
            row = {
                "lap": self.laps,
                "outcome": "completed" if completed else "failed",
                "lap_time_s": lap_time_s,
                "alpha": alpha,
                "mean_speed_mps": mean_speed,
                "updates": self.updates,
                "critic_loss": critic_loss,
                "actor_loss": actor_loss,
                "max_cte_m": max_cte,
                "q_std": q_std,
            }
            writer.writerow([f"{v:g}" if isinstance(v, float) else v for v in row.values()])

    def save_lap_buffer(self):
        self.write_npz(
            os.path.join(self.checkpoint_dir, f"buffer_{self.laps:04d}.npz"),
            self.buffer_slice(self.lap_start_index, self.num_stored),
        )
        self._restart_lap_file()

    def nets(self):
        # (name, net, weights_only): only the nets being trained need their optimizer state saved
        entries = [
            ("actor", self.actor, False),
            ("actor_target", self.actor_target, True),
            ("driving_actor", self.driving_actor, True),
            ("clean_actor", self.clean_actor, True),
            ("best_actor", self.best_actor, True),
        ]
        for i, c in enumerate(self.critics):
            entries.append((f"critic{i}", c, False))
        for i, c in enumerate(self.critic_targets):
            entries.append((f"critic_target{i}", c, True))
        return entries

    def save_learner(self):
        arrays = self.risk_model.state()
        for name, net, weights_only in self.nets():
            arrays.update(net.state(name, weights_only=weights_only))
        self.write_npz(
            os.path.join(self.checkpoint_dir, "learner.npz"),
            arrays,
            alpha=self.alpha,
            best_alpha=self.best_alpha,
            has_clean_actor=int(self.has_clean_actor),
            has_best_actor=int(self.has_best_actor),
            crashed_since_best=int(self.crashed_since_best),
            laps=self.laps,
            completed_laps=self.completed_laps,
            warmup_done=int(self.warmup_done),
            updates=self.updates,
        )

    def save_snapshot(self, alpha: float):
        # A snapshot is what eval_snapshot loads: one actor, its alpha and the risk model
        net = self.best_actor if self.has_best_actor else self.driving_actor
        if self.has_best_actor:
            alpha = self.best_alpha
        arrays = {**net.state("actor", weights_only=True), **self.risk_model.state()}
        self.write_npz(os.path.join(self.checkpoint_dir, "snapshots", f"lap_{self.laps:04d}.npz"), arrays, alpha=alpha)

    @staticmethod
    def write_npz(path, arrays, **scalars):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays, **{k: np.array(v) for k, v in scalars.items()})
        os.replace(tmp, path)

    def _read_lap_file(self):
        path = self._lap_file_path()
        if not os.path.exists(path):
            return None
        raw = np.fromfile(path, dtype=np.float32)
        n = len(raw) // self.record_floats
        if n <= 0:
            return None
        mat = raw[: n * self.record_floats].reshape(n, self.record_floats)
        lap = {}
        col = 0
        for key, width in self.record_fields:
            lap[key] = mat[:, col : col + width].reshape(n, *self.buffer[key].shape[1:]).copy()
            col += width
        return lap

    def load(self):
        learner = os.path.join(self.checkpoint_dir, "learner.npz")
        if not os.path.exists(learner):
            return
        data = np.load(learner)
        for name, net, weights_only in self.nets():
            net.load(data, name, weights_only=weights_only)
        self.alpha = float(data["alpha"])
        self.best_alpha = float(data["best_alpha"])
        self.has_clean_actor = bool(data["has_clean_actor"])
        self.has_best_actor = bool(data["has_best_actor"])
        self.crashed_since_best = bool(data["crashed_since_best"])
        self.laps = int(data["laps"])
        self.completed_laps = int(data["completed_laps"])
        self.warmup_done = bool(data["warmup_done"])
        self.updates = int(data["updates"])
        self.risk_model.load(data)
        for path in sorted(glob.glob(os.path.join(self.checkpoint_dir, "buffer_[0-9]*.npz"))):
            self.append_buffer(np.load(path))
        self._refresh_buffer_risk()
        self.lap_start_index = self.num_stored

        # A lap still on disk means the process died mid-lap without a reset, which counts as a crash
        lap = self._read_lap_file()
        if lap is None:
            return
        lap["done"][-1] = 1.0
        lap["rew"][-1] -= self.crash_penalty
        self.append_buffer(lap)
        # The speed and CTE of that lap were not saved, so its row in laps.csv shows nan for them
        self.lap_speed_sum = self.lap_max_cte = float("nan")
        self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
