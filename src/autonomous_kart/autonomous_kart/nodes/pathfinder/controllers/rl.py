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
from autonomous_kart.nodes.pathfinder.controllers.rl_safety import SafetyRiskModel, zero_nonfinite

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

# Observation layout: kart state, command history, pure pursuit command, then line curvature ahead
ACTION_DIM = 2
NUM_STATE_FEATURES = 14
OBS_VX = 0
OBS_CTE = 7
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
        self.open_stream = None  # file holding the current lap's transitions, so a restart can recover them
        pp_params = dict(params["pure_pursuit"])
        # A rejoin curve would replace the smooth pure pursuit command the policy is blended with
        pp_params["rejoin_start_cte_m"] = params["pp_rejoin_start_cte_m"]
        self.pp = PurePursuitController(pp_params)
        self.wheelbase_m = pp_params["wheelbase_m"]
        self.max_steering_rad = pp_params["max_steering_rad"]
        self.max_speed_mps = params["max_speed_mps"]

        # Observation
        self.obs_vx_scale_mps = params["obs_vx_scale_mps"]
        self.obs_vy_scale_mps = params["obs_vy_scale_mps"]
        self.obs_vy_clip = params["obs_vy_clip"]
        self.obs_sideslip_gain = params["obs_sideslip_gain"]
        self.obs_sideslip_clip = params["obs_sideslip_clip"]
        self.obs_yaw_rate_clip = params["obs_yaw_rate_clip"]
        self.obs_yaw_excess_scale_radps = params["obs_yaw_excess_scale_radps"]
        self.obs_yaw_excess_clip = params["obs_yaw_excess_clip"]
        self.obs_accel_scale_mps2 = params["obs_accel_scale_mps2"]
        self.obs_accel_clip = params["obs_accel_clip"]
        self.obs_cte_scale_m = params["obs_cte_scale_m"]
        self.obs_cte_clip = params["obs_cte_clip"]
        self.obs_cte_rate_scale_mps = params["obs_cte_rate_scale_mps"]
        self.obs_cte_rate_clip = params["obs_cte_rate_clip"]
        self.obs_steer_clip = params["obs_steer_clip"]
        self.obs_steer_rate_scale_radps = params["obs_steer_rate_scale_radps"]
        self.obs_steer_rate_clip = params["obs_steer_rate_clip"]
        self.obs_steer_current_scale_a = params["obs_steer_current_scale_a"]
        self.obs_steer_current_clip = params["obs_steer_current_clip"]
        self.obs_rear_slip_scale = params["obs_rear_slip_scale"]
        self.obs_rear_slip_clip = params["obs_rear_slip_clip"]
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
        self.measured_vy_min_mps = params["measured_vy_min_mps"]
        self.min_pose_span_s = params["min_pose_span_s"]
        self.vy_filter_tau_s = params["vy_filter_tau_s"]
        self.ax_filter_tau_s = params["ax_filter_tau_s"]
        self.max_steer_for_kin_rad = params["max_steer_for_kin_rad"]
        self.slip_min_speed_mps = params["slip_min_speed_mps"]
        self.slip_speed_floor_mps = params["slip_speed_floor_mps"]
        self.min_segment_m = params["min_segment_m"]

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
        self.ou_min_tau_s = params["ou_min_tau_s"]

        # Hazard score
        self.hazard_cte_weight = params["hazard_cte_weight"]
        self.hazard_sideslip_weight = params["hazard_sideslip_weight"]
        self.hazard_yaw_weight = params["hazard_yaw_weight"]
        self.hazard_slip_weight = params["hazard_slip_weight"]
        self.hazard_threshold = params["hazard_threshold"]
        self.crash_hazard = params["crash_hazard"]
        self.max_critical_ends = params["max_critical_ends"]
        self.kept_critical_ends = params["kept_critical_ends"]

        # Crash risk model fit
        self.safety_feat_max = params["safety_feat_max"]
        self.outward_min_cte_m = params["outward_min_cte_m"]
        self.safety_fit_min_ticks = params["safety_fit_min_ticks"]
        self.safety_fit_min_pos = params["safety_fit_min_pos"]
        self.safety_fit_max_neg = params["safety_fit_max_neg"]
        self.safety_fit_max_pos = params["safety_fit_max_pos"]

        # Learning details
        self.steer_smooth_weight = params["steer_smooth_weight"]
        self.q_std_eps = params["q_std_eps"]
        self.min_q_scale = params["min_q_scale"]
        self.verified_alpha_tol = params["verified_alpha_tol"]
        self.no_safe_policy_tau = params["no_safe_policy_tau"]
        self.lap_log_decimals = params["lap_log_decimals"]
        self.safety_feat_dim = len(self.safety_feat_max)
        self.window_fractions = np.linspace(0.0, 1.0, self.curvature_window_samples).tolist()
        self.window_edges_m = list(zip(self.curvature_window_edges_m, self.curvature_window_edges_m[1:], strict=False))

        # Observation
        self.lookaheads_m = params["curvature_lookaheads_m"]
        self.history_ticks = params["command_history_ticks"]
        self.history_stride = params["command_history_stride"]
        self.history_len = len(range(0, self.history_ticks, self.history_stride))
        pp_col = NUM_STATE_FEATURES + ACTION_DIM * self.history_len
        self.pp_cols = list(range(pp_col, pp_col + ACTION_DIM))
        num_curvatures = len(self.lookaheads_m) + len(self.window_edges_m) + len(self.curvature_time_lookaheads_s)
        self.obs_dim = pp_col + ACTION_DIM + num_curvatures

        # Authority schedule
        self.warmup_laps = params["warmup_laps"]
        self.alpha_step = 1.0 / max(params["laps_to_full_authority"], 1)
        self.failure_step_ratio = params["failure_step_ratio"]
        self.alpha_hold_cte_m = params["alpha_hold_cte_m"]
        self.alpha_hold_hazard_pct = params["alpha_hold_hazard_pct"]
        self.alpha_hold_q_std = params["alpha_hold_q_std"]

        # Learning
        self.num_critics = params["num_critics"]
        self.layer_norm = params["layer_norm"]
        self.weight_decay = params["weight_decay"]
        self.gamma = params["gamma"]
        self.n_step = params["n_step"]
        self.tau = params["tau"]
        self.batch_size = params["batch_size"]
        self.huber_delta = params["huber_delta"]
        self.target_lcb_beta = params["target_lcb_beta"]
        self.actor_lcb_beta = params["actor_lcb_beta"]
        self.rl_weight = params["rl_weight"]
        self.imitation_weight = params["imitation_weight"]
        self.trust_region_weight = params["trust_region_weight"]
        self.tr_max_l2 = params["tr_max_l2"]
        self.smoothness_weight = params["smoothness_weight"]
        self.target_noise = params["target_noise"]
        self.target_noise_clip = params["target_noise_clip"]
        self.policy_delay = params["policy_delay"]
        self.update_every_ticks = params["update_every_ticks"]
        self.lap_end_updates = params["lap_end_updates"]
        self.warmup_pretrain_updates = params["warmup_pretrain_updates"]
        self.max_updates_per_tick = params["max_updates_per_tick"]
        self.policy_refresh_s = params["policy_refresh_s"]
        self.decision_ticks = max(params["decision_ticks"], 1)
        self.crash_critic_warmup_frac = params["crash_critic_warmup_frac"]
        self.crash_focus_fraction = params["crash_focus_fraction"]
        self.crash_commit_actor = params["crash_commit_actor"]

        # Exploration noise candidates, scored by the critics before one is driven
        self.explore_candidates = params["explore_candidates"]
        self.explore_lcb_beta = params["explore_lcb_beta"]
        self.explore_q_margin = params["explore_q_margin"]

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
        self.beta_free_deg = params["beta_free_deg"]
        self.beta_weight = params["beta_weight"]
        self.yaw_free_dps = params["yaw_free_dps"]
        self.yaw_excess_weight = params["yaw_excess_weight"]
        self.wheel_slip_free = params["wheel_slip_free"]
        self.wheel_slip_weight = params["wheel_slip_weight"]
        self.action_smooth_weight = params["action_smooth_weight"]
        self.crash_penalty = params["crash_penalty"]

        # Crash risk model
        self.safety_risk_weight = params["safety_risk_weight"]
        self.safety_risk_horizon_ticks = max(params["safety_risk_horizon_ticks"], 1)
        self.safety_risk_l2 = params["safety_risk_l2"]
        self.safety_risk_threshold = params["safety_risk_threshold"]
        self.safety_warn_risk_prob = params["safety_warn_risk_prob"]
        self.safety_warn_high_risk_pct = params["safety_warn_high_risk_pct"]
        self.safety_warn_alpha_step_ratio = params["safety_warn_alpha_step_ratio"]

        # Crash detector
        self.crash_detect_enabled = params["crash_detect_enabled"]
        self.crash_off_track_cte_m = params["crash_off_track_cte_m"]
        self.crash_wrong_way_rad = params["crash_wrong_way_rad"]
        self.crash_reverse_speed_mps = params["crash_reverse_speed_mps"]
        self.crash_hold_s = params["crash_hold_s"]

        # Persistence
        self.checkpoint_dir = os.path.expanduser(params["checkpoint_dir"])
        self.save_period_s = params["save_period_s"]
        self.snapshot_every_laps = params["snapshot_every_laps"]
        self.eval_snapshot = os.path.expanduser(params["eval_snapshot"])
        self.eval_alpha_override = params["eval_alpha_override"]
        self.training = not bool(self.eval_snapshot)

        self.seed = params["seed"]
        self.rng = np.random.default_rng(self.seed)
        actor_sizes = [self.obs_dim, *[params["hidden_units"]] * params["hidden_layers"], ACTION_DIM]
        critic_sizes = [self.obs_dim + ACTION_DIM, *[params["critic_hidden_units"]] * params["hidden_layers"], 1]
        critic_lr = params["learning_rate"]
        actor_lr = params["actor_learning_rate"]

        def actor_net(**kwargs):
            return Mlp(actor_sizes, self.rng, params, tanh_out=True, **kwargs)

        self.actor = actor_net(lr=actor_lr)  # the policy being trained
        self.actor_target = actor_net()  # slow copy used in the critic targets
        self.actor_act = actor_net()  # the policy that drives, updated from actor at lap ends
        self.actor_safe = actor_net()  # the policy from the last clean lap, restored after a crash
        self.actor_verified = actor_net()  # the clean-lap policy with the highest alpha, written to snapshots
        self.critics = [
            Mlp(critic_sizes, self.rng, params, lr=critic_lr, weight_decay=self.weight_decay)
            for _ in range(self.num_critics)
        ]
        self.critic_targets = [
            Mlp(critic_sizes, self.rng, params) for _ in range(self.num_critics)
        ]
        for copy in (self.actor_target, self.actor_act, self.actor_safe, self.actor_verified):
            copy.copy_from(self.actor)
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.copy_from(critic)

        # Replay buffer: a ring indexed by `size % capacity`, where `size` counts every transition ever stored
        self.capacity = params["buffer_capacity"]
        self.buf = {
            "obs": np.zeros((self.capacity, self.obs_dim), np.float32),
            "act": np.zeros((self.capacity, ACTION_DIM), np.float32),
            "rew": np.zeros(self.capacity, np.float32),
            "next_obs": np.zeros((self.capacity, self.obs_dim), np.float32),
            "hazard": np.zeros(self.capacity, np.float32),
            "done": np.zeros(self.capacity, np.float32),
            "safety_feat": np.zeros((self.capacity, self.safety_feat_dim), np.float32),
            "risk": np.zeros(self.capacity, np.float32),
        }
        # One transition in the open-lap file: every buffer field except risk, as (name, width in floats)
        self.record_fields = [(k, v[0].size) for k, v in self.buf.items() if k != "risk"]
        self.record_floats = sum(width for _, width in self.record_fields)
        self.size = 0
        self.lap_start = 0  # value of `size` when the current lap started
        self.critical_ends = []  # `size` counts of the transitions that ended in a crash or a near miss

        self.safety = SafetyRiskModel(self.safety_feat_dim, params)
        self.crash_detector = CrashDetector(
            enabled=self.crash_detect_enabled,
            off_track_cte_m=self.crash_off_track_cte_m,
            wrong_way_rad=self.crash_wrong_way_rad,
            reverse_speed_mps=self.crash_reverse_speed_mps,
            hold_s=self.crash_hold_s,
            stamp_eps_s=self.stamp_eps_s,
            max_gap_s=params["crash_max_gap_s"],
            hold_eps_s=params["crash_hold_eps_s"],
        )

        # Learner state that survives reset() and is saved in learner.npz
        self.alpha = 0.0
        self.verified_alpha = 0.0
        self.has_safe = False
        self.has_verified = False
        self.crashed_since_verified = False
        self.laps = 0
        self.completed_laps = 0
        self.warmup_done = self.warmup_laps <= 0
        self.updates = 0
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0
        self._cancel_pending()

        self.line_s = None
        self.line_kappa = None
        self.line_length_m = 0.0
        self._cached_line = None
        self.last_crash_cause: str | None = None
        self.reset()

        if self.eval_snapshot:
            data = np.load(self.eval_snapshot)
            self.actor_act.load(data, "actor", weights_only=True)
            if 0.0 <= self.eval_alpha_override <= 1.0:
                self.alpha = self.eval_alpha_override
            else:
                self.alpha = float(data["alpha"])
            self.safety.load(data)
        elif self.checkpoint_dir:
            os.makedirs(os.path.join(self.checkpoint_dir, "snapshots"), exist_ok=True)
            self.load()
            self._open_transition_stream()

    def reset(self) -> None:
        self.pp.reset()
        self.crash_detector.reset()
        self.last_crash_cause = None
        self.prev = None
        self.commands = deque([(0.0, 0.0)] * self.history_ticks, maxlen=self.history_ticks)
        self.commands_initialized = False
        self.pose_hist = deque(maxlen=self.pose_history_ticks)
        self.vy_est = 0.0
        self.ax_est = 0.0
        self.prev_vx = None
        self.prev_steer = None
        self.prev_time = None
        self.ou_noise = np.zeros(ACTION_DIM, dtype=np.float64)
        self.lap_progress_m = 0.0
        self.lap_start_s = None
        self.last_save_s = None
        self.last_refresh_s = None
        self.tick = 0
        self.held_policy = None
        self._reset_lap_stats()
        self._start_decision(None)
        if self.size > self.lap_start:
            # Reset in the middle of a lap: its transitions stay in the buffer but the lap is abandoned
            self.lap_start = self.size
            self._reset_transition_stream()

    def _reset_lap_stats(self) -> None:
        self.lap_speed_sum = 0.0
        self.lap_ticks = 0
        self.lap_hazard_ticks = 0
        self.lap_high_risk_ticks = 0
        self.lap_max_cte = 0.0

    def _start_decision(self, decision) -> None:
        # `decision` is the (obs, action) a transition is being accumulated for, or None to drop the current one
        self.decision = decision
        self.decision_reward = 0.0
        self.decision_hazard = 0.0
        self.decision_safety_feat = np.zeros(self.safety_feat_dim, dtype=np.float32)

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
            self.pose_hist.clear()
            self.pose_hist.append((t, x_m, y_m, yaw_rad))
            self.vy_est = _clip(vy_mps, self.max_vy_mps)
            self.ax_est = 0.0
            steer_rate = 0.0
        else:
            # With no measured vy, differentiate position over the pose history to smooth GPS jitter
            t0, x0, y0, yaw0 = self.pose_hist[0]
            span = t - t0
            if abs(vy_mps) > self.measured_vy_min_mps:
                self.vy_est = _clip(vy_mps, self.max_vy_mps)
            elif span > self.min_pose_span_s:
                vwx = (x_m - x0) / span
                vwy = (y_m - y0) / span
                yaw_mid = yaw0 + 0.5 * _wrap_angle(yaw_rad - yaw0)
                vy_raw = -vwx * math.sin(yaw_mid) + vwy * math.cos(yaw_mid)
                c = dt / (self.vy_filter_tau_s + dt)
                self.vy_est = (1.0 - c) * self.vy_est + c * _clip(vy_raw, self.max_vy_mps)
            c_a = dt / (self.ax_filter_tau_s + dt)
            ax_raw = (vx_mps - self.prev_vx) / dt if self.prev_vx is not None else 0.0
            self.ax_est = (1.0 - c_a) * self.ax_est + c_a * _clip(ax_raw, self.max_ax_mps2)
            steer_rate = (steering_angle_rad - self.prev_steer) / dt if self.prev_steer is not None else 0.0
            self.pose_hist.append((t, x_m, y_m, yaw_rad))
        self.prev_time = t
        self.prev_vx = vx_mps
        self.prev_steer = steering_angle_rad
        return self.vy_est, self.ax_est, steer_rate

    def _init_line_cache(self, line):
        gaps = [distance(a, b) for a, b in zip(line.points, line.points[1:], strict=False)]
        self.line_s = np.concatenate([[0.0], np.cumsum(gaps)])
        closing_m = distance(line.points[-1], line.points[0]) if line.is_loop else 0.0
        self.line_length_m = float(self.line_s[-1] + closing_m)
        self.line_kappa = np.array([p.curvature_radpm for p in line.points], dtype=np.float64)
        self._cached_line = line

    def _curvature_at_s(self, s_m: float, is_loop: bool) -> float:
        if is_loop and self.line_length_m > 0.0:
            s_m = s_m % self.line_length_m
        else:
            s_m = clamp(s_m, 0.0, float(self.line_s[-1]))
        idx = int(np.searchsorted(self.line_s, s_m, side="left"))
        if idx >= len(self.line_kappa):
            idx = 0 if is_loop else len(self.line_kappa) - 1
        return float(self.line_kappa[idx])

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
        line, i = self.pp.line, self.pp.line_index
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
        beta_rad = math.atan2(vy, slip_speed) if moving else 0.0
        ay_mps2 = vx * yaw_rate
        steer_kin = _clip(steer_angle, self.max_steer_for_kin_rad)
        r_kin = vx * math.tan(steer_kin) / self.wheelbase_m
        r_excess_signed = yaw_rate - r_kin
        # Only yaw rate the steering explains in the direction of the turn is subtracted, so countersteer adds none
        r_kin_same_dir = max(0.0, math.copysign(1.0, yaw_rate) * r_kin)
        r_excess_pos = max(0.0, abs(yaw_rate) - r_kin_same_dir)
        rear_slip = (wheel_speed - vx) / slip_speed if moving else 0.0

        pp_speed_norm = self._speed_to_action(pp_out.speed_setpoint_mps)
        pp_steer_norm = clamp(pp_out.steering_rad / self.max_steering_rad, -1.0, 1.0)
        if not self.commands_initialized:
            # Fill the command history with the kart's speed and steering at the first tick
            init_cmd = (
                self._speed_to_action(vx),
                clamp(steer_angle / self.max_steering_rad, -1.0, 1.0),
            )
            self.commands = deque([init_cmd] * self.history_ticks, maxlen=self.history_ticks)
            self.commands_initialized = True
        hist = [v for k in range(0, self.history_ticks, self.history_stride) for v in self.commands[-1 - k]]

        obs = np.array(
            [
                vx / self.obs_vx_scale_mps,
                _clip(vy / self.obs_vy_scale_mps, self.obs_vy_clip),
                _clip(beta_rad * self.obs_sideslip_gain, self.obs_sideslip_clip),
                _clip(yaw_rate, self.obs_yaw_rate_clip),
                _clip(r_excess_signed / self.obs_yaw_excess_scale_radps, self.obs_yaw_excess_clip),
                _clip(ax / self.obs_accel_scale_mps2, self.obs_accel_clip),
                _clip(ay_mps2 / self.obs_accel_scale_mps2, self.obs_accel_clip),
                _clip(cte / self.obs_cte_scale_m, self.obs_cte_clip),
                _clip(cte_dot / self.obs_cte_rate_scale_mps, self.obs_cte_rate_clip),
                heading_error,
                _clip(steer_angle / self.max_steering_rad, self.obs_steer_clip),
                _clip(steer_rate / self.obs_steer_rate_scale_radps, self.obs_steer_rate_clip),
                _clip(steer_current / self.obs_steer_current_scale_a, self.obs_steer_current_clip),
                _clip(rear_slip / self.obs_rear_slip_scale, self.obs_rear_slip_clip),
                *hist,
                pp_speed_norm,
                pp_steer_norm,
                *self._curvature_preview(s_m, vx, line.is_loop),
            ],
            dtype=np.float32,
        )
        diag = {
            "cte": cte,
            "cte_dot": cte_dot,
            "heading_error": heading_error,
            "beta_deg": math.degrees(beta_rad),
            "r_excess_dps": math.degrees(r_excess_pos),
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
            if seg_m <= self.min_segment_m:
                continue
            along_m = ((x - p.x_m) * (q.x_m - p.x_m) + (y - p.y_m) * (q.y_m - p.y_m)) / seg_m
            if along_m >= 0.0:
                return float(self.line_s[i] + sign * min(along_m, seg_m))
        return float(self.line_s[i])

    # Control & exploration

    def _step_ou_noise(self, dt: float) -> np.ndarray:
        dt = clamp(dt, self.ou_min_dt_s, self.ou_max_dt_s)
        taus = np.maximum([self.exploration_tau_speed_s, self.exploration_tau_steer_s], self.ou_min_tau_s)
        decay = np.exp(-dt / taus)
        scale = np.sqrt(np.maximum(0.0, 1.0 - decay * decay))
        self.ou_noise = decay * self.ou_noise + scale * self.rng.normal(0.0, 1.0, ACTION_DIM)
        return self.ou_noise

    def _filter_exploration(
        self, obs: np.ndarray, u_pp: np.ndarray, policy: np.ndarray, noise: np.ndarray
    ) -> np.ndarray:
        # Candidates scale the noise from 0 to 1; keep the largest whose Q lower bound stays near the noise-free one
        scales = np.linspace(0.0, 1.0, self.explore_candidates, dtype=np.float64)
        cands = np.clip(policy[None, :] + scales[:, None] * noise[None, :], -1.0, 1.0)
        u_pp_b = np.broadcast_to(u_pp[None, :], cands.shape)
        act_b = ((1.0 - self.alpha) * u_pp_b + self.alpha * cands).astype(np.float32)
        obs_b = np.repeat(obs[None, :], len(scales), axis=0)
        c_in = np.concatenate([obs_b, act_b], axis=1)
        q_stack = np.stack([c(c_in)[:, 0] for c in self.critics], axis=0)
        q_lcb = np.mean(q_stack, axis=0) - self.explore_lcb_beta * np.std(q_stack, axis=0)
        safe = q_lcb >= q_lcb[0] - self.explore_q_margin
        safe[0] = True
        best = int(np.flatnonzero(safe)[-1])
        return cands[best]

    def _blend(self, u_pp: np.ndarray, policy: np.ndarray) -> np.ndarray:
        return np.clip((1.0 - self.alpha) * u_pp + self.alpha * policy, -1.0, 1.0)

    def _warmup_action(self, u_pp: np.ndarray, dt: float) -> np.ndarray:
        # The first warmup lap is plain pure pursuit; later warmup laps add mild noise until a lap fails
        perturb = (
            self.training
            and (not self.warmup_done)
            and (1 <= self.completed_laps < self.warmup_laps)
            and (self.laps == self.completed_laps)
            and (self.warmup_noise_speed > 0.0 or self.warmup_noise_steer > 0.0)
        )
        if not perturb:
            return u_pp
        z = self._step_ou_noise(dt)
        noise = np.array([z[0] * self.warmup_noise_speed, z[1] * self.warmup_noise_steer], dtype=np.float64)
        return np.clip(u_pp + noise, -1.0, 1.0)

    def _explore(self, obs: np.ndarray, u_pp: np.ndarray, policy: np.ndarray, dt: float) -> np.ndarray:
        post_warmup = max(0, self.completed_laps - self.warmup_laps)
        decay_frac = min(1.0, post_warmup / max(self.exploration_decay_laps, 1.0))
        scale = 1.0 - (1.0 - self.exploration_min_scale) * decay_frac
        z = self._step_ou_noise(dt * self.decision_ticks)
        noise = np.array(
            [z[0] * self.exploration_sigma_speed * scale, z[1] * self.exploration_sigma_steer * scale],
            dtype=np.float64,
        )
        if self.explore_candidates > 1 and self.updates > 0:
            return self._filter_exploration(obs, u_pp, policy, noise)
        return np.clip(policy + noise, -1.0, 1.0)

    def act(self, obs: np.ndarray, dt: float) -> np.ndarray:
        u_pp = obs[self.pp_cols].astype(np.float64)
        if self.alpha <= 0.0:
            return self._warmup_action(u_pp, dt)
        # The policy output is held between decisions
        if self.tick % self.decision_ticks and self.held_policy is not None:
            return self._blend(u_pp, self.held_policy)
        policy = self.actor_act(obs[None])[0].astype(np.float64)
        if self.training:
            policy = self._explore(obs, u_pp, policy, dt)
        self.held_policy = policy
        return self._blend(u_pp, policy)

    # Reward & safety

    def _hazard_score(self, diag: dict) -> float:
        cte_ex = max(0.0, abs(diag["cte"]) - self.cte_free_m)
        beta_ex = max(0.0, abs(diag["beta_deg"]) - self.beta_free_deg)
        yaw_ex = max(0.0, diag["r_excess_dps"] - self.yaw_free_dps)
        slip_ex = max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free)
        return float(
            self.hazard_cte_weight * cte_ex * cte_ex
            + self.hazard_sideslip_weight * beta_ex * beta_ex
            + self.hazard_yaw_weight * yaw_ex * yaw_ex
            + self.hazard_slip_weight * slip_ex * slip_ex
        )

    def _safety_features(self, diag: dict, action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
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
            abs(diag["beta_deg"]),
            diag["r_excess_dps"],
            abs(diag["ay_mps2"]),
            abs(diag["rear_slip"]),
            max(0.0, -diag["rear_slip"]),
            abs(diag["steer_angle"]),
            abs(diag["steer_rate"]),
            abs(float(da[0])),
            abs(float(da[1])),
        ]
        feat = [clamp(v, 0.0, limit) for v, limit in zip(values, self.safety_feat_max, strict=True)]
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
        beta_ex = max(0.0, abs(diag["beta_deg"]) - self.beta_free_deg)
        yaw_ex = max(0.0, diag["r_excess_dps"] - self.yaw_free_dps)
        slip_ex = max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free)
        r_slip = (
            self.beta_weight * (beta_ex * beta_ex)
            + self.yaw_excess_weight * (yaw_ex * yaw_ex)
            + self.wheel_slip_weight * (slip_ex * slip_ex)
        )
        da = action - prev_action
        r_smooth = self.action_smooth_weight * float(da[0] * da[0] + self.steer_smooth_weight * da[1] * da[1])
        return float(r_prog - r_cte - r_outward - r_slip - r_smooth)

    def _chronological_indices(self) -> np.ndarray:
        if self.size <= self.capacity:
            return np.arange(self.size)
        start = self.size % self.capacity
        return np.concatenate([np.arange(start, self.capacity), np.arange(0, start)])

    def _crash_labels(self, order: np.ndarray) -> np.ndarray:
        # True for the ticks of the same episode within the risk horizon before each crash
        done = self.buf["done"][order] > 0.0
        obs, next_obs = self.buf["obs"], self.buf["next_obs"]
        labels = np.zeros(len(order), dtype=bool)
        for crash in np.flatnonzero(done):
            lo = max(0, int(crash) - self.safety_risk_horizon_ticks + 1)
            if lo < crash:
                # A transition whose next_obs is not the next transition's obs ended an earlier episode
                follows = np.all(obs[order[lo + 1 : crash + 1]] == next_obs[order[lo:crash]], axis=1)
                episode_end = done[lo:crash] | ~follows
                if np.any(episode_end):
                    lo = lo + int(np.flatnonzero(episode_end)[-1]) + 1
            labels[lo : crash + 1] = True
        return labels

    def _fit_safety_model(self) -> None:
        if min(self.size, self.capacity) < self.safety_fit_min_ticks:
            return
        order = self._chronological_indices()
        labels = self._crash_labels(order)
        pos_idx = np.flatnonzero(labels)
        neg_idx = np.flatnonzero(~labels)
        if len(pos_idx) < self.safety_fit_min_pos or len(neg_idx) < self.safety_fit_min_ticks:
            self.safety.ready = False
        else:
            # Subsampling bounds the fit time for any buffer size
            pos_idx = _evenly_spaced(pos_idx, self.safety_fit_max_pos)
            neg_idx = _evenly_spaced(neg_idx, self.safety_fit_max_neg)
            sel = np.concatenate([pos_idx, neg_idx])
            self.safety.fit(self.buf["safety_feat"][order[sel]], labels[sel])
        self._refresh_buffer_risk()

    def _refresh_buffer_risk(self) -> None:
        n = min(self.size, self.capacity)
        if n <= 0:
            return
        if not self.safety.ready:
            self.buf["risk"][:n] = 0.0
            return
        probs = self.safety.predict_batch(self.buf["safety_feat"][:n])
        self.buf["risk"][:n] = np.maximum(np.float32(0.0), probs - np.float32(self.safety_risk_threshold))

    # Stepping

    def step(self, inputs: ControllerInputs) -> ControllerOutput:
        if self.crash_detector.cause is not None:
            return CRASH_STOP
        pose = (inputs.time_s, inputs.x_m, inputs.y_m, inputs.yaw_rad, inputs.vx_mps)
        if not all(math.isfinite(v) for v in pose):
            return ControllerOutput()

        pp_out = self.pp.step(inputs)
        line = self.pp.line
        if line is None:
            return pp_out
        if self._cached_line is not line:
            self._init_line_cache(line)

        t = inputs.time_s
        s_m = self.arc_position(line, self.pp.line_index, inputs.x_m, inputs.y_m)
        obs, diag = self.observe(inputs, pp_out, s_m)
        if self.lap_start_s is None:
            self.lap_start_s = self.last_save_s = self.last_refresh_s = t

        # How this odom stamp compares with the previous tick's
        first_tick = self.prev is None
        dt = self.nominal_dt_s if first_tick else t - self.prev.time_s
        clock_reset = not first_tick and t < self.prev.time_s - self.stamp_eps_s
        duplicate_stamp = not first_tick and abs(t - self.prev.time_s) <= self.stamp_eps_s
        advanced = not first_tick and t > self.prev.time_s + self.stamp_eps_s

        cause = self.crash_detector.update(t, diag["cte"], diag["heading_error"], inputs.vx_mps)
        if cause is not None:
            self.last_crash_cause = cause
            if self.training:
                usable_tick = not clock_reset and not duplicate_stamp
                self._record_crash(inputs, obs, diag, s_m, dt, line.is_loop, usable_tick)
            return CRASH_STOP

        if clock_reset:
            # The clock jumped backwards (e.g. wall clock to sim clock): restart timing from this tick
            self._start_decision(None)
            self.held_policy = None
            self.lap_start_s = self.last_save_s = self.last_refresh_s = t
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
            self.commands.append((float(action[0]), float(action[1])))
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
        return reward, self._hazard_score(diag), self._safety_features(diag, action, prev_action)

    def _add_to_decision(self, reward: float, hazard: float, safety_feat: np.ndarray) -> None:
        self.decision_reward += reward
        self.decision_hazard = max(self.decision_hazard, hazard)
        self.decision_safety_feat = np.maximum(self.decision_safety_feat, safety_feat)

    def _record_tick(self, inputs, obs, diag, s_m, dt, is_loop) -> bool:
        # Scores the previous action and stores a transition when its decision ends; False if nothing was scored
        ds_m = self._progress_since_prev(s_m, inputs.vx_mps, dt, is_loop)
        if ds_m is None:
            self._start_decision(None)
            return False
        self.lap_progress_m += ds_m
        if not self.training:
            return False
        reward, hazard, safety_feat = self._score_prev_action(ds_m, dt, diag)
        if not math.isfinite(reward):
            return False

        self._add_to_decision(reward, hazard, safety_feat)
        if self.tick % self.decision_ticks == 0 and self.decision is not None:
            mean_reward = self.decision_reward / self.decision_ticks
            self.store(*self.decision, mean_reward, obs, self.decision_hazard, 0.0, self.decision_safety_feat)

        self.lap_ticks += 1
        self.lap_speed_sum += inputs.vx_mps
        self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
        if hazard > self.hazard_threshold:
            self.lap_hazard_ticks += 1
        if self.safety.ready and self.safety.predict(safety_feat) >= self.safety_warn_risk_prob:
            self.lap_high_risk_ticks += 1
        return True

    def _learn_and_save(self, t: float, is_loop: bool) -> None:
        if self.pending_updates > 0:
            self._drain_pending_updates(t)
        elif self.lap_ticks % self.update_every_ticks == 0:
            self.update(warmup_only=self.pending_warmup_only)
        if self.policy_refresh_s and t - self.last_refresh_s >= self.policy_refresh_s:
            self.actor_act.copy_from(self.actor)
            self.last_refresh_s = t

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
        if not stored and self.size > self.lap_start:
            # This tick gave no transition, so the last stored one becomes the crash
            last = self.size - 1
            i = last % self.capacity
            self.buf["done"][i] = 1.0
            self.buf["rew"][i] -= self.crash_penalty
            self.critical_ends.append(last)
        if self.size > self.lap_start:
            self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)

    def _store_crash_transition(self, inputs, obs, diag, s_m, dt, is_loop) -> bool:
        if self.prev is None or self.decision is None:
            return False
        ds_m = self._progress_since_prev(s_m, inputs.vx_mps, dt, is_loop)
        if ds_m is None:
            return False
        reward, hazard, safety_feat = self._score_prev_action(ds_m, dt, diag)
        if not math.isfinite(reward):
            return False

        self._add_to_decision(reward, max(hazard, self.crash_hazard), safety_feat)
        ticks_in_decision = (self.tick % self.decision_ticks) or self.decision_ticks
        reward = self.decision_reward / ticks_in_decision - self.crash_penalty
        self.store(*self.decision, reward, obs, self.decision_hazard, 1.0, self.decision_safety_feat)
        self.lap_ticks += 1
        self.lap_speed_sum += inputs.vx_mps
        self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
        return True

    # Replay buffer

    def store(self, obs, action, reward, next_obs, hazard, done, safety_feat=None):
        i = self.size % self.capacity
        if safety_feat is None:
            safety_feat = np.zeros(self.safety_feat_dim, dtype=np.float32)
        else:
            safety_feat = np.asarray(safety_feat, dtype=np.float32)
        self.buf["obs"][i] = obs
        self.buf["act"][i] = action
        self.buf["rew"][i] = reward
        self.buf["next_obs"][i] = next_obs
        self.buf["hazard"][i] = hazard
        self.buf["done"][i] = done
        self.buf["safety_feat"][i] = safety_feat
        if self.safety.ready:
            self.buf["risk"][i] = max(0.0, self.safety.predict(safety_feat) - self.safety_risk_threshold)
        else:
            self.buf["risk"][i] = 0.0
        if done > 0.0 or hazard > self.hazard_threshold:
            self.critical_ends.append(self.size)
            self._trim_critical_ends()
        self.size += 1
        if self.open_stream is not None:
            rec = np.concatenate([np.ravel(self.buf[k][i]) for k, _ in self.record_fields])
            self.open_stream.write(rec.tobytes())
            self.open_stream.flush()

    def append_buffer(self, data):
        n = len(data["rew"])
        if n <= 0:
            return
        counts = np.arange(self.size, self.size + n)
        idx = counts % self.capacity
        for k in self.buf:
            self.buf[k][idx] = data[k] if k in data else 0.0
        hazard = data["hazard"] if "hazard" in data else np.zeros(n, dtype=np.float32)
        critical = (data["done"] > 0.0) | (hazard > self.hazard_threshold)
        self.critical_ends.extend(counts[critical].tolist())
        self._trim_critical_ends()
        self.size += n

    def buffer_slice(self, start, stop):
        idx = np.arange(start, stop) % self.capacity
        return {k: v[idx] for k, v in self.buf.items()}

    def _trim_critical_ends(self) -> None:
        if len(self.critical_ends) > self.max_critical_ends:
            self.critical_ends = self.critical_ends[-self.kept_critical_ends:]

    def _sample_batch_indices(
        self, n: int, focus_end: int | None = None, focus_start: int = 0
    ) -> np.ndarray:
        # Uniform over the buffer, with the front of the batch replaced by crash, near-miss and recent transitions
        cap = self.capacity
        b = self.batch_size
        idx = self.rng.integers(0, n, b)
        pos = 0
        oldest = max(0, self.size - cap)

        # After a crash: the last ticks of the episode that crashed
        if focus_end is not None and n > 0:
            lo = max(oldest, focus_start, focus_end - self.critical_replay_ticks + 1)
            hi = min(self.size - 1, focus_end)
            if hi >= lo:
                k_foc = min(int(self.crash_focus_fraction * b), b)
                idx[pos : pos + k_foc] = self.rng.integers(lo, hi + 1, k_foc) % cap
                pos += k_foc

        # The ticks leading up to any crash or near miss
        if self.critical_ends and self.critical_ends[0] < oldest:
            self.critical_ends = [e for e in self.critical_ends if e >= oldest]
        k_crit = min(int(self.critical_replay_fraction * b), b - pos) if self.critical_ends else 0
        if k_crit > 0:
            ends = self.rng.choice(self.critical_ends, k_crit)
            offsets = self.rng.integers(0, min(self.critical_replay_ticks, max(n, 1)), k_crit)
            idx[pos : pos + k_crit] = np.maximum(oldest, ends - offsets) % cap
            pos += k_crit

        # The most recent ticks, driven at the current speed and alpha
        k_rec = min(int(self.recent_replay_fraction * b), b - pos)
        if k_rec > 0 and n > 0:
            offsets = self.rng.integers(1, min(self.recent_replay_ticks, n) + 1, k_rec)
            idx[pos : pos + k_rec] = (self.size - offsets) % cap
        return idx

    def n_step_returns(self, idx: np.ndarray, key: str = "rew", gamma: float | None = None, n_step: int | None = None):
        b, cap = self.buf, self.capacity
        g = self.gamma if gamma is None else gamma
        steps = self.n_step if n_step is None else n_step
        use_risk = key == "rew" and self.safety_risk_weight > 0.0 and self.safety.ready

        def value(i):
            # The reward of a tick, less the penalty for its predicted crash risk
            val = b[key][i].astype(np.float64)
            if use_risk:
                val = val - self.safety_risk_weight * b["risk"][i].astype(np.float64)
            return val

        stored_after = (self.size - 1 - idx) % cap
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
        n = min(self.size, self.capacity)
        if n < self.batch_size:
            return
        idx = self._sample_batch_indices(n, focus_end=focus_end, focus_start=focus_start)
        obs = self.buf["obs"][idx]
        self._update_critics(idx, obs)
        self.updates += 1
        self.critic_loss_n += 1
        if critic_only:
            self._soft_update_critic_targets()
            return
        if self.updates % self.policy_delay:
            return
        self._update_actor(idx, obs, in_warmup=warmup_only or not self.warmup_done)
        self.actor_target.soft_update(self.actor, self.tau)
        self._soft_update_critic_targets()

    def _soft_update_critic_targets(self) -> None:
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.soft_update(critic, self.tau)

    def _target_critic_in(self, next_obs: np.ndarray, a_cur: np.float32) -> np.ndarray:
        noise = np.clip(
            self.rng.normal(0.0, self.target_noise, (len(next_obs), ACTION_DIM)),
            -self.target_noise_clip,
            self.target_noise_clip,
        ).astype(np.float32)
        next_pi = np.clip(self.actor_target(next_obs) + noise, -1.0, 1.0)
        next_pp = next_obs[:, self.pp_cols]
        next_act = (np.float32(1.0) - a_cur) * next_pp + a_cur * next_pi
        return np.concatenate([next_obs, next_act], axis=1)

    def _update_critics(self, idx: np.ndarray, obs: np.ndarray) -> None:
        act = self.buf["act"][idx]
        rew, next_obs, done, discount = self.n_step_returns(idx)
        # The target action is blended at the current alpha, so transitions from every earlier alpha stay usable
        next_in = self._target_critic_in(next_obs, np.float32(self.alpha))
        q_targs = np.stack([t(next_in) for t in self.critic_targets], axis=0)
        next_q = np.mean(q_targs, axis=0) - np.float32(self.target_lcb_beta) * np.std(q_targs, axis=0)
        target = rew + discount * (np.float32(1.0) - done) * next_q

        critic_in = np.concatenate([obs, act], axis=1)
        bsz = np.float32(len(idx))
        hdelta = np.float32(self.huber_delta)
        for critic in self.critics:
            q, cache = critic.forward(critic_in)
            err = q - target
            self.critic_loss_sum += float(np.mean(err * err)) / self.num_critics
            # Huber gradient: the error is clipped so a crash transition cannot swamp the batch
            grad_q = np.where(np.abs(err) <= hdelta, err, hdelta * np.sign(err)) / bsz
            grads, _ = critic.backward(cache, grad_q)
            critic.apply(grads)

    def _update_actor(self, idx: np.ndarray, obs: np.ndarray, in_warmup: bool) -> None:
        bsz = np.float32(len(idx))
        policy, actor_cache = self.actor.forward(obs)
        pp_act = obs[:, self.pp_cols]

        # Imitate pure pursuit, in full during warmup and then in proportion to its share of the command
        w_im_f = self.imitation_weight if in_warmup else (1.0 - self.alpha) * self.imitation_weight
        w_im = np.float32(w_im_f)
        diff_pp = policy - pp_act
        grad_pi = (np.float32(2.0) * w_im / bsz) * diff_pp
        loss = float(w_im * np.mean(np.sum(diff_pp * diff_pp, axis=1)))

        # Keep the output close to the output at the next observation
        if self.smoothness_weight > 0.0:
            same = np.float32(1.0) - self.buf["done"][idx, None]
            diff_t = same * (policy - self.actor(self.buf["next_obs"][idx]))
            w_sm = np.float32(self.smoothness_weight)
            grad_pi = grad_pi + (np.float32(2.0) * w_sm / bsz) * diff_t
            loss += float(w_sm * np.mean(np.sum(diff_t * diff_t, axis=1)))

        if not in_warmup and self.alpha > 0.0:
            # Stay close to the policy that is driving; too far from it, the Q term is skipped for this update
            allow_rl = True
            if self.trust_region_weight > 0.0 or self.tr_max_l2 > 0.0:
                diff_tr = policy - self.actor_act(obs)
                tr_l2 = float(np.mean(np.sum(diff_tr * diff_tr, axis=1)))
                if self.tr_max_l2 > 0.0 and tr_l2 > self.tr_max_l2:
                    allow_rl = False
                if self.trust_region_weight > 0.0:
                    w_tr = np.float32(self.trust_region_weight)
                    grad_pi = grad_pi + (np.float32(2.0) * w_tr / bsz) * diff_tr
                    loss += float(w_tr * tr_l2)
            if allow_rl:
                q_loss, q_grad = self._q_loss_and_grad(obs, pp_act, policy)
                loss += q_loss
                grad_pi = grad_pi + q_grad

        self.actor_loss_sum += loss
        self.actor_loss_n += 1
        grads, _ = self.actor.backward(actor_cache, grad_pi)
        self.actor.apply(grads)

    def _q_loss_and_grad(self, obs: np.ndarray, pp_act: np.ndarray, policy: np.ndarray):
        # Loss -rl_weight * mean(Q_mean - beta * Q_std) / q_scale of the blended command, and its policy gradient
        a_cur = np.float32(self.alpha)
        bsz = np.float32(len(obs))
        a_blend = (np.float32(1.0) - a_cur) * pp_act + a_cur * policy
        c_in = np.concatenate([obs, a_blend], axis=1)
        qs = []
        caches = []
        for critic in self.critics:
            q_k, c_k = critic.forward(c_in)
            qs.append(q_k)
            caches.append(c_k)
        q_stack = np.stack(qs, axis=0)
        q_mean = np.mean(q_stack, axis=0)
        q_std = np.sqrt(np.mean(np.square(q_stack - q_mean), axis=0) + np.float32(self.q_std_eps))
        q_lcb = q_mean - np.float32(self.actor_lcb_beta) * q_std
        q_scale = np.float32(max(float(np.mean(np.abs(q_mean))), self.min_q_scale))
        w_rl = np.float32(self.rl_weight)
        objective = float(w_rl * np.mean(q_lcb) / q_scale)
        self.q_std_sum += float(np.mean(q_std))
        self.q_std_n += 1

        k_inv = np.float32(1.0 / self.num_critics)
        beta_a = np.float32(self.actor_lcb_beta)
        dq_da = np.zeros_like(policy)
        for k, critic in enumerate(self.critics):
            dq_k = -w_rl * (k_inv - beta_a * (q_stack[k] - q_mean) * k_inv / q_std) / (q_scale * bsz)
            _, dq_din = critic.backward(caches[k], dq_k)
            dq_da += dq_din[:, -ACTION_DIM:]
        return -objective, a_cur * dq_da

    # Lap ends

    def _cancel_pending(self) -> None:
        self.pending_updates = 0  # lap-end updates still to run, a few per tick
        self.pending_warmup_only = False  # those updates only imitate pure pursuit
        self.pending_warmup_end = False  # warmup ends when they finish
        self.pending_next_alpha = None  # alpha to apply when they finish
        self.pending_commit_actor = False  # copy actor to actor_act when they finish

    def _commit_lap_end(self, warmup_end: bool, next_alpha: float | None, commit_actor: bool) -> None:
        if warmup_end:
            self.warmup_done = True
            self.actor_safe.copy_from(self.actor)
            self.has_safe = True
        if next_alpha is not None:
            self.alpha = next_alpha
        if commit_actor:
            self.actor_act.copy_from(self.actor)
        self._cancel_pending()

    def _drain_pending_updates(self, t: float) -> None:
        k_run = min(self.pending_updates, self.max_updates_per_tick)
        for _ in range(k_run):
            self.update(warmup_only=self.pending_warmup_only)
        self.pending_updates -= k_run
        if self.pending_updates == 0:
            self._commit_lap_end(self.pending_warmup_end, self.pending_next_alpha, self.pending_commit_actor)
            if self.checkpoint_dir:
                self.save_learner()
                self.last_save_s = t

    def end_lap(self, completed: bool, lap_time_s: float, synchronous_updates: bool = False):
        self.laps += 1
        alpha_driven = self.alpha
        was_safety_ready = self.safety.ready
        # The risk model is refitted before the lap-end updates so they all train on the same risk penalties
        if self.training:
            self._fit_safety_model()

        if completed:
            self._finish_completed_lap(alpha_driven, was_safety_ready, synchronous_updates)
        else:
            self._finish_crashed_lap(synchronous_updates)

        if self.checkpoint_dir:
            mean_speed = self.lap_speed_sum / max(self.lap_ticks, 1)
            self.log_lap(completed, lap_time_s, alpha_driven, mean_speed, self.lap_max_cte)
            self.save_lap_buffer()
            self.save_learner()
            if self.laps % self.snapshot_every_laps == 0:
                self.save_snapshot(alpha_driven if completed else self.alpha)
        self.lap_start = self.size
        self._reset_lap_stats()
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0

    def _finish_completed_lap(self, alpha_driven: float, was_safety_ready: bool, synchronous_updates: bool) -> None:
        self.completed_laps += 1
        ticks = max(self.lap_ticks, 1)
        mean_q_std = (self.q_std_sum / self.q_std_n) if self.q_std_n > 0 else 0.0
        risk_warning = (
            was_safety_ready
            and self.safety_warn_alpha_step_ratio > 0.0
            and self.lap_high_risk_ticks / ticks > self.safety_warn_high_risk_pct
        )
        is_clean = (
            not risk_warning
            and self.lap_max_cte <= self.alpha_hold_cte_m
            and self.lap_hazard_ticks / ticks <= self.alpha_hold_hazard_pct
            and (self.alpha_hold_q_std <= 0.0 or self.q_std_n == 0 or mean_q_std <= self.alpha_hold_q_std)
        )
        if alpha_driven > 0.0 and is_clean:
            self.actor_safe.copy_from(self.actor_act)
            self.has_safe = True
            # The verified policy is replaced after a crash or by a clean lap at an alpha at least as high
            alpha_not_lower = alpha_driven >= self.verified_alpha - self.verified_alpha_tol
            if not self.has_verified or self.crashed_since_verified or alpha_not_lower:
                self.actor_verified.copy_from(self.actor_act)
                self.verified_alpha = alpha_driven
                self.has_verified = True
                self.crashed_since_verified = False

        is_warmup_end = (not self.warmup_done) and (self.completed_laps >= self.warmup_laps)
        step_up = min(self.alpha + self.alpha_step, 1.0)
        if is_warmup_end:
            next_alpha = step_up
        elif not self.warmup_done:
            next_alpha = self.alpha
        elif risk_warning and alpha_driven > 0.0:
            step_down = self.alpha - self.safety_warn_alpha_step_ratio * self.alpha_step
            next_alpha = max(step_down, self.alpha_step)
        elif alpha_driven <= 0.0 or is_clean:
            next_alpha = step_up
        else:
            next_alpha = self.alpha

        extra = self.warmup_pretrain_updates if is_warmup_end else self.lap_end_updates
        if synchronous_updates or extra <= 0:
            for _ in range(extra):
                self.update(warmup_only=is_warmup_end)
            self._commit_lap_end(is_warmup_end, next_alpha, commit_actor=True)
        else:
            # Spread the updates over the next ticks; alpha and actor_act change when they finish
            self.pending_updates += extra
            self.pending_commit_actor = True
            self.pending_next_alpha = next_alpha
            if is_warmup_end:
                self.pending_warmup_only = True
                self.pending_warmup_end = True

    def _finish_crashed_lap(self, synchronous_updates: bool) -> None:
        self._cancel_pending()
        # Alpha drops before the updates below, so they train at the alpha the next lap is driven with
        if self.warmup_done:
            self.alpha = max(self.alpha - self.failure_step_ratio * self.alpha_step, 0.0)
        self.crashed_since_verified = True

        if self.has_safe:
            self.actor.copy_from(self.actor_safe)
            self.actor_act.copy_from(self.actor_safe)
            self.actor_target.copy_from(self.actor_safe)
        else:
            self.actor.soft_update(self.actor_act, self.no_safe_policy_tau)

        extra = self.lap_end_updates
        if extra <= 0:
            return
        if not synchronous_updates:
            self.pending_updates = extra
            self.pending_commit_actor = self.crash_commit_actor
            return
        # The critics learn the crash first, then the actor is updated against them
        focus_start = self.lap_start
        focus_end = (self.size - 1) if self.size > self.lap_start else None
        k_critic = int(extra * self.crash_critic_warmup_frac)
        for _ in range(k_critic):
            self.update(critic_only=True, focus_end=focus_end, focus_start=focus_start)
        for _ in range(extra - k_critic):
            self.update(focus_end=focus_end, focus_start=focus_start)
        if self.crash_commit_actor:
            self.actor_act.copy_from(self.actor)

    # Persistence

    def close(self) -> None:
        if self.open_stream is not None:
            self.open_stream.close()
            self.open_stream = None

    def __del__(self):
        self.close()

    def _open_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "open_transitions.bin")

    def _open_transition_stream(self):
        self.close()
        self.open_stream = open(self._open_path(), "ab")

    def _reset_transition_stream(self):
        self.close()
        if self.checkpoint_dir:
            self.open_stream = open(self._open_path(), "wb")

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
            writer.writerow([round(v, self.lap_log_decimals) if isinstance(v, float) else v for v in row.values()])

    def save_lap_buffer(self):
        self.write_npz(
            os.path.join(self.checkpoint_dir, f"buffer_{self.laps:04d}.npz"),
            self.buffer_slice(self.lap_start, self.size),
        )
        self._reset_transition_stream()

    def nets(self):
        # (name, net, weights_only): only the nets being trained need their optimizer state saved
        entries = [
            ("actor", self.actor, False),
            ("actor_target", self.actor_target, True),
            ("actor_act", self.actor_act, True),
            ("actor_safe", self.actor_safe, True),
            ("actor_verified", self.actor_verified, True),
        ]
        for i, c in enumerate(self.critics):
            entries.append((f"critic{i}", c, False))
        for i, c in enumerate(self.critic_targets):
            entries.append((f"critic_target{i}", c, True))
        return entries

    def save_learner(self):
        arrays = self.safety.state()
        for name, net, weights_only in self.nets():
            arrays.update(net.state(name, weights_only=weights_only))
        self.write_npz(
            os.path.join(self.checkpoint_dir, "learner.npz"),
            arrays,
            alpha=self.alpha,
            verified_alpha=self.verified_alpha,
            has_safe=int(self.has_safe),
            has_verified=int(self.has_verified),
            crashed_since_verified=int(self.crashed_since_verified),
            laps=self.laps,
            completed_laps=self.completed_laps,
            warmup_done=int(self.warmup_done),
            updates=self.updates,
        )

    def save_snapshot(self, alpha: float):
        # A snapshot is what eval_snapshot loads: one actor, its alpha and the risk model
        net = self.actor_verified if self.has_verified else self.actor_act
        if self.has_verified:
            alpha = self.verified_alpha
        arrays = {**net.state("actor", weights_only=True), **self.safety.state()}
        self.write_npz(os.path.join(self.checkpoint_dir, "snapshots", f"lap_{self.laps:04d}.npz"), arrays, alpha=alpha)

    @staticmethod
    def write_npz(path, arrays, **scalars):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays, **{k: np.array(v) for k, v in scalars.items()})
        os.replace(tmp, path)

    def _read_open_transitions(self):
        path = self._open_path()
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
            lap[key] = mat[:, col : col + width].reshape(n, *self.buf[key].shape[1:]).copy()
            col += width
        return lap

    def _reseed_rng(self) -> None:
        # A restart continues with new noise and batches instead of replaying the ones from seed
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.laps, self.updates]))

    def load(self):
        learner = os.path.join(self.checkpoint_dir, "learner.npz")
        if not os.path.exists(learner):
            return
        data = np.load(learner)
        for name, net, weights_only in self.nets():
            if f"{name}.p0" in data:
                net.load(data, name, weights_only=weights_only)
            elif name in ("actor_safe", "actor_verified"):
                net.copy_from(self.actor_act)
        self.alpha = float(data["alpha"])
        self.laps = int(data["laps"])
        self.updates = int(data["updates"])
        self.completed_laps = int(data["completed_laps"]) if "completed_laps" in data else self.laps
        if "warmup_done" in data:
            self.warmup_done = bool(int(data["warmup_done"]))
        else:
            self.warmup_done = self.completed_laps >= self.warmup_laps
        if "verified_alpha" in data:
            self.verified_alpha = float(data["verified_alpha"])
        if "has_safe" in data:
            self.has_safe = bool(int(data["has_safe"]))
        if "has_verified" in data:
            self.has_verified = bool(int(data["has_verified"]))
        if "crashed_since_verified" in data:
            self.crashed_since_verified = bool(int(data["crashed_since_verified"]))
        self.safety.load(data)
        for path in sorted(glob.glob(os.path.join(self.checkpoint_dir, "buffer_[0-9]*.npz"))):
            self.append_buffer(np.load(path))
        self._refresh_buffer_risk()
        self.lap_start = self.size
        self._reseed_rng()

        # The episode_ended_ok file marks a clean shutdown; without it the unfinished lap on disk is a crash
        clean_end = os.path.join(self.checkpoint_dir, "episode_ended_ok")
        if os.path.exists(clean_end):
            os.remove(clean_end)
            if os.path.exists(self._open_path()):
                os.remove(self._open_path())
            return
        lap = self._read_open_transitions()
        if lap is None:
            return
        lap["done"][-1] = 1.0
        lap["rew"][-1] -= self.crash_penalty
        self.append_buffer(lap)
        self.lap_ticks = len(lap["rew"])
        self.lap_speed_sum = self.obs_vx_scale_mps * float(np.sum(lap["obs"][:, OBS_VX]))
        self.lap_max_cte = float(self.obs_cte_scale_m * np.max(np.abs(lap["obs"][:, OBS_CTE])))
        self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
        self._reseed_rng()
