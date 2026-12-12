"""RL policy blended with pure pursuit, with authority earned by clean completed laps (EARN).

The executed command is (1 - alpha) * pure_pursuit + alpha * policy, with full physical
action reachability (no arbitrary speed, acceleration, or steering caps). An ensemble of
LayerNorm critics learns dynamics-invariant Q(s, a_exec) online; the actor optimizes
pessimistic LCB Q through the blend with per-lap trust-region gating, gradual quality-gated
authority scheduling, clean crash backoff, and verified-clean policy snapshots.

https://github.com/EVC-Purdue/A27/issues/36
"""

import csv
import glob
import math
import os
from collections import deque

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

WINDOW_EDGES_M = ((0.0, 6.0), (6.0, 14.0), (14.0, 24.0), (24.0, 36.0), (36.0, 50.0))
TIME_LOOKAHEADS_S = (0.5, 1.0, 1.6, 2.3)
DEFAULT_DT_S = 0.02
MAX_STEER_FOR_KIN_RAD = 1.2
SAFETY_FEAT_DIM = 12
SAFETY_FIT_MAX_NEG = 20000
SAFETY_FIT_MAX_POS = 10000

DEFAULT_PP_PARAMS = {
    "wheelbase_m": 1.05,
    "max_steering_rad": 0.45,
    "lookahead_time_s": 0.6,
    "min_lookahead_m": 2.0,
    "max_lookahead_m": 8.0,
    "min_target_m": 0.5,
    "plan_distance_m": 20.0,
    "speed_cap_mps": 8.0,
    "lateral_accel_max_mps2": 6.0,
    "brake_decel_mps2": 4.0,
    "search_window": 50,
    "resync_m": 5.0,
    "search_max_heading_error_rad": 1.57,
    "loop_gap_m": 3.0,
    "loop_min_length_m": 30.0,
    "rejoin_start_cte_m": 3.0,
    "rejoin_stop_cte_m": 1.0,
    "rejoin_merge_distance_m": 15.0,
    "rejoin_min_radius_m": 2.0,
    "rejoin_retry_factor": 1.5,
    "rejoin_handle_fraction": 0.333,
    "rejoin_min_handle_m": 1.0,
    "rejoin_min_gap_m": 0.5,
    "rejoin_points": 50,
    "rejoin_end_points": 5,
    "rejoin_start_speed_fraction": 0.4,
}


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _finite_or(value: float, fallback: float) -> float:
    return float(value) if math.isfinite(value) else float(fallback)


class RlController(Controller):
    name = "rl"

    def __init__(self, params: dict):
        super().__init__(params)
        pp_params = {**DEFAULT_PP_PARAMS, **params.get("pure_pursuit", {})}
        # Disable Bezier rejoin inside the RL prior so PP always aims smoothly back toward the line
        pp_params["rejoin_start_cte_m"] = 100.0
        self.pp = PurePursuitController(pp_params)
        self.wheelbase_m = float(pp_params["wheelbase_m"])
        self.max_steering_rad = float(pp_params["max_steering_rad"])
        self.max_speed_mps = float(params.get("max_speed_mps", 20.0))

        default_la = [0.0, 4.0, 8.0, 13.0, 19.0, 26.0, 34.0, 44.0]
        self.lookaheads_m = [float(d) for d in params.get("curvature_lookaheads_m", default_la)]
        self.history_ticks = int(params.get("command_history_ticks", 30))
        self.history_stride = int(params.get("command_history_stride", 3))
        self.history_len = len(range(0, self.history_ticks, self.history_stride))
        self.pp_cols = [14 + 2 * self.history_len, 15 + 2 * self.history_len]

        # Authority schedule (gradual, quality-gated ramp with non-decaying crash backoff)
        self.warmup_laps = int(params.get("warmup_laps", 3))
        self.alpha_step = 1.0 / max(int(params.get("laps_to_full_authority", 20)), 1)
        self.failure_step_ratio = float(params.get("failure_step_ratio", 3.0))
        self.alpha_hold_cte_m = float(params.get("alpha_hold_cte_m", 1.75))
        self.alpha_hold_hazard_pct = float(params.get("alpha_hold_hazard_pct", 1.0))
        self.alpha_hold_q_std = float(params.get("alpha_hold_q_std", 0.0))

        # Learning
        self.num_critics = int(params.get("num_critics", 3))
        self.layer_norm = bool(params.get("layer_norm", True))
        self.weight_decay = float(params.get("weight_decay", 1e-4))
        self.gamma = float(params.get("gamma", 0.985))
        self.n_step = int(params.get("n_step", 25))
        self.tau = float(params.get("tau", 0.005))
        self.batch_size = int(params.get("batch_size", 64))
        self.huber_delta = float(params.get("huber_delta", 10.0))
        self.target_lcb_beta = float(params.get("target_lcb_beta", 0.85))
        self.actor_lcb_beta = float(params.get("actor_lcb_beta", 0.45))
        self.rl_weight = float(params.get("rl_weight", 3.5))
        self.imitation_weight = float(params.get("imitation_weight", 1.0))
        self.trust_region_weight = float(params.get("trust_region_weight", 0.10))
        self.tr_max_l2 = float(params.get("tr_max_l2", 0.06))
        self.smoothness_weight = float(params.get("smoothness_weight", 0.35))
        self.target_noise = float(params.get("target_noise", 0.12))
        self.target_noise_clip = float(params.get("target_noise_clip", 0.3))
        self.policy_delay = int(params.get("policy_delay", 2))
        self.update_every_ticks = int(params.get("update_every_ticks", 3))
        self.lap_end_updates = int(params.get("lap_end_updates", 150))
        self.warmup_pretrain_updates = int(params.get("warmup_pretrain_updates", 250))
        self.max_updates_per_tick = int(params.get("max_updates_per_tick", 4))
        self.policy_refresh_s = float(params.get("policy_refresh_s", 0.0))
        self.decision_ticks = max(int(params.get("decision_ticks", 1)), 1)
        self.crash_critic_warmup_frac = float(params.get("crash_critic_warmup_frac", 0.5))
        self.crash_focus_fraction = float(params.get("crash_focus_fraction", 0.15))
        self.crash_commit_actor = bool(params.get("crash_commit_actor", True))

        # Critic-guided safe exploration (filters risky OU noise via learned Q ensemble)
        self.explore_candidates = int(params.get("explore_candidates", 5))
        self.explore_lcb_beta = float(params.get("explore_lcb_beta", 1.0))
        self.explore_q_margin = float(params.get("explore_q_margin", 1.5))

        # Replay sampling
        self.recent_replay_fraction = float(params.get("recent_replay_fraction", 0.55))
        self.recent_replay_ticks = int(params.get("recent_replay_ticks", 35000))
        self.critical_replay_fraction = float(params.get("critical_replay_fraction", 0.20))
        self.critical_replay_ticks = int(params.get("critical_replay_ticks", 250))

        # Correlated exploration (Ornstein-Uhlenbeck, separate time constants for drive lag vs steering)
        self.exploration_sigma_speed = float(params.get("exploration_sigma_speed", 0.10))
        self.exploration_sigma_steer = float(params.get("exploration_sigma_steer", 0.045))
        default_tau = float(params.get("exploration_tau_s", 0.25))
        self.exploration_tau_speed_s = float(params.get("exploration_tau_speed_s", max(default_tau, 0.8)))
        self.exploration_tau_steer_s = float(params.get("exploration_tau_steer_s", default_tau))
        self.exploration_min_scale = float(params.get("exploration_min_scale", 0.35))
        self.exploration_decay_laps = float(params.get("exploration_decay_laps", 60.0))
        self.warmup_noise_speed = float(params.get("warmup_noise_speed", 0.02))
        self.warmup_noise_steer = float(params.get("warmup_noise_steer", 0.02))

        # Reward shaping (minimum-time progress with tight recoverable corridor and tyre-frame precursors)
        self.progress_scale_mps = float(params.get("progress_scale_mps", 5.0))
        self.time_penalty = float(params.get("time_penalty", 0.25))
        self.cte_free_m = float(params.get("cte_free_m", 1.15))
        self.cte_base_weight = float(params.get("cte_base_weight", 0.005))
        self.cte_barrier_weight = float(params.get("cte_barrier_weight", 3.0))
        self.cte_outward_weight = float(params.get("cte_outward_weight", 1.2))
        self.beta_free_deg = float(params.get("beta_free_deg", 5.5))
        self.beta_weight = float(params.get("beta_weight", 0.05))
        self.yaw_free_dps = float(params.get("yaw_free_dps", 12.0))
        self.yaw_excess_weight = float(params.get("yaw_excess_weight", 0.008))
        self.wheel_slip_free = float(params.get("wheel_slip_free", 0.09))
        self.wheel_slip_weight = float(params.get("wheel_slip_weight", 40.0))
        self.action_smooth_weight = float(params.get("action_smooth_weight", 0.25))
        self.crash_penalty = float(params.get("crash_penalty", 50.0))

        # Step-level online safety risk model (strictly speed-free)
        self.safety_risk_weight = float(params.get("safety_risk_weight", 2.5))
        self.safety_risk_horizon_ticks = max(int(params.get("safety_risk_horizon_ticks", 150)), 1)
        self.safety_risk_l2 = float(params.get("safety_risk_l2", 50.0))
        self.safety_risk_threshold = float(params.get("safety_risk_threshold", 0.5))
        self.safety_warn_risk_prob = float(params.get("safety_warn_risk_prob", 0.85))
        self.safety_warn_high_risk_pct = float(params.get("safety_warn_high_risk_pct", 0.04))
        self.safety_warn_alpha_step_ratio = float(params.get("safety_warn_alpha_step_ratio", 1.0))

        # Onboard physical crash detector (off-track, wrong-way, or sustained reverse)
        self.crash_detect_enabled = bool(params.get("crash_detect_enabled", True))
        self.crash_off_track_cte_m = float(params.get("crash_off_track_cte_m", 3.5))
        self.crash_wrong_way_rad = float(params.get("crash_wrong_way_rad", 1.5708))
        self.crash_reverse_speed_mps = float(params.get("crash_reverse_speed_mps", 0.5))
        self.crash_hold_s = float(params.get("crash_hold_s", 0.15))

        # Persistence
        raw_checkpoint_dir = str(params.get("checkpoint_dir", ""))
        self.checkpoint_dir = os.path.expanduser(raw_checkpoint_dir) if raw_checkpoint_dir else ""
        self.save_period_s = float(params.get("save_period_s", 5.0))
        self.snapshot_every_laps = int(params.get("snapshot_every_laps", 5))
        raw_eval_snapshot = str(params.get("eval_snapshot", ""))
        self.eval_snapshot = os.path.expanduser(raw_eval_snapshot) if raw_eval_snapshot else ""
        self.eval_alpha_override = float(params.get("eval_alpha_override", -1.0))
        self.training = not bool(self.eval_snapshot)

        self.seed = int(params.get("seed", 0))
        self.rng = np.random.default_rng(self.seed)
        self.obs_dim = (
            16 + 2 * self.history_len + len(self.lookaheads_m) + len(WINDOW_EDGES_M) + len(TIME_LOOKAHEADS_S)
        )
        hidden = [int(params.get("hidden_units", 96))] * 2
        critic_hidden = [int(params.get("critic_hidden_units", 96))] * 2
        lr = float(params.get("learning_rate", 4e-4))
        actor_lr = float(params.get("actor_learning_rate", 3.5e-4))

        self.actor = Mlp([self.obs_dim, *hidden, 2], self.rng, tanh_out=True, lr=actor_lr, layer_norm=self.layer_norm)
        self.actor_target = Mlp([self.obs_dim, *hidden, 2], self.rng, tanh_out=True, layer_norm=self.layer_norm)
        self.actor_act = Mlp([self.obs_dim, *hidden, 2], self.rng, tanh_out=True, layer_norm=self.layer_norm)
        self.actor_safe = Mlp([self.obs_dim, *hidden, 2], self.rng, tanh_out=True, layer_norm=self.layer_norm)
        self.actor_verified = Mlp([self.obs_dim, *hidden, 2], self.rng, tanh_out=True, layer_norm=self.layer_norm)
        self.critics = [
            Mlp(
                [self.obs_dim + 2, *critic_hidden, 1],
                self.rng,
                lr=lr,
                layer_norm=self.layer_norm,
                weight_decay=self.weight_decay,
            )
            for _ in range(self.num_critics)
        ]
        self.critic_targets = [
            Mlp([self.obs_dim + 2, *critic_hidden, 1], self.rng, layer_norm=self.layer_norm)
            for _ in range(self.num_critics)
        ]
        self.actor_target.copy_from(self.actor)
        self.actor_act.copy_from(self.actor)
        self.actor_safe.copy_from(self.actor)
        self.actor_verified.copy_from(self.actor)
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.copy_from(critic)

        capacity = int(params.get("buffer_capacity", 600000))
        self.buf = {
            "obs": np.zeros((capacity, self.obs_dim), np.float32),
            "act": np.zeros((capacity, 2), np.float32),
            "rew": np.zeros(capacity, np.float32),
            "next_obs": np.zeros((capacity, self.obs_dim), np.float32),
            "hazard": np.zeros(capacity, np.float32),
            "done": np.zeros(capacity, np.float32),
            "safety_feat": np.zeros((capacity, SAFETY_FEAT_DIM), np.float32),
            "risk": np.zeros(capacity, np.float32),
        }
        self.record_floats = 2 * self.obs_dim + 5 + SAFETY_FEAT_DIM
        self.safety_ready = False
        self.safety_mu = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
        self.safety_sd = np.ones(SAFETY_FEAT_DIM, dtype=np.float32)
        self.safety_w = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
        self.safety_b = 0.0
        self.size = 0
        self.critical_ends = []
        self.lap_start = 0
        self.alpha = 0.0
        self.verified_alpha = 0.0
        self.has_safe = False
        self.has_verified = False
        self.crashed_since_verified = False
        self.laps = 0
        self.completed_laps = 0
        self.warmup_done = self.warmup_laps <= 0
        self.updates = 0
        self.pending_updates = 0
        self.pending_commit_actor = False
        self.pending_warmup_only = False
        self.pending_warmup_end = False
        self.pending_next_alpha = None
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0
        self.line_s = None
        self.line_kappa = None
        self.line_length_m = 0.0
        self._cached_line = None
        self.open_stream = None
        self.crash_detector = CrashDetector(
            enabled=self.crash_detect_enabled,
            off_track_cte_m=self.crash_off_track_cte_m,
            wrong_way_rad=self.crash_wrong_way_rad,
            reverse_speed_mps=self.crash_reverse_speed_mps,
            hold_s=self.crash_hold_s,
        )
        self.last_crash_cause: str | None = None
        self.reset()

        if self.eval_snapshot:
            data = np.load(self.eval_snapshot)
            self.actor_act.load(data, "actor", weights_only=True)
            self.alpha = (
                float(self.eval_alpha_override)
                if 0.0 <= self.eval_alpha_override <= 1.0
                else float(data["alpha"])
            )
            self._load_safety_state(data)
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
        self.pose_hist = deque(maxlen=6)
        self.vy_est = 0.0
        self.ax_est = 0.0
        self.prev_vx = None
        self.prev_steer = None
        self.prev_time = None
        self.ou_noise = np.zeros(2, dtype=np.float64)
        self.lap_progress_m = 0.0
        self.lap_start_s = None
        self.lap_speed_sum = 0.0
        self.lap_ticks = 0
        self.lap_hazard_ticks = 0
        self.lap_high_risk_ticks = 0
        self.lap_max_cte = 0.0
        self.last_save_s = None
        self.last_refresh_s = None
        self.tick = 0
        self.decision = None
        self.decision_reward = 0.0
        self.decision_hazard = 0.0
        self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
        self.held_policy = None
        if self.size > self.lap_start:
            # Mid-lap state exit (e.g. AUTONOMOUS -> MANUAL/IDLE): start fresh stream without concatenating runs
            self.lap_start = self.size
            self._reset_transition_stream()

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
        if self.prev_time is not None and abs(dt) <= 1e-4:
            # Duplicate/stale odom stamp: preserve pose history and filtered kinematic estimates
            return self.vy_est, self.ax_est, 0.0
        if self.prev_time is None or dt < -1e-4 or dt > 0.25:
            self.pose_hist.clear()
            self.pose_hist.append((t, x_m, y_m, yaw_rad))
            self.vy_est = clamp(vy_mps, -10.0, 10.0)
            self.ax_est = 0.0
            steer_rate = 0.0
        else:
            # 5-tick finite difference filters GPS update jitter while tracking real lateral slip
            t0, x0, y0, yaw0 = self.pose_hist[0]
            span = t - t0
            if abs(vy_mps) > 1e-6:
                self.vy_est = clamp(vy_mps, -10.0, 10.0)
            elif span > 1e-3:
                vwx = (x_m - x0) / span
                vwy = (y_m - y0) / span
                yaw_mid = yaw0 + 0.5 * _wrap_angle(yaw_rad - yaw0)
                vy_raw = -vwx * math.sin(yaw_mid) + vwy * math.cos(yaw_mid)
                c = dt / (0.04 + dt)
                self.vy_est = (1.0 - c) * self.vy_est + c * clamp(vy_raw, -10.0, 10.0)
            c_a = dt / (0.06 + dt)
            ax_raw = (vx_mps - self.prev_vx) / dt if self.prev_vx is not None else 0.0
            self.ax_est = (1.0 - c_a) * self.ax_est + c_a * clamp(ax_raw, -20.0, 20.0)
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
        # Sample 5 points across the window and keep the signed curvature with largest magnitude
        best = 0.0
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            k = self._curvature_at_s(s0 + d_start + frac * (d_end - d_start), is_loop)
            if abs(k) > abs(best):
                best = k
        return best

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
        beta_rad = math.atan2(vy, max(abs(vx), 1.5)) if abs(vx) > 1.0 else 0.0
        ay_mps2 = vx * yaw_rate
        steer_kin = clamp(steer_angle, -MAX_STEER_FOR_KIN_RAD, MAX_STEER_FOR_KIN_RAD)
        r_kin = vx * math.tan(steer_kin) / self.wheelbase_m
        r_excess_signed = yaw_rate - r_kin
        # Credit kinematic yaw rate only in the turn direction so countersteer never adds |r_kin|
        r_kin_same_dir = max(0.0, math.copysign(1.0, yaw_rate) * r_kin)
        r_excess_pos = max(0.0, abs(yaw_rate) - r_kin_same_dir)
        rear_slip = (wheel_speed - vx) / max(abs(vx), 1.5) if abs(vx) > 1.0 else 0.0

        is_loop = line.is_loop
        curv_fixed = [clamp(5.0 * self._curvature_at_s(s_m + d, is_loop), -2.0, 2.0) for d in self.lookaheads_m]
        curv_win = [
            clamp(5.0 * self._window_peak_curvature(s_m, d0, d1, is_loop), -2.0, 2.0)
            for d0, d1 in WINDOW_EDGES_M
        ]
        v_eff = max(vx, 3.0)
        curv_time = [
            clamp(5.0 * self._curvature_at_s(s_m + clamp(v_eff * dt_s, 2.0, 55.0), is_loop), -2.0, 2.0)
            for dt_s in TIME_LOOKAHEADS_S
        ]
        pp_speed_norm = clamp(2.0 * pp_out.speed_setpoint_mps / self.max_speed_mps - 1.0, -1.0, 1.0)
        pp_steer_norm = clamp(pp_out.steering_rad / self.max_steering_rad, -1.0, 1.0)
        if not self.commands_initialized:
            # Seed command history from actual initial speed/steering rather than 10 m/s (0.0)
            init_cmd = (
                clamp(2.0 * vx / self.max_speed_mps - 1.0, -1.0, 1.0),
                clamp(steer_angle / self.max_steering_rad, -1.0, 1.0),
            )
            self.commands = deque([init_cmd] * self.history_ticks, maxlen=self.history_ticks)
            self.commands_initialized = True
        hist = [v for k in range(0, self.history_ticks, self.history_stride) for v in self.commands[-1 - k]]

        obs = np.array(
            [
                vx / 10.0,
                clamp(vy / 2.0, -3.0, 3.0),
                clamp(beta_rad * 3.0, -3.0, 3.0),
                clamp(yaw_rate, -4.0, 4.0),
                clamp(r_excess_signed / 2.0, -3.0, 3.0),
                clamp(ax / 10.0, -2.0, 2.0),
                clamp(ay_mps2 / 10.0, -2.0, 2.0),
                clamp(cte / 3.0, -2.5, 2.5),
                clamp(cte_dot / 3.0, -3.0, 3.0),
                heading_error,
                clamp(steer_angle / self.max_steering_rad, -1.5, 1.5),
                clamp(steer_rate / 2.0, -3.0, 3.0),
                clamp(steer_current / 20.0, -2.0, 2.0),
                clamp(rear_slip / 0.2, -3.0, 3.0),
                *hist,
                pp_speed_norm,
                pp_steer_norm,
                *curv_fixed,
                *curv_win,
                *curv_time,
            ],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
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
        return obs, diag

    def arc_position(self, line, i, x, y):
        p = line.points[i]
        for j, sign in ((line.next(i), 1.0), (line.previous(i), -1.0)):
            if j is None:
                continue
            q = line.points[j]
            seg_m = distance(p, q)
            if seg_m <= 1e-9:
                continue
            along_m = ((x - p.x_m) * (q.x_m - p.x_m) + (y - p.y_m) * (q.y_m - p.y_m)) / seg_m
            if along_m >= 0.0:
                return float(self.line_s[i] + sign * min(along_m, seg_m))
        return float(self.line_s[i])

    # Control & exploration

    def _step_ou_noise(self, dt: float) -> np.ndarray:
        dt = clamp(dt, 0.005, 0.25)
        taus = np.array([max(self.exploration_tau_speed_s, 1e-3), max(self.exploration_tau_steer_s, 1e-3)])
        decay = np.exp(-dt / taus)
        scale = np.sqrt(np.maximum(0.0, 1.0 - decay * decay))
        self.ou_noise = decay * self.ou_noise + scale * self.rng.normal(0.0, 1.0, 2)
        return self.ou_noise

    def _filter_exploration(
        self, obs: np.ndarray, u_pp: np.ndarray, policy: np.ndarray, noise: np.ndarray
    ) -> np.ndarray:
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

    def act(self, obs: np.ndarray, dt: float) -> np.ndarray:
        u_pp = obs[self.pp_cols].astype(np.float64)
        if self.alpha <= 0.0:
            # First warmup lap is clean PP; remaining warmup laps add mild noise (off after any warmup crash)
            in_warmup_pert = (
                self.training
                and (not self.warmup_done)
                and (1 <= self.completed_laps < self.warmup_laps)
                and (self.laps == self.completed_laps)
            )
            if in_warmup_pert and (self.warmup_noise_speed > 0.0 or self.warmup_noise_steer > 0.0):
                z = self._step_ou_noise(dt)
                pert = np.array([z[0] * self.warmup_noise_speed, z[1] * self.warmup_noise_steer], dtype=np.float64)
                return np.clip(u_pp + pert, -1.0, 1.0)
            return u_pp

        if self.tick % self.decision_ticks and self.held_policy is not None:
            return np.clip((1.0 - self.alpha) * u_pp + self.alpha * self.held_policy, -1.0, 1.0)

        policy = self.actor_act(obs[None])[0].astype(np.float64)
        if self.training:
            post_warmup = max(0, self.completed_laps - self.warmup_laps)
            decay_frac = min(1.0, post_warmup / max(self.exploration_decay_laps, 1.0))
            scale = 1.0 - (1.0 - self.exploration_min_scale) * decay_frac
            z = self._step_ou_noise(dt * self.decision_ticks)
            noise = np.array(
                [z[0] * self.exploration_sigma_speed * scale, z[1] * self.exploration_sigma_steer * scale],
                dtype=np.float64,
            )
            if self.explore_candidates > 1 and self.updates > 0:
                policy = self._filter_exploration(obs, u_pp, policy, noise)
            else:
                policy = np.clip(policy + noise, -1.0, 1.0)
        self.held_policy = policy
        return np.clip((1.0 - self.alpha) * u_pp + self.alpha * policy, -1.0, 1.0)

    def _hazard_score(self, diag: dict) -> float:
        cte_ex = max(0.0, abs(diag["cte"]) - self.cte_free_m)
        beta_ex = max(0.0, abs(diag["beta_deg"]) - self.beta_free_deg)
        yaw_ex = max(0.0, diag["r_excess_dps"] - self.yaw_free_dps)
        slip_ex = max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free)
        return float(
            0.5 * (cte_ex**2)
            + 0.02 * (beta_ex**2)
            + 0.002 * (yaw_ex**2)
            + 15.0 * (slip_ex**2)
        )

    def _safety_features(self, diag: dict, action: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        # 12 strictly speed-free physical & control features (no raw vx, no alpha)
        cte_abs = abs(diag["cte"])
        outward_v = max(0.0, math.copysign(1.0, diag["cte"]) * diag["cte_dot"]) if cte_abs > 0.05 else 0.0
        da = action - prev_action
        feat = np.array(
            [
                clamp(cte_abs, 0.0, 10.0),
                clamp(outward_v, 0.0, 15.0),
                clamp(abs(diag["heading_error"]), 0.0, math.pi),
                clamp(abs(diag["beta_deg"]), 0.0, 90.0),
                clamp(diag["r_excess_dps"], 0.0, 180.0),
                clamp(abs(diag["ay_mps2"]), 0.0, 30.0),
                clamp(abs(diag["rear_slip"]), 0.0, 2.0),
                clamp(max(0.0, -diag["rear_slip"]), 0.0, 2.0),
                clamp(abs(diag["steer_angle"]), 0.0, 1.5),
                clamp(abs(diag["steer_rate"]), 0.0, 10.0),
                clamp(abs(float(da[0])), 0.0, 2.0),
                clamp(abs(float(da[1])), 0.0, 2.0),
            ],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(feat)):
            feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
        return feat

    def predict_step_risk(self, safety_feat: np.ndarray) -> float:
        if not self.safety_ready:
            return 0.0
        x = np.asarray(safety_feat, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        z_vec = np.clip((x - self.safety_mu) / self.safety_sd, -10.0, 10.0)
        z = clamp(float(np.dot(z_vec, self.safety_w) + self.safety_b), -30.0, 30.0)
        return float(1.0 / (1.0 + math.exp(-z)))

    def _predict_risk_batch(self, feats: np.ndarray) -> np.ndarray:
        if not self.safety_ready or len(feats) == 0:
            return np.zeros(len(feats), dtype=np.float32)
        x = feats if np.all(np.isfinite(feats)) else np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        z_mat = np.clip((x - self.safety_mu) / self.safety_sd, np.float32(-10.0), np.float32(10.0))
        z = np.clip(z_mat @ self.safety_w + np.float32(self.safety_b), np.float32(-30.0), np.float32(30.0))
        return (np.float32(1.0) / (np.float32(1.0) + np.exp(-z))).astype(np.float32)

    def _refresh_buffer_risk(self) -> None:
        n = min(self.size, len(self.buf["rew"]))
        if n <= 0:
            return
        if not self.safety_ready:
            self.buf["risk"][:n] = 0.0
            return
        probs = self._predict_risk_batch(self.buf["safety_feat"][:n])
        self.buf["risk"][:n] = np.maximum(np.float32(0.0), probs - np.float32(self.safety_risk_threshold))

    def _fit_safety_model(self) -> None:
        cap = len(self.buf["rew"])
        n = min(self.size, cap)
        if n < 20:
            return
        if self.size <= cap:
            order = np.arange(n)
        else:
            start = self.size % cap
            order = np.concatenate([np.arange(start, cap), np.arange(0, start)])

        done_chron = self.buf["done"][order] > 0.5
        crash_pos = np.flatnonzero(done_chron)
        if len(crash_pos) == 0:
            self.safety_ready = False
            self._refresh_buffer_risk()
            return

        # Label ticks within safety_risk_horizon_ticks before each crash without crossing episode boundaries
        y_chron = np.zeros(n, dtype=np.float64)
        obs_buf = self.buf["obs"]
        next_obs_buf = self.buf["next_obs"]
        horizon = self.safety_risk_horizon_ticks
        for c in crash_pos:
            lo = max(0, int(c) - horizon + 1)
            if lo < c:
                prev_idx = order[lo:c]
                next_idx = order[lo + 1 : c + 1]
                broken = done_chron[lo:c] | (~np.all(obs_buf[next_idx] == next_obs_buf[prev_idx], axis=1))
                if np.any(broken):
                    lo = lo + int(np.flatnonzero(broken)[-1]) + 1
            y_chron[lo : c + 1] = 1.0

        pos_idx = np.flatnonzero(y_chron > 0.5)
        neg_idx = np.flatnonzero(y_chron <= 0.5)
        if len(pos_idx) < 5 or len(neg_idx) < 20:
            self.safety_ready = False
            self._refresh_buffer_risk()
            return

        # Deterministic uniform subsampling caps fit runtime well under 10 ms at any buffer size
        if len(pos_idx) > SAFETY_FIT_MAX_POS:
            pos_idx = pos_idx[np.linspace(0, len(pos_idx) - 1, SAFETY_FIT_MAX_POS, dtype=int)]
        if len(neg_idx) > SAFETY_FIT_MAX_NEG:
            neg_idx = neg_idx[np.linspace(0, len(neg_idx) - 1, SAFETY_FIT_MAX_NEG, dtype=int)]
        sel = np.concatenate([pos_idx, neg_idx])

        x_raw = self.buf["safety_feat"][order[sel]].astype(np.float64)
        y = y_chron[sel]
        if not np.all(np.isfinite(x_raw)):
            x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mu = np.mean(x_raw, axis=0)
        sd = np.std(x_raw, axis=0)
        sd = np.where(sd > 1e-4, sd, 1.0)
        x = np.clip((x_raw - mu) / sd, -10.0, 10.0)

        m = float(len(y))
        n_pos = float(len(pos_idx))
        n_neg = float(len(neg_idx))
        sw = np.where(y > 0.5, 0.5 * m / n_pos, 0.5 * m / n_neg)

        xa = np.column_stack([x, np.ones(len(x), dtype=np.float64)])
        reg = np.full(SAFETY_FEAT_DIM + 1, max(self.safety_risk_l2, 1e-4), dtype=np.float64)
        reg[-1] = 1e-6
        theta = np.zeros(SAFETY_FEAT_DIM + 1, dtype=np.float64)

        def _obj(th: np.ndarray) -> float:
            z_cur = np.clip(xa @ th, -30.0, 30.0)
            return float(np.sum(sw * (np.logaddexp(0.0, z_cur) - y * z_cur)) + 0.5 * np.sum(reg * th * th))

        cur_loss = _obj(theta)
        for _ in range(8):
            z_cur = np.clip(xa @ theta, -30.0, 30.0)
            p_cur = 1.0 / (1.0 + np.exp(-z_cur))
            grad = xa.T @ (sw * (p_cur - y)) + reg * theta
            v = sw * p_cur * (1.0 - p_cur)
            hess = (xa * v[:, None]).T @ xa + np.diag(reg)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            accepted = False
            for lr in (1.0, 0.5, 0.25, 0.125):
                cand = theta - lr * step
                cand_loss = _obj(cand)
                if math.isfinite(cand_loss) and cand_loss <= cur_loss + 1e-9:
                    theta = cand
                    cur_loss = cand_loss
                    accepted = True
                    break
            if not accepted or float(np.max(np.abs(step))) < 1e-4:
                break

        if not np.all(np.isfinite(theta)):
            return
        self.safety_mu = mu.astype(np.float32)
        self.safety_sd = sd.astype(np.float32)
        self.safety_w = theta[:SAFETY_FEAT_DIM].astype(np.float32)
        self.safety_b = float(theta[SAFETY_FEAT_DIM])
        self.safety_ready = True
        self._refresh_buffer_risk()

    def _safety_state_arrays(self) -> dict:
        return {
            "safety_mu": self.safety_mu,
            "safety_sd": self.safety_sd,
            "safety_w": self.safety_w,
        }

    def _load_safety_state(self, data) -> None:
        if "safety_ready" not in data:
            return
        self.safety_ready = bool(int(data["safety_ready"]))
        if "safety_mu" in data and len(data["safety_mu"]) == SAFETY_FEAT_DIM:
            self.safety_mu = np.asarray(data["safety_mu"], dtype=np.float32).copy()
        if "safety_sd" in data and len(data["safety_sd"]) == SAFETY_FEAT_DIM:
            self.safety_sd = np.asarray(data["safety_sd"], dtype=np.float32).copy()
        if "safety_w" in data and len(data["safety_w"]) == SAFETY_FEAT_DIM:
            self.safety_w = np.asarray(data["safety_w"], dtype=np.float32).copy()
        if "safety_b" in data:
            self.safety_b = float(data["safety_b"])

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
        r_cte = self.cte_base_weight * (cte_abs**2) + self.cte_barrier_weight * (cte_excess**2)
        outward_v = max(0.0, math.copysign(1.0, diag["cte"]) * diag["cte_dot"]) if cte_excess > 0.0 else 0.0
        r_outward = self.cte_outward_weight * cte_excess * outward_v
        r_slip = (
            self.beta_weight * max(0.0, abs(diag["beta_deg"]) - self.beta_free_deg) ** 2
            + self.yaw_excess_weight * max(0.0, diag["r_excess_dps"] - self.yaw_free_dps) ** 2
            + self.wheel_slip_weight * max(0.0, abs(diag["rear_slip"]) - self.wheel_slip_free) ** 2
        )
        da = action - prev_action
        r_smooth = self.action_smooth_weight * float(da[0] * da[0] + 2.0 * da[1] * da[1])
        return float(r_prog - r_cte - r_outward - r_slip - r_smooth)

    def _drain_pending_updates(self, t: float) -> None:
        k_run = min(self.pending_updates, self.max_updates_per_tick)
        for _ in range(k_run):
            self.update(warmup_only=self.pending_warmup_only)
        self.pending_updates -= k_run
        if self.pending_updates == 0:
            if self.pending_warmup_end:
                self.warmup_done = True
                self.actor_safe.copy_from(self.actor)
                self.has_safe = True
                self.pending_warmup_end = False
            self.pending_warmup_only = False
            if self.pending_next_alpha is not None:
                self.alpha = self.pending_next_alpha
                self.pending_next_alpha = None
            if self.pending_commit_actor:
                self.actor_act.copy_from(self.actor)
                self.pending_commit_actor = False
            if self.checkpoint_dir:
                self.save_learner()
                self.last_save_s = t

    def _handle_crash_detected(
        self,
        cause: str,
        obs: np.ndarray,
        diag: dict,
        s_m: float,
        dt: float,
        clock_reset: bool,
        duplicate_stamp: bool,
        inputs: ControllerInputs,
        is_loop: bool,
    ) -> None:
        self.last_crash_cause = cause
        if not self.training:
            return
        recorded_terminal = False
        if (
            self.prev is not None
            and not clock_reset
            and not duplicate_stamp
            and dt <= 0.25
            and self.decision is not None
        ):
            ds_m = s_m - self.prev[2]
            if is_loop and self.line_length_m > 0.0:
                if ds_m < -0.5 * self.line_length_m:
                    ds_m += self.line_length_m
                elif ds_m > 0.5 * self.line_length_m:
                    ds_m -= self.line_length_m
            max_disp = max(abs(inputs.vx_mps), 5.0) * dt * 3.0 + 1.0
            if abs(ds_m) <= max_disp:
                prev_action = self.prev[1]
                prev_prev_action = self.prev[4]
                reward = self._compute_reward(ds_m, dt, diag, prev_action, prev_prev_action)
                if math.isfinite(reward):
                    hazard = max(self._hazard_score(diag), 1.0)
                    safety_feat = self._safety_features(diag, prev_action, prev_prev_action)
                    self.decision_reward += reward
                    self.decision_hazard = max(self.decision_hazard, hazard)
                    self.decision_safety_feat = np.maximum(self.decision_safety_feat, safety_feat)
                    ticks_in_dec = (self.tick % self.decision_ticks) or self.decision_ticks
                    term_rew = (self.decision_reward / ticks_in_dec) - self.crash_penalty
                    self.store(*self.decision, term_rew, obs, self.decision_hazard, 1.0, self.decision_safety_feat)
                    self.lap_ticks += 1
                    self.lap_speed_sum += inputs.vx_mps
                    self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
                    recorded_terminal = True
        if not recorded_terminal and self.size > self.lap_start:
            last_mono = self.size - 1
            last_i = last_mono % len(self.buf["rew"])
            self.buf["done"][last_i] = 1.0
            self.buf["rew"][last_i] -= self.crash_penalty
            self.critical_ends.append(last_mono)
        if self.size > self.lap_start:
            self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)

    def step(self, inputs: ControllerInputs) -> ControllerOutput:
        if self.crash_detector.cause is not None:
            return ControllerOutput(
                speed_setpoint_mps=0.0, steering_rad=0.0, electrical_brake=1.0, mechanical_brake=True
            )
        if not (
            math.isfinite(inputs.time_s)
            and math.isfinite(inputs.x_m)
            and math.isfinite(inputs.y_m)
            and math.isfinite(inputs.yaw_rad)
            and math.isfinite(inputs.vx_mps)
        ):
            return ControllerOutput()

        pp_out = self.pp.step(inputs)
        line = self.pp.line
        if line is None:
            return pp_out
        if self._cached_line is not line:
            self._init_line_cache(line)

        s_m = self.arc_position(line, self.pp.line_index, inputs.x_m, inputs.y_m)
        obs, diag = self.observe(inputs, pp_out, s_m)
        t = inputs.time_s
        if self.lap_start_s is None:
            self.lap_start_s = t
            self.last_save_s = t
            self.last_refresh_s = t

        dt = (t - self.prev[3]) if self.prev is not None else DEFAULT_DT_S
        clock_reset = self.prev is not None and t < self.prev[3] - 1e-4
        duplicate_stamp = self.prev is not None and abs(t - self.prev[3]) <= 1e-4

        cause = self.crash_detector.update(t, diag["cte"], diag["heading_error"], inputs.vx_mps)
        if cause is not None:
            self._handle_crash_detected(
                cause, obs, diag, s_m, dt, clock_reset, duplicate_stamp, inputs, line.is_loop
            )
            return ControllerOutput(
                speed_setpoint_mps=0.0, steering_rad=0.0, electrical_brake=1.0, mechanical_brake=True
            )

        if clock_reset:
            # Backwards clock jump (e.g. wall clock -> sim/odom clock): re-anchor timing cleanly
            self.decision = None
            self.decision_reward = 0.0
            self.decision_hazard = 0.0
            self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
            self.held_policy = None
            self.lap_start_s = t
            self.last_save_s = t
            self.last_refresh_s = t
            dt = DEFAULT_DT_S
        elif self.prev is not None and t > self.prev[3] + 1e-4:
            if dt > 0.25:
                # Sensor gap or pause: drop cross-gap transition to avoid reward/progress distortion
                self.decision = None
                self.decision_reward = 0.0
                self.decision_hazard = 0.0
                self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
            else:
                ds_m = s_m - self.prev[2]
                if line.is_loop and self.line_length_m > 0.0:
                    if ds_m < -0.5 * self.line_length_m:
                        ds_m += self.line_length_m
                    elif ds_m > 0.5 * self.line_length_m:
                        ds_m -= self.line_length_m
                max_disp = max(abs(inputs.vx_mps), 5.0) * dt * 3.0 + 1.0
                if abs(ds_m) > max_disp:
                    # Relocalization / GPS jump: skip transition and do not corrupt lap progress
                    self.decision = None
                    self.decision_reward = 0.0
                    self.decision_hazard = 0.0
                    self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
                else:
                    self.lap_progress_m += ds_m
                    prev_action = self.prev[1]
                    prev_prev_action = self.prev[4]
                    reward = self._compute_reward(ds_m, dt, diag, prev_action, prev_prev_action)
                    hazard = self._hazard_score(diag)
                    safety_feat = self._safety_features(diag, prev_action, prev_prev_action)
                    if self.training and math.isfinite(reward):
                        self.decision_reward += reward
                        self.decision_hazard = max(self.decision_hazard, hazard)
                        self.decision_safety_feat = np.maximum(self.decision_safety_feat, safety_feat)
                        if self.tick % self.decision_ticks == 0 and self.decision is not None:
                            mean_rew = self.decision_reward / self.decision_ticks
                            self.store(
                                *self.decision,
                                mean_rew,
                                obs,
                                self.decision_hazard,
                                0.0,
                                self.decision_safety_feat,
                            )
                            self.decision_reward = 0.0
                            self.decision_hazard = 0.0
                            self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
                        self.lap_ticks += 1
                        if hazard > 0.05:
                            self.lap_hazard_ticks += 1
                        if self.safety_ready and self.predict_step_risk(safety_feat) >= self.safety_warn_risk_prob:
                            self.lap_high_risk_ticks += 1
                        self.lap_speed_sum += inputs.vx_mps
                        self.lap_max_cte = max(self.lap_max_cte, abs(diag["cte"]))
                        if self.pending_updates > 0:
                            self._drain_pending_updates(t)
                        elif self.lap_ticks % self.update_every_ticks == 0:
                            self.update(warmup_only=self.pending_warmup_only)
                        if self.policy_refresh_s and t - self.last_refresh_s >= self.policy_refresh_s:
                            self.actor_act.copy_from(self.actor)
                            self.last_refresh_s = t
                        if line.is_loop and self.line_length_m > 0.0 and self.lap_progress_m >= self.line_length_m:
                            self.end_lap(completed=True, lap_time_s=t - self.lap_start_s)
                            self.lap_progress_m -= self.line_length_m
                            self.lap_start_s = t
                            self.last_save_s = t
                        elif self.checkpoint_dir and t - self.last_save_s >= self.save_period_s:
                            self.save_learner()
                            self.last_save_s = t

        if duplicate_stamp:
            # Stale/duplicate odom stamp: hold previous action without stepping exploration noise
            action = self.prev[1]
        else:
            action = self.act(obs, dt)
        speed_mps = (action[0] + 1.0) * 0.5 * self.max_speed_mps
        steering_rad = action[1] * self.max_steering_rad

        if self.prev is None or clock_reset or t > self.prev[3] + 1e-4:
            prev_act_for_smooth = self.prev[1] if (self.prev is not None and not clock_reset) else action
            self.prev = (obs, action, s_m, t, prev_act_for_smooth)
            if self.tick % self.decision_ticks == 0:
                self.decision = (obs, action)
                self.decision_reward = 0.0
                self.decision_hazard = 0.0
                self.decision_safety_feat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
            self.tick += 1
            self.commands.append((float(action[0]), float(action[1])))
        return ControllerOutput(speed_setpoint_mps=float(speed_mps), steering_rad=float(steering_rad), plan=pp_out.plan)

    # Learning

    def store(self, obs, action, reward, next_obs, hazard, done, safety_feat=None):
        cap = len(self.buf["rew"])
        mono = self.size
        i = mono % cap
        if safety_feat is None:
            sfeat = np.zeros(SAFETY_FEAT_DIM, dtype=np.float32)
        else:
            sfeat = np.asarray(safety_feat, dtype=np.float32)
        excess_risk = (
            max(0.0, self.predict_step_risk(sfeat) - self.safety_risk_threshold) if self.safety_ready else 0.0
        )
        self.buf["obs"][i] = obs
        self.buf["act"][i] = action
        self.buf["rew"][i] = reward
        self.buf["next_obs"][i] = next_obs
        self.buf["hazard"][i] = hazard
        self.buf["done"][i] = done
        self.buf["safety_feat"][i] = sfeat
        self.buf["risk"][i] = excess_risk
        if done > 0.5 or hazard > 0.05:
            self.critical_ends.append(mono)
            if len(self.critical_ends) > 40000:
                self.critical_ends = self.critical_ends[-20000:]
        self.size += 1
        if self.open_stream is not None:
            rec = np.empty(self.record_floats, dtype=np.float32)
            d = self.obs_dim
            rec[:d] = obs
            rec[d : d + 2] = action
            rec[d + 2] = reward
            rec[d + 3 : 2 * d + 3] = next_obs
            rec[2 * d + 3] = hazard
            rec[2 * d + 4] = done
            rec[2 * d + 5 : 2 * d + 5 + SAFETY_FEAT_DIM] = sfeat
            self.open_stream.write(rec.tobytes())
            self.open_stream.flush()

    def _sample_batch_indices(
        self, n: int, focus_end: int | None = None, focus_start: int = 0
    ) -> np.ndarray:
        cap = len(self.buf["rew"])
        b = self.batch_size
        idx = self.rng.integers(0, n, b)
        pos = 0
        min_valid = max(0, self.size - cap)

        # Crash consolidation: focus a slice strictly inside the tail of the crashed episode
        if focus_end is not None and n > 0:
            lo = max(min_valid, focus_start, focus_end - self.critical_replay_ticks + 1)
            hi = min(self.size - 1, focus_end)
            if hi >= lo:
                k_foc = min(int(self.crash_focus_fraction * b), b)
                mono_idx = self.rng.integers(lo, hi + 1, k_foc)
                idx[pos : pos + k_foc] = mono_idx % cap
                pos += k_foc

        # Critical transitions: pre-crash and near-miss stability-precursor windows
        if self.critical_ends and self.critical_ends[0] < min_valid:
            self.critical_ends = [e for e in self.critical_ends if e >= min_valid]
        k_crit = min(int(self.critical_replay_fraction * b), b - pos) if self.critical_ends else 0
        if k_crit > 0:
            ends = self.rng.choice(self.critical_ends, k_crit)
            offsets = self.rng.integers(0, min(self.critical_replay_ticks, max(n, 1)), k_crit)
            mono_idx = np.maximum(min_valid, ends - offsets)
            idx[pos : pos + k_crit] = mono_idx % cap
            pos += k_crit

        # Recent window: emphasizes the current speed and authority regime
        k_rec = min(int(self.recent_replay_fraction * b), b - pos)
        if k_rec > 0 and n > 0:
            win = min(self.recent_replay_ticks, n)
            offsets = self.rng.integers(1, win + 1, k_rec)
            idx[pos : pos + k_rec] = (self.size - offsets) % cap
            pos += k_rec
        return idx

    def n_step_returns(self, idx: np.ndarray, key: str = "rew", gamma: float | None = None, n_step: int | None = None):
        b, cap = self.buf, len(self.buf["rew"])
        g = self.gamma if gamma is None else gamma
        steps = self.n_step if n_step is None else n_step
        stored_after = (self.size - 1 - idx) % cap
        last = idx.copy()
        use_risk = key == "rew" and self.safety_risk_weight > 0.0 and self.safety_ready
        risk_w = self.safety_risk_weight
        step_val = b[key][idx].astype(np.float64)
        if use_risk:
            step_val = step_val - risk_w * b["risk"][idx].astype(np.float64)
        ret = step_val
        discount = np.full(len(idx), g, dtype=np.float64)
        alive = b["done"][idx] == 0
        for k in range(1, steps):
            j = (idx + k) % cap
            alive &= (stored_after >= k) & np.all(b["obs"][j] == b["next_obs"][last], axis=1)
            val_j = b[key][j].astype(np.float64)
            if use_risk:
                val_j = val_j - risk_w * b["risk"][j].astype(np.float64)
            ret += np.where(alive, discount * val_j, 0.0)
            discount = np.where(alive, discount * g, discount)
            last = np.where(alive, j, last)
            alive &= b["done"][j] == 0
        return (
            ret[:, None].astype(np.float32),
            b["next_obs"][last],
            b["done"][last, None],
            discount[:, None].astype(np.float32),
        )

    def _target_critic_in(self, next_obs: np.ndarray, a_cur: np.float32) -> np.ndarray:
        noise = np.clip(
            self.rng.normal(0.0, self.target_noise, (len(next_obs), 2)),
            -self.target_noise_clip,
            self.target_noise_clip,
        ).astype(np.float32)
        next_pi = np.clip(self.actor_target(next_obs) + noise, -1.0, 1.0)
        next_pp = next_obs[:, self.pp_cols]
        next_act = (np.float32(1.0) - a_cur) * next_pp + a_cur * next_pi
        return np.concatenate([next_obs, next_act], axis=1)

    def update(
        self,
        critic_only: bool = False,
        focus_end: int | None = None,
        focus_start: int = 0,
        warmup_only: bool = False,
    ):
        n = min(self.size, len(self.buf["rew"]))
        if n < self.batch_size:
            return
        idx = self._sample_batch_indices(n, focus_end=focus_end, focus_start=focus_start)
        obs = self.buf["obs"][idx]
        act = self.buf["act"][idx]
        rew, next_obs, done, discount = self.n_step_returns(idx)
        a_cur = np.float32(self.alpha)

        # Target action at current authority (dynamics-invariant critic transfers all past laps)
        next_in = self._target_critic_in(next_obs, a_cur)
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
            # Huber gradient prevents crash TD spikes from destabilizing critic weights
            grad_q = np.where(np.abs(err) <= hdelta, err, hdelta * np.sign(err)) / bsz
            grads, _ = critic.backward(cache, grad_q)
            critic.apply(grads)

        self.updates += 1
        self.critic_loss_n += 1
        if critic_only:
            for target, critic in zip(self.critic_targets, self.critics, strict=True):
                target.soft_update(critic, self.tau)
            return
        if self.updates % self.policy_delay:
            return

        # Actor update: decaying PP imitation + temporal smoothness + trust region + pessimistic LCB Q
        policy, actor_cache = self.actor.forward(obs)
        pp_act = obs[:, self.pp_cols]
        in_warmup = warmup_only or (not self.warmup_done)
        w_im_f = self.imitation_weight if in_warmup else (1.0 - self.alpha) * self.imitation_weight
        w_im = np.float32(w_im_f)
        diff_pp = policy - pp_act
        grad_pi = (np.float32(2.0) * w_im / bsz) * diff_pp
        loss = float(w_im * np.mean(np.sum(diff_pp * diff_pp, axis=1)))

        if self.smoothness_weight > 0.0:
            same = np.float32(1.0) - self.buf["done"][idx, None]
            diff_t = same * (policy - self.actor(self.buf["next_obs"][idx]))
            w_sm = np.float32(self.smoothness_weight)
            grad_pi = grad_pi + (np.float32(2.0) * w_sm / bsz) * diff_t
            loss += float(w_sm * np.mean(np.sum(diff_t * diff_t, axis=1)))

        if not in_warmup and self.alpha > 0.0:
            # Trust-region anchor and step-size radius prevent one-lap OOD speed/steer jumps
            allow_rl = True
            if self.trust_region_weight > 0.0 or self.tr_max_l2 > 0.0:
                ref_pi = self.actor_act(obs)
                diff_tr = policy - ref_pi
                tr_l2 = float(np.mean(np.sum(diff_tr * diff_tr, axis=1)))
                if self.tr_max_l2 > 0.0 and tr_l2 > self.tr_max_l2:
                    allow_rl = False
                if self.trust_region_weight > 0.0:
                    w_tr = np.float32(self.trust_region_weight)
                    grad_pi = grad_pi + (np.float32(2.0) * w_tr / bsz) * diff_tr
                    loss += float(w_tr * tr_l2)

            if allow_rl:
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
                q_std = np.sqrt(np.mean((q_stack - q_mean) ** 2, axis=0) + np.float32(1e-6))
                q_lcb = q_mean - np.float32(self.actor_lcb_beta) * q_std
                q_scale = np.float32(max(float(np.mean(np.abs(q_mean))), 1.0))
                w_rl = np.float32(self.rl_weight)
                loss -= float(w_rl * np.mean(q_lcb) / q_scale)
                self.q_std_sum += float(np.mean(q_std))
                self.q_std_n += 1

                k_inv = np.float32(1.0 / self.num_critics)
                beta_a = np.float32(self.actor_lcb_beta)
                dq_da = np.zeros_like(policy)
                for k, critic in enumerate(self.critics):
                    # Analytical gradient of -rl_weight * (mean(Q) - beta * std(Q)) / q_scale w.r.t. Q_k
                    dq_k = -w_rl * (k_inv - beta_a * (q_stack[k] - q_mean) * k_inv / q_std) / (q_scale * bsz)
                    _, dq_din = critic.backward(caches[k], dq_k)
                    dq_da += dq_din[:, -2:]
                grad_pi = grad_pi + a_cur * dq_da

        self.actor_loss_sum += loss
        self.actor_loss_n += 1
        grads, _ = self.actor.backward(actor_cache, grad_pi)
        self.actor.apply(grads)
        self.actor_target.soft_update(self.actor, self.tau)
        for target, critic in zip(self.critic_targets, self.critics, strict=True):
            target.soft_update(critic, self.tau)

    def end_lap(self, completed: bool, lap_time_s: float, synchronous_updates: bool = False):
        self.laps += 1
        alpha_driven = self.alpha
        was_safety_ready = self.safety_ready

        # Refit step-level online safety risk model BEFORE consolidation updates so replay risks are stationary
        if self.training:
            self._fit_safety_model()

        if completed:
            self.completed_laps += 1
            hazard_pct = self.lap_hazard_ticks / max(self.lap_ticks, 1)
            high_risk_pct = self.lap_high_risk_ticks / max(self.lap_ticks, 1)
            mean_q_std = (self.q_std_sum / self.q_std_n) if self.q_std_n > 0 else 0.0
            risk_warning = (
                was_safety_ready
                and self.safety_warn_alpha_step_ratio > 0.0
                and high_risk_pct > self.safety_warn_high_risk_pct
            )
            is_clean = (
                not risk_warning
                and self.lap_max_cte <= self.alpha_hold_cte_m
                and hazard_pct <= self.alpha_hold_hazard_pct
                and (self.alpha_hold_q_std <= 0.0 or self.q_std_n == 0 or mean_q_std <= self.alpha_hold_q_std)
            )
            if alpha_driven > 0.0 and is_clean:
                # Record clean post-warmup driving policy for rollback and best verified snapshot export
                self.actor_safe.copy_from(self.actor_act)
                self.has_safe = True
                if not self.has_verified or self.crashed_since_verified or alpha_driven >= self.verified_alpha - 1e-6:
                    self.actor_verified.copy_from(self.actor_act)
                    self.verified_alpha = alpha_driven
                    self.has_verified = True
                    self.crashed_since_verified = False

            is_warmup_end = (not self.warmup_done) and (self.completed_laps >= self.warmup_laps)
            if is_warmup_end:
                next_alpha = min(self.alpha + self.alpha_step, 1.0)
            elif self.warmup_done:
                if risk_warning and alpha_driven > 0.0:
                    next_alpha = max(
                        self.alpha - self.safety_warn_alpha_step_ratio * self.alpha_step,
                        self.alpha_step,
                    )
                elif alpha_driven <= 0.0 or is_clean:
                    next_alpha = min(self.alpha + self.alpha_step, 1.0)
                else:
                    next_alpha = self.alpha
            else:
                next_alpha = self.alpha

            extra = self.warmup_pretrain_updates if is_warmup_end else self.lap_end_updates
            if synchronous_updates or extra <= 0:
                for _ in range(extra):
                    self.update(warmup_only=is_warmup_end)
                if is_warmup_end:
                    self.warmup_done = True
                    self.actor_safe.copy_from(self.actor)
                    self.has_safe = True
                self.alpha = next_alpha
                self.actor_act.copy_from(self.actor)
                self.pending_updates = 0
                self.pending_commit_actor = False
                self.pending_warmup_only = False
                self.pending_warmup_end = False
                self.pending_next_alpha = None
            else:
                # Drain lap-end updates across ticks without blocking, deferring alpha and actor_act commit
                self.pending_updates += extra
                self.pending_commit_actor = True
                self.pending_next_alpha = next_alpha
                if is_warmup_end:
                    self.pending_warmup_only = True
                    self.pending_warmup_end = True
        else:
            # Cancel any in-flight lap-end consolidation
            self.pending_updates = 0
            self.pending_commit_actor = False
            self.pending_warmup_only = False
            self.pending_warmup_end = False
            self.pending_next_alpha = None

            # Drop authority BEFORE crash consolidation so TD targets and blend gradients match post-backoff alpha
            if self.warmup_done:
                self.alpha = max(self.alpha - self.failure_step_ratio * self.alpha_step, 0.0)
            self.crashed_since_verified = True

            # Roll back learner, target, and trust-region anchor to last known safe policy
            if self.has_safe:
                self.actor.copy_from(self.actor_safe)
                self.actor_act.copy_from(self.actor_safe)
                self.actor_target.copy_from(self.actor_safe)
            else:
                self.actor.soft_update(self.actor_act, 0.5)

            extra = self.lap_end_updates
            if extra > 0:
                focus_start = self.lap_start
                focus_end = (self.size - 1) if self.size > self.lap_start else None
                if synchronous_updates:
                    k_crit = int(extra * self.crash_critic_warmup_frac)
                    for _ in range(k_crit):
                        self.update(critic_only=True, focus_end=focus_end, focus_start=focus_start)
                    for _ in range(extra - k_crit):
                        self.update(focus_end=focus_end, focus_start=focus_start)
                    if self.crash_commit_actor:
                        self.actor_act.copy_from(self.actor)
                else:
                    self.pending_updates = extra
                    self.pending_commit_actor = self.crash_commit_actor

        if self.checkpoint_dir:
            mean_speed = self.lap_speed_sum / max(self.lap_ticks, 1)
            self.log_lap(completed, lap_time_s, alpha_driven, mean_speed, self.lap_max_cte)
            self.save_lap_buffer()
        self.lap_start = self.size
        self.lap_speed_sum = 0.0
        self.lap_ticks = 0
        self.lap_hazard_ticks = 0
        self.lap_high_risk_ticks = 0
        self.lap_max_cte = 0.0
        self.critic_loss_sum = self.critic_loss_n = 0.0
        self.actor_loss_sum = self.actor_loss_n = 0.0
        self.q_std_sum = self.q_std_n = 0.0
        if self.checkpoint_dir:
            self.save_learner()
            if self.laps % self.snapshot_every_laps == 0:
                snap_net = self.actor_verified if self.has_verified else self.actor_act
                snap_alpha = self.verified_alpha if self.has_verified else (alpha_driven if completed else self.alpha)
                snap = {f"actor.p{i}": p for i, p in enumerate(snap_net.params)}
                snap.update(self._safety_state_arrays())
                path = os.path.join(self.checkpoint_dir, "snapshots", f"lap_{self.laps:04d}.npz")
                self.write_npz(
                    path,
                    snap,
                    alpha=snap_alpha,
                    safety_ready=int(self.safety_ready),
                    safety_b=self.safety_b,
                )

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
        if self.open_stream is not None:
            self.open_stream.close()
        self.open_stream = open(self._open_path(), "ab")

    def _reset_transition_stream(self):
        if self.open_stream is not None:
            self.open_stream.close()
            self.open_stream = None
        if self.checkpoint_dir:
            self.open_stream = open(self._open_path(), "wb")

    def log_lap(self, completed, lap_time_s, alpha, mean_speed, max_cte):
        path = os.path.join(self.checkpoint_dir, "laps.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(LAP_FIELDS)
            outcome = "completed" if completed else "failed"
            critic_loss = self.critic_loss_sum / self.critic_loss_n if self.critic_loss_n else float("nan")
            actor_loss = self.actor_loss_sum / self.actor_loss_n if self.actor_loss_n else float("nan")
            q_std = self.q_std_sum / self.q_std_n if self.q_std_n else float("nan")
            writer.writerow(
                [
                    self.laps,
                    outcome,
                    round(lap_time_s, 3),
                    round(alpha, 4),
                    round(mean_speed, 3),
                    self.updates,
                    round(critic_loss, 5),
                    round(actor_loss, 5),
                    round(max_cte, 3),
                    round(q_std, 4),
                ]
            )

    def buffer_slice(self, start, stop):
        idx = np.arange(start, stop) % len(self.buf["rew"])
        return {k: v[idx] for k, v in self.buf.items()}

    def save_lap_buffer(self):
        self.write_npz(
            os.path.join(self.checkpoint_dir, f"buffer_{self.laps:04d}.npz"),
            self.buffer_slice(self.lap_start, self.size),
        )
        self._reset_transition_stream()

    def nets(self):
        # Non-optimized networks serialize weights only to keep checkpoints small and fast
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
        arrays = {}
        for name, net, weights_only in self.nets():
            arrays.update(net.state(name, weights_only=weights_only))
        arrays.update(self._safety_state_arrays())
        path = os.path.join(self.checkpoint_dir, "learner.npz")
        self.write_npz(
            path,
            arrays,
            alpha=self.alpha,
            verified_alpha=self.verified_alpha,
            has_safe=int(self.has_safe),
            has_verified=int(self.has_verified),
            crashed_since_verified=int(self.crashed_since_verified),
            safety_ready=int(self.safety_ready),
            safety_b=self.safety_b,
            laps=self.laps,
            completed_laps=self.completed_laps,
            warmup_done=int(self.warmup_done),
            updates=self.updates,
        )

    def save(self):
        self.save_learner()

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
        d = self.obs_dim
        return {
            "obs": mat[:, :d].copy(),
            "act": mat[:, d : d + 2].copy(),
            "rew": mat[:, d + 2].copy(),
            "next_obs": mat[:, d + 3 : 2 * d + 3].copy(),
            "hazard": mat[:, 2 * d + 3].copy(),
            "done": mat[:, 2 * d + 4].copy(),
            "safety_feat": mat[:, 2 * d + 5 : 2 * d + 5 + SAFETY_FEAT_DIM].copy(),
        }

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
        self.completed_laps = int(data["completed_laps"]) if "completed_laps" in data else self.laps
        self.warmup_done = (
            bool(int(data["warmup_done"])) if "warmup_done" in data else (self.completed_laps >= self.warmup_laps)
        )
        self.updates = int(data["updates"])
        if "verified_alpha" in data:
            self.verified_alpha = float(data["verified_alpha"])
        if "has_safe" in data:
            self.has_safe = bool(int(data["has_safe"]))
        if "has_verified" in data:
            self.has_verified = bool(int(data["has_verified"]))
        if "crashed_since_verified" in data:
            self.crashed_since_verified = bool(int(data["crashed_since_verified"]))
        self._load_safety_state(data)
        for path in sorted(glob.glob(os.path.join(self.checkpoint_dir, "buffer_[0-9]*.npz"))):
            self.append_buffer(np.load(path))
        self._refresh_buffer_risk()
        self.lap_start = self.size
        # Advance deterministic RNG stream on reload so restarted episodes never replay identical noise/batches
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.laps, self.updates]))

        open_path = self._open_path()
        clean_end = os.path.join(self.checkpoint_dir, "episode_ended_ok")
        if os.path.exists(clean_end):
            os.remove(clean_end)
            if os.path.exists(open_path):
                os.remove(open_path)
        else:
            lap = self._read_open_transitions()
            # Only treat an unfinished episode as a crash if driving transitions were actually recorded
            if lap is not None and len(lap["rew"]) > 0:
                lap["done"][-1] = 1.0
                lap["rew"][-1] -= self.crash_penalty
                self.append_buffer(lap)
                self.lap_ticks = len(lap["rew"])
                self.lap_speed_sum = 10.0 * float(np.sum(lap["obs"][:, 0]))
                self.lap_max_cte = float(3.0 * np.max(np.abs(lap["obs"][:, 7])))
                self.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
                self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.laps, self.updates]))

    def append_buffer(self, data):
        n = len(data["rew"])
        if n <= 0:
            return
        cap = len(self.buf["rew"])
        mono = np.arange(self.size, self.size + n)
        idx = mono % cap
        for k in self.buf:
            if k in data:
                self.buf[k][idx] = data[k]
            else:
                self.buf[k][idx] = 0.0
        hazard = data["hazard"] if "hazard" in data else np.zeros(n, dtype=np.float32)
        crit_mask = (data["done"] > 0.5) | (hazard > 0.05)
        self.critical_ends.extend(mono[crit_mask].tolist())
        if len(self.critical_ends) > 40000:
            self.critical_ends = self.critical_ends[-20000:]
        self.size += n
