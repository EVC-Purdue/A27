"""Tests for the RL controller: gradients, the alpha schedule, the risk model, crash handling and driving.

https://github.com/EVC-Purdue/A27/issues/36
"""

import csv
import math
import os
import time

import numpy as np
import pytest
from test_pure_pursuit import oval

from autonomous_kart.nodes.pathfinder.controllers.base import ControllerInputs, LinePoint
from autonomous_kart.nodes.pathfinder.controllers.crash_detector import CrashDetector
from autonomous_kart.nodes.pathfinder.controllers.path import Path
from autonomous_kart.nodes.pathfinder.controllers.pure_pursuit import PurePursuitController
from autonomous_kart.nodes.pathfinder.controllers.rl import RlController
from autonomous_kart.nodes.pathfinder.controllers.rl_net import Mlp

DT_S = 0.02
WHEELBASE_M = 1.05


@pytest.fixture
def params(pathfinder_params):
    small = {
        "hidden_units": 32,
        "critic_hidden_units": 32,
        "num_critics": 3,
        "batch_size": 32,
        "warmup_laps": 1,
        "laps_to_full_authority": 4,
        "failure_step_ratio": 2.0,
        "lap_end_updates": 10,
        "warmup_pretrain_updates": 20,
        "snapshot_every_laps": 1,
        "warmup_noise_speed": 0.0,
        "warmup_noise_steer": 0.0,
    }
    return {**pathfinder_params["rl"], **small, "pure_pursuit": pathfinder_params["pure_pursuit"]}


def drive(controller, line, seconds, t0=0.0):
    x, y, yaw = line[0].x_m, line[0].y_m, Path(line).heading(0)
    v = 0.0
    commands = []
    for k in range(int(seconds / DT_S)):
        inputs = ControllerInputs(t0 + k * DT_S, x, y, yaw, v, 0.0, 0.0, v, 0.0, 0.0, line)
        out = controller.step(inputs)
        commands.append((out.speed_setpoint_mps, out.steering_rad))
        v += (out.speed_setpoint_mps - v) * DT_S / 0.3
        x += v * math.cos(yaw) * DT_S
        y += v * math.sin(yaw) * DT_S
        yaw += v / WHEELBASE_M * math.tan(out.steering_rad) * DT_S
    return commands


@pytest.mark.parametrize("layer_norm", [True, False])
@pytest.mark.parametrize("tanh_out", [True, False])
def test_mlp_gradients_match_finite_differences(layer_norm, tanh_out, params):
    rng = np.random.default_rng(7)
    net = Mlp([6, 8, 8, 2], rng, {**params, "layer_norm": layer_norm}, tanh_out=tanh_out)
    net.params = [p.astype(np.float64) for p in net.params]
    x = rng.normal(size=(4, 6))
    w_loss = rng.normal(size=(4, 2))
    _, cache = net.forward(x.astype(np.float32))
    grads, gx = net.backward(cache, w_loss.astype(np.float32))

    eps = 1e-3
    num_gx = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp, xm = x.copy(), x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            lp = float(np.sum(net(xp.astype(np.float32)) * w_loss))
            lm = float(np.sum(net(xm.astype(np.float32)) * w_loss))
            num_gx[i, j] = (lp - lm) / (2 * eps)
    assert np.allclose(gx, num_gx, atol=5e-3, rtol=5e-2)

    for p, g in zip(net.params, grads, strict=True):
        flat = p.ravel()
        g_flat = g.ravel()
        for idx in range(min(4, len(flat))):
            orig = flat[idx]
            flat[idx] = orig + eps
            lp = float(np.sum(net(x.astype(np.float32)) * w_loss))
            flat[idx] = orig - eps
            lm = float(np.sum(net(x.astype(np.float32)) * w_loss))
            flat[idx] = orig
            num_g = (lp - lm) / (2 * eps)
            assert abs(g_flat[idx] - num_g) < 5e-3 + 5e-2 * abs(num_g)


def test_zero_authority_drives_pure_pursuit(params):
    line = oval()
    rl = drive(RlController(params), line, 3.0)
    pp = drive(PurePursuitController(params["pure_pursuit"]), line, 3.0)
    assert np.allclose(rl, pp, atol=1e-4)


def test_gradual_quality_gated_authority_schedule_and_non_decaying_crash_backoff(params):
    rl = RlController(
        {
            **params,
            "warmup_laps": 2,
            "laps_to_full_authority": 10,
            "failure_step_ratio": 3.0,
            "alpha_hold_cte_m": 1.5,
            "lap_end_updates": 0,
            "warmup_pretrain_updates": 0,
        }
    )
    # Failed lap during warmup must NOT advance completed_laps or end warmup
    rl.lap_ticks = 100
    rl.lap_max_cte = 2.5
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.completed_laps == 0 and rl.warmup_done is False and rl.alpha == 0.0

    # Complete 2 warmup laps -> warmup ends and alpha steps to 0.1
    for _ in range(2):
        rl.lap_ticks = 100
        rl.lap_max_cte = 0.5
        rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.completed_laps == 2 and rl.warmup_done is True and rl.alpha == pytest.approx(0.1)

    # Sloppy completed lap (max_cte > alpha_hold_cte_m) holds alpha instead of advancing
    rl.lap_ticks = 100
    rl.lap_max_cte = 2.1
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.1)

    # Clean completed laps ramp alpha gradually (+0.1 each)
    for expected in (0.2, 0.3, 0.4, 0.5):
        rl.lap_ticks = 100
        rl.lap_max_cte = 1.1
        rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
        assert rl.alpha == pytest.approx(expected)

    # Crash drops alpha by failure_step_ratio * alpha_step = 0.3 (0.5 -> 0.2)
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.2)

    # Even late in training (lap 80+), crash backoff does NOT decay away
    rl.laps = 80
    rl.completed_laps = 75
    rl.alpha = 1.0
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.7)


def test_uncapped_full_range_steering_and_braking_reachability(params):
    rl = RlController({**params, "max_speed_mps": 20.0, "explore_candidates": 1})
    rl.training = False
    rl.alpha = 1.0
    obs = np.zeros(rl.obs_dim, dtype=np.float32)

    # Pure pursuit commands hard left (+1.0) and high speed (+0.8); RL must still reach full right (-1.0) and full stop
    obs[rl.pp_cols[0]] = 0.8
    obs[rl.pp_cols[1]] = 1.0
    for p in rl.actor_act.params:
        p[...] = 0.0
    rl.actor_act.params[-1][:] = np.array([-6.0, -6.0], dtype=np.float32)
    act_brake_right = rl.act(obs, DT_S)
    assert act_brake_right[0] < -0.99
    assert act_brake_right[1] < -0.99
    assert abs(act_brake_right[1] * rl.max_steering_rad - (-rl.max_steering_rad)) < 1e-3

    # Pure pursuit commands hard right (-1.0) and stop (-1.0); RL must still reach full left (+1.0) and full speed
    obs[rl.pp_cols[0]] = -1.0
    obs[rl.pp_cols[1]] = -1.0
    rl.actor_act.params[-1][:] = np.array([6.0, 6.0], dtype=np.float32)
    act_accel_left = rl.act(obs, DT_S)
    assert act_accel_left[0] > 0.99
    assert act_accel_left[1] > 0.99
    assert abs(act_accel_left[1] * rl.max_steering_rad - rl.max_steering_rad) < 1e-3


def test_zero_loss_crash_recovery(params, tmp_path):
    rl = RlController({**params, "checkpoint_dir": str(tmp_path), "save_period_s": 100.0})
    drive(rl, oval(), 30.0)  # completes lap 1 and drives into lap 2 without hitting save_period_s
    assert rl.laps >= 1
    in_open = rl.size - rl.lap_start
    assert in_open > 100
    rl.close()

    # Restart without episode_ended_ok: every single tick of the crashed lap must be recovered
    rl2 = RlController({**params, "checkpoint_dir": str(tmp_path), "save_period_s": 100.0})
    assert rl2.laps == rl.laps + 1
    assert rl2.size == rl.size
    assert rl2.buf["done"][rl2.size - 1] == 1.0
    assert (rl2.size - 1) in rl2.critical_ends
    with open(tmp_path / "laps.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["outcome"] == "failed"
    rl2.close()


def test_clean_episode_end_drops_unfinished_lap(params, tmp_path):
    rl = RlController({**params, "checkpoint_dir": str(tmp_path)})
    drive(rl, oval(), 30.0)
    laps_before = rl.laps
    rl.close()
    (tmp_path / "episode_ended_ok").write_text("")

    rl2 = RlController({**params, "checkpoint_dir": str(tmp_path)})
    assert rl2.laps == laps_before
    rl2.close()


def test_empty_open_stream_does_not_log_phantom_crash(params, tmp_path):
    rl = RlController({**params, "checkpoint_dir": str(tmp_path), "lap_end_updates": 0, "warmup_pretrain_updates": 0})
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.4
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.laps == 1 and rl.alpha > 0.0
    alpha_before = rl.alpha
    rl.close()

    # Restart with empty open_transitions.bin and NO episode_ended_ok (e.g., idle shutdown): must NOT log a crash
    rl2 = RlController({**params, "checkpoint_dir": str(tmp_path), "lap_end_updates": 0, "warmup_pretrain_updates": 0})
    assert rl2.laps == 1
    assert rl2.alpha == pytest.approx(alpha_before)
    rl2.close()


def test_derived_vy_from_pose_history(params):
    rl = RlController(params)
    line = oval()
    # Kart facing east (yaw=0) moving at vx=8 m/s and vy=+2 m/s (drifting left), inputs.vy_mps=0
    for k in range(15):
        t = k * DT_S
        inp = ControllerInputs(t, 8.0 * t, 2.0 * t, 0.0, 8.0, 0.0, 0.0, 8.0, 0.0, 0.0, line)
        rl.step(inp)
    assert rl.vy_est == pytest.approx(2.0, abs=0.25)


def test_laps_snapshots_weights_only_and_update_speed(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "hidden_units": 96,
        "critic_hidden_units": 96,
        "num_critics": 3,
        "batch_size": 64,
    }
    rl = RlController(cfg)
    drive(rl, oval(), 55.0)
    with open(tmp_path / "laps.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 2
    assert all(r["outcome"] == "completed" for r in rows)
    assert rl.alpha > 0.0 and rl.updates > 0
    snaps = sorted(os.listdir(tmp_path / "snapshots"))
    assert len(snaps) == len(rows)

    # Non-optimized networks must not serialize dead Adam optimizer state in learner.npz
    learner = np.load(tmp_path / "learner.npz")
    assert "actor.m0" in learner
    assert "actor_target.m0" not in learner
    assert "actor_act.m0" not in learner
    assert "actor_safe.m0" not in learner
    assert "actor_verified.m0" not in learner
    assert "critic_target0.m0" not in learner

    # Eval snapshot drives cleanly with zero updates
    ev_cfg = {**cfg, "checkpoint_dir": "", "eval_snapshot": str(tmp_path / "snapshots" / snaps[-1])}
    ev = RlController(ev_cfg)
    drive(ev, oval(), 2.0)
    assert ev.updates == 0 and ev.size == 0

    # Benchmark 100 updates of 3x 96x96 LayerNorm ensemble on CPU
    t0 = time.perf_counter()
    for _ in range(100):
        rl.update()
    ms_per_update = (time.perf_counter() - t0) * 10.0
    assert ms_per_update < 50.0, f"update too slow: {ms_per_update:.2f} ms"
    rl.close()


def test_ensemble_lcb_gradient_matches_finite_differences(params):
    rl = RlController({**params, "num_critics": 4, "actor_lcb_beta": 0.75})
    rng = np.random.default_rng(11)
    obs = rng.normal(size=(3, rl.obs_dim)).astype(np.float32)
    act = rng.uniform(-0.5, 0.5, size=(3, 2)).astype(np.float32)

    def lcb_loss(a):
        c_in = np.concatenate([obs, a], axis=1)
        qs = np.stack([c(c_in) for c in rl.critics], axis=0)
        qm = np.mean(qs, axis=0)
        qstd = np.sqrt(np.mean((qs - qm) ** 2, axis=0) + np.float32(1e-6))
        return float(-np.mean(qm - np.float32(rl.actor_lcb_beta) * qstd))

    c_in = np.concatenate([obs, act], axis=1)
    qs, caches = [], []
    for c in rl.critics:
        q, cache = c.forward(c_in)
        qs.append(q)
        caches.append(cache)
    q_stack = np.stack(qs, axis=0)
    qm = np.mean(q_stack, axis=0)
    qstd = np.sqrt(np.mean((q_stack - qm) ** 2, axis=0) + np.float32(1e-6))
    k_inv = np.float32(1.0 / rl.num_critics)
    beta_a = np.float32(rl.actor_lcb_beta)
    dq_da = np.zeros_like(act)
    for k, c in enumerate(rl.critics):
        dq_k = -(k_inv - beta_a * (q_stack[k] - qm) * k_inv / qstd) / np.float32(len(obs))
        _, dq_din = c.backward(caches[k], dq_k)
        dq_da += dq_din[:, -2:]

    eps = 1e-3
    num = np.zeros_like(act)
    for i in range(act.shape[0]):
        for j in range(2):
            ap, am = act.copy(), act.copy()
            ap[i, j] += eps
            am[i, j] -= eps
            num[i, j] = (lcb_loss(ap) - lcb_loss(am)) / (2 * eps)
    assert np.allclose(dq_da, num, atol=2e-3, rtol=5e-2)


def test_crash_rollback_and_trust_region_anchor_to_safe_policy(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
        "warmup_laps": 1,
        "laps_to_full_authority": 4,
        "failure_step_ratio": 1.0,
    }
    rl = RlController(cfg)
    drive(rl, oval(), 26.0)  # completes warmup lap 1 -> actor_safe initialized
    assert rl.has_safe is True
    safe_w = rl.actor_safe.params[0].copy()

    # Mutate both learner actor and active actor_act as if a bad lap policy drifted and crashed
    rl.actor.params[0] += 0.5
    rl.actor_act.params[0] += 0.5
    rl.save_learner()
    rl.close()

    # Restart after crash: learner, target, and trust-region anchor must roll back to safe_w (not crashed weights)
    rl2 = RlController(cfg)
    assert np.allclose(rl2.actor_act.params[0], safe_w)
    assert np.allclose(rl2.actor.params[0], safe_w)
    assert np.allclose(rl2.actor_target.params[0], safe_w)

    # Verify alpha drops BEFORE crash consolidation updates and TR anchor & target stay on safe_w during updates
    rl2.lap_end_updates = 4
    rl2.alpha = 0.50
    rl2.actor_safe.params[0][:] = safe_w
    rl2.has_safe = True
    rl2.actor.params[0][:] = 3.0  # drifted learner
    rl2.actor_act.params[0][:] = 3.0  # crashed policy
    rl2.actor_target.params[0][:] = 3.0  # drifted target
    seen_alphas = []
    seen_tr_matches_safe = []
    seen_target_matches_safe = []
    orig_update = rl2.update

    def spy_update(*args, **kwargs):
        seen_alphas.append(rl2.alpha)
        seen_tr_matches_safe.append(bool(np.allclose(rl2.actor_act.params[0], safe_w)))
        seen_target_matches_safe.append(bool(np.allclose(rl2.actor_target.params[0], safe_w)))
        return orig_update(*args, **kwargs)

    rl2.update = spy_update
    rl2.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert len(seen_alphas) == 4
    assert all(a == pytest.approx(0.25) for a in seen_alphas)
    assert all(seen_tr_matches_safe)
    assert all(seen_target_matches_safe)
    rl2.close()


def test_chicane_turn_in_does_not_false_trigger_excess_yaw_and_tan_clamped(params):
    rl = RlController(params)
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    # Chicane transition: tiny +0.05 rad/s left yaw rate while turning right (-0.25 rad)
    for yaw_rate in (0.0, 0.05):
        inp = ControllerInputs(0.0, p0.x_m, p0.y_m, h0, 8.0, 0.0, yaw_rate, 8.0, -0.25, 0.0, line)
        pp_out = rl.pp.step(inp)
        rl._init_line_cache(rl.pp.line)
        s_m = rl.arc_position(rl.pp.line, rl.pp.line_index, inp.x_m, inp.y_m)
        _, diag = rl.observe(inp, pp_out, s_m)
        assert diag["r_excess_dps"] < 5.0

    # Real left spin (+1.5 rad/s) while countersteering right (-0.25 rad) triggers high excess yaw
    inp_spin = ControllerInputs(0.02, p0.x_m, p0.y_m, h0, 8.0, 0.0, 1.5, 8.0, -0.25, 0.0, line)
    pp_out = rl.pp.step(inp_spin)
    s_m = rl.arc_position(rl.pp.line, rl.pp.line_index, inp_spin.x_m, inp_spin.y_m)
    _, diag_spin = rl.observe(inp_spin, pp_out, s_m)
    assert diag_spin["r_excess_dps"] > 80.0

    # Extreme sensor glitch steering near pi/2 must not blow up tan(steer)
    inp_extreme = ControllerInputs(0.04, p0.x_m, p0.y_m, h0, 8.0, 0.0, 0.0, 8.0, math.pi / 2.0, 0.0, line)
    obs, diag_ext = rl.observe(inp_extreme, pp_out, s_m)
    assert np.all(np.isfinite(obs)) and math.isfinite(diag_ext["r_excess_dps"])


def test_ou_noise_scales_with_decision_ticks(params):
    rl = RlController(
        {
            **params,
            "decision_ticks": 3,
            "exploration_tau_speed_s": 0.5,
            "exploration_tau_steer_s": 0.2,
            "exploration_sigma_speed": 0.2,
            "exploration_sigma_steer": 0.1,
        }
    )
    rl.alpha = 1.0
    rl.ou_noise = np.array([2.0, -2.0], dtype=np.float64)
    obs = np.zeros(rl.obs_dim, dtype=np.float32)
    rl.rng = type("ZeroRng", (), {"normal": staticmethod(lambda *a, **k: np.zeros(2))})()
    rl.tick = 0
    rl.act(obs, 0.02)
    expected_decay = np.exp(-0.06 / np.array([0.5, 0.2]))
    assert np.allclose(rl.ou_noise, np.array([2.0, -2.0]) * expected_decay, atol=1e-6)


def test_critical_replay_ring_wrap_and_crash_focus_bounds(params):
    rl = RlController(
        {
            **params,
            "buffer_capacity": 100,
            "batch_size": 64,
            "critical_replay_fraction": 0.5,
            "recent_replay_fraction": 0.0,
            "crash_focus_fraction": 0.5,
            "critical_replay_ticks": 40,
        }
    )
    # Simulate wrapped ring buffer: size=150 -> valid monotonic range is [50..149]
    rl.size = 150
    rl.critical_ends = [10, 20, 145]  # 10 and 20 are expired (< 50)
    idx = rl._sample_batch_indices(100, focus_end=149, focus_start=140)
    assert len(idx) == 64
    # First 32 slots are crash focus restricted strictly to [140..149] -> slots [40..49]
    k_foc = int(0.5 * 64)
    assert np.all((idx[:k_foc] >= 40) & (idx[:k_foc] <= 49))
    # Expired monotonic entries must be pruned
    assert rl.critical_ends == [145]


def test_nonfinite_inputs_teleport_and_dt_gap_safety(params):
    rng = np.random.default_rng(3)
    net = Mlp([4, 8, 2], rng, {**params, "layer_norm": True})
    before = [p.copy() for p in net.params]
    net.apply([np.full_like(p, np.nan) for p in net.params])
    net.apply([np.full_like(p, np.inf) for p in net.params])
    for b, a in zip(before, net.params, strict=True):
        assert np.array_equal(b, a)

    rl = RlController(params)
    rl.alpha = 1.0
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    # Non-finite critical pose/time returns safe zero motion without corrupting state
    bad_pose = ControllerInputs(0.0, float("nan"), p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line)
    out = rl.step(bad_pose)
    assert out.speed_setpoint_mps == 0.0 and out.steering_rad == 0.0 and rl.prev is None

    # Non-finite secondary telemetry still produces finite control outputs
    bad_sec = ControllerInputs(0.0, p0.x_m, p0.y_m, h0, 5.0, float("nan"), 0.0, float("nan"), 0.0, float("inf"), line)
    out_sec = rl.step(bad_sec)
    assert math.isfinite(out_sec.speed_setpoint_mps) and math.isfinite(out_sec.steering_rad)
    assert rl.size == 0

    # Large dt > 0.25 sensor gap must NOT store a cross-gap transition
    rl.step(ControllerInputs(0.5, p0.x_m + 0.1, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.size == 0 and rl.lap_progress_m == 0.0

    # EKF/GPS teleport jump must NOT store a reward spike or advance lap_progress_m
    far = line[len(line) // 2]
    rl.step(ControllerInputs(0.52, far.x_m, far.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.size == 0 and rl.lap_progress_m == 0.0

    # Non-loop open path must not wrap ds_m or falsely trigger lap completion
    open_line = tuple(LinePoint(float(i), 0.0, 0.0, 8.0) for i in range(40))
    rl_open = RlController(params)
    rl_open.step(ControllerInputs(0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, open_line))
    rl_open.step(ControllerInputs(0.02, 0.1, 0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, open_line))
    assert rl_open.pp.line.is_loop is False and rl_open.laps == 0


def test_duplicate_timestamp_does_not_drop_decision_transition(params):
    rl = RlController({**params, "decision_ticks": 3})
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)
    for k in range(3):
        rl.step(ControllerInputs(k * DT_S, p0.x_m + k * 0.1, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.tick == 3 and rl.size == 0
    # Duplicate timestamp (stale odom) right on decision boundary must not drop pending transition
    rl.step(ControllerInputs(2 * DT_S, p0.x_m + 0.2, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.tick == 3 and rl.size == 0
    # Next advancing tick flushes the transition cleanly
    rl.step(ControllerInputs(3 * DT_S, p0.x_m + 0.3, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.tick == 4 and rl.size == 1


def test_duplicate_stamp_preserves_kinematics_and_ou_noise(params):
    rl = RlController({**params, "explore_candidates": 1})
    rl.alpha = 1.0
    line = oval()
    # Drive 10 ticks with lateral drift (vy_mps=0 so vy_est is derived from pose_hist) and acceleration
    for k in range(10):
        t = k * DT_S
        vx = 6.0 + 0.2 * k
        out_prev = rl.step(ControllerInputs(t, 8.0 * t, 2.0 * t, 0.0, vx, 0.0, 0.0, vx, 0.0, 0.0, line))
    pose_hist_before = list(rl.pose_hist)
    vy_before = rl.vy_est
    ax_before = rl.ax_est
    ou_before = rl.ou_noise.copy()
    assert abs(vy_before) > 1.0 and abs(ax_before) > 1.0 and len(pose_hist_before) >= 5

    # Consecutive tick with identical odom timestamp must preserve kinematics, OU noise, and held action
    t_dup = 9 * DT_S
    out_dup = rl.step(ControllerInputs(t_dup, 8.0 * t_dup, 2.0 * t_dup, 0.0, 7.8, 0.0, 0.0, 7.8, 0.0, 0.0, line))
    assert list(rl.pose_hist) == pose_hist_before
    assert rl.vy_est == pytest.approx(vy_before)
    assert rl.ax_est == pytest.approx(ax_before)
    assert np.array_equal(rl.ou_noise, ou_before)
    assert out_dup.speed_setpoint_mps == pytest.approx(out_prev.speed_setpoint_mps)
    assert out_dup.steering_rad == pytest.approx(out_prev.steering_rad)


def test_backwards_clock_jump_recovers_cleanly(params):
    rl = RlController(params)
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    # First tick arrives with wall-clock epoch time (~1.7e9) before odom/sim clock starts
    rl.step(ControllerInputs(1.7e9, p0.x_m, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.lap_start_s == pytest.approx(1.7e9)

    # Next tick jumps backwards to sim/odom clock t=0.02 -> must re-anchor and NOT deadlock
    rl.step(ControllerInputs(0.02, p0.x_m, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rl.lap_start_s == pytest.approx(0.02)
    assert rl.last_save_s == pytest.approx(0.02)
    assert rl.prev[3] == pytest.approx(0.02)

    # Subsequent ticks advance normally, storing transitions and accumulating lap progress
    for k in range(1, 5):
        t = 0.02 + k * DT_S
        dx = 5.0 * k * DT_S
        rl.step(
            ControllerInputs(
                t, p0.x_m + dx * math.cos(h0), p0.y_m + dx * math.sin(h0), h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line
            )
        )
    assert rl.size == 4
    assert rl.lap_progress_m > 0.3


def test_critic_guided_exploration_filters_risky_noise(params):
    rl = RlController(
        {
            **params,
            "explore_candidates": 5,
            "explore_q_margin": 1.0,
            "explore_lcb_beta": 0.0,
        }
    )
    rl.alpha = 1.0
    rl.updates = 10
    obs = np.zeros(rl.obs_dim, dtype=np.float32)
    u_pp = np.zeros(2, dtype=np.float64)
    policy = np.array([0.0, 0.0], dtype=np.float64)
    noise = np.array([0.8, 0.0], dtype=np.float64)

    # Critics penalize high action[0] so full noise drops Q below margin while small noise stays safe
    rl.critics = [lambda x: -4.0 * np.maximum(0.0, x[:, -2:-1])] * rl.num_critics
    chosen = rl._filter_exploration(obs, u_pp, policy, noise)
    assert 0.0 < chosen[0] <= 0.25


def test_trust_region_radius_gates_greedy_rl_push(params):
    rl = RlController(
        {
            **params,
            "trust_region_weight": 0.0,
            "tr_max_l2": 0.01,
            "imitation_weight": 0.0,
            "smoothness_weight": 0.0,
            "policy_delay": 1,
            "warmup_laps": 0,
        }
    )
    rl.alpha = 1.0
    rng = np.random.default_rng(5)
    for _ in range(rl.batch_size + 5):
        o = rng.normal(size=rl.obs_dim).astype(np.float32)
        rl.store(o, np.zeros(2, np.float32), 1.0, o, 0.0, 0.0)
    # Shift actor far from actor_act so tr_l2 > tr_max_l2 and greedy Q_lcb push is gated off
    rl.actor.params[-1][:] = 0.5
    rl.actor_act.params[-1][:] = -0.5
    q_n_before = rl.q_std_n
    rl.update()
    assert rl.q_std_n == q_n_before


def test_yaml_params_have_no_caps_and_gradual_alpha(pathfinder_params):
    rl_yaml = RlController({**pathfinder_params["rl"], "pure_pursuit": pathfinder_params["pure_pursuit"]})
    for rl in (rl_yaml,):
        assert not hasattr(rl, "shield_enabled")
        assert not hasattr(rl, "residual_policy")
        assert not hasattr(rl, "cost_critic_enabled")
        assert rl.warmup_laps == 3
        assert rl.alpha_step == pytest.approx(0.05)
        assert rl.failure_step_ratio == pytest.approx(3.0)
        assert rl.max_speed_mps == pytest.approx(20.0)
        assert rl.cte_free_m == pytest.approx(1.15)
        assert rl.alpha_hold_cte_m == pytest.approx(1.75)
        assert rl.alpha_hold_hazard_pct == pytest.approx(1.0)
        assert rl.alpha_hold_q_std == pytest.approx(0.0)
        assert rl.warmup_noise_speed == pytest.approx(0.02)
        assert rl.warmup_noise_steer == pytest.approx(0.02)
        assert rl.safety_risk_weight == pytest.approx(2.5)
        assert rl.safety_risk_horizon_ticks == 150
        assert rl.safety_risk_l2 == pytest.approx(50.0)
        assert rl.safety_risk_threshold == pytest.approx(0.5)
        assert rl.safety_warn_risk_prob == pytest.approx(0.85)
        assert rl.safety_warn_high_risk_pct == pytest.approx(0.04)
        assert rl.safety_warn_alpha_step_ratio == pytest.approx(1.0)
        assert rl.crash_detect_enabled is True
        assert rl.crash_off_track_cte_m == pytest.approx(3.5)
        assert rl.crash_wrong_way_rad == pytest.approx(1.5708)
        assert rl.crash_reverse_speed_mps == pytest.approx(0.5)
        assert rl.crash_hold_s == pytest.approx(0.15)
        assert rl.eval_alpha_override == pytest.approx(-1.0)


def test_optional_hazard_and_q_std_authority_gates(params):
    rl = RlController(
        {
            **params,
            "warmup_laps": 1,
            "laps_to_full_authority": 10,
            "alpha_hold_cte_m": 2.0,
            "alpha_hold_hazard_pct": 0.05,
            "alpha_hold_q_std": 0.5,
            "lap_end_updates": 0,
            "warmup_pretrain_updates": 0,
        }
    )
    # Complete warmup -> alpha = 0.1
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.4
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.1)

    # High near-miss hazard fraction (10% > 5%) holds alpha and skips actor_verified even with clean CTE
    rl.lap_ticks = 100
    rl.lap_hazard_ticks = 10
    rl.lap_max_cte = 0.8
    rl.q_std_sum, rl.q_std_n = 2.0, 10  # mean q_std = 0.2 <= 0.5
    rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.1) and rl.has_verified is False

    # High critic uncertainty (mean q_std = 0.8 > 0.5) holds alpha and skips actor_verified
    rl.lap_ticks = 100
    rl.lap_hazard_ticks = 2
    rl.lap_max_cte = 0.8
    rl.q_std_sum, rl.q_std_n = 8.0, 10
    rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.1) and rl.has_verified is False

    # Clean lap within all 3 gates advances alpha and updates actor_verified
    rl.lap_ticks = 100
    rl.lap_hazard_ticks = 2
    rl.lap_max_cte = 0.8
    rl.q_std_sum, rl.q_std_n = 3.0, 10
    rl.end_lap(completed=True, lap_time_s=18.5, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.2) and rl.has_verified is True


def test_mid_lap_reset_clears_open_stream_and_tilde_expands_paths(params, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = {
        **params,
        "checkpoint_dir": "~/rl_ckpt",
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl = RlController(cfg)
    assert rl.checkpoint_dir == str(tmp_path / "rl_ckpt")
    drive(rl, oval(), 30.0)  # completes lap 1 and records partial lap 2 in open_transitions.bin
    laps_after_lap1 = rl.laps
    assert rl.size > rl.lap_start

    # Mid-lap state exit calls reset() -> advances lap_start and clears open_transitions.bin
    rl.reset()
    assert rl.lap_start == rl.size
    rl.close()

    # Restart without episode_ended_ok must NOT treat the cleanly reset partial lap as a crash
    rl2 = RlController(cfg)
    assert rl2.laps == laps_after_lap1
    rl2.close()

    # Tilde expansion on eval_snapshot
    snaps = sorted(os.listdir(tmp_path / "rl_ckpt" / "snapshots"))
    ev = RlController({**params, "checkpoint_dir": "", "eval_snapshot": f"~/rl_ckpt/snapshots/{snaps[-1]}"})
    assert ev.training is False and ev.eval_snapshot == str(tmp_path / "rl_ckpt" / "snapshots" / snaps[-1])


def test_warmup_perturbation_disables_after_warmup_crash(params):
    rl = RlController(
        {
            **params,
            "warmup_laps": 3,
            "warmup_noise_speed": 0.02,
            "warmup_noise_steer": 0.02,
            "lap_end_updates": 0,
            "warmup_pretrain_updates": 0,
        }
    )
    obs = np.zeros(rl.obs_dim, dtype=np.float32)
    obs[rl.pp_cols] = [0.2, -0.3]

    # Warmup lap 1 (completed_laps=0): clean PP (zero perturbation)
    assert np.allclose(rl.act(obs, DT_S), np.array([0.2, -0.3]))

    # Warmup lap 2 (completed_laps=1, laps=1): mild warmup perturbation active
    rl.lap_ticks = 100
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    act_pert = rl.act(obs, DT_S)
    assert not np.allclose(act_pert, np.array([0.2, -0.3]))

    # After a warmup crash (completed_laps=1, laps=2): perturbation disables so kart exits warmup cleanly on PP
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.completed_laps == 1 and rl.laps == 2 and rl.warmup_done is False
    assert np.allclose(rl.act(obs, DT_S), np.array([0.2, -0.3]))


def test_restart_advances_rng_for_fresh_exploration_stream(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "seed": 0,
        "warmup_laps": 3,
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl1 = RlController(cfg)
    drive(rl1, oval(), 30.0)  # completes lap 1 and writes open transitions for lap 2
    rl1.close()

    # Restart after crash: RNG stream must differ from fresh seed=0 stream, and differ again after another crash
    rl2 = RlController(cfg)
    draws_after_crash_1 = rl2.rng.normal(size=8)
    rl_fresh = RlController({**cfg, "checkpoint_dir": ""})
    draws_fresh = rl_fresh.rng.normal(size=8)
    assert not np.allclose(draws_after_crash_1, draws_fresh)

    # Record another short crashed episode and reload: RNG stream must advance again
    drive(rl2, oval(), 2.0)
    rl2.close()
    rl3 = RlController(cfg)
    draws_after_crash_2 = rl3.rng.normal(size=8)
    assert not np.allclose(draws_after_crash_2, draws_after_crash_1)
    rl3.close()


def test_symmetric_rear_slip_penalizes_braking_lockup_and_flags_hazard(params):
    rl = RlController(params)
    act = np.zeros(2, dtype=np.float64)
    base_diag = {"cte": 0.0, "cte_dot": 0.0, "beta_deg": 0.0, "r_excess_dps": 0.0, "rear_slip": 0.0}
    lock_diag = {**base_diag, "rear_slip": -0.35}
    spin_diag = {**base_diag, "rear_slip": +0.35}

    r_zero = rl._compute_reward(0.1, 0.02, base_diag, act, act)
    r_lock = rl._compute_reward(0.1, 0.02, lock_diag, act, act)
    r_spin = rl._compute_reward(0.1, 0.02, spin_diag, act, act)
    assert r_lock == pytest.approx(r_spin)
    assert r_lock < r_zero - 1.0

    # Near-miss hazard score flags both lockup and wheelspin for critical replay
    assert rl._hazard_score(base_diag) == 0.0
    assert rl._hazard_score(lock_diag) == pytest.approx(rl._hazard_score(spin_diag))
    assert rl._hazard_score(lock_diag) > 0.05

    # Standing still earns negative living reward (prevents stalls without a speed floor)
    r_stall = rl._compute_reward(0.0, 0.02, base_diag, act, act)
    assert r_stall == pytest.approx(-rl.time_penalty) and r_stall < 0.0


def test_verified_snapshot_clean_lap_gating_and_no_downgrade(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "snapshot_every_laps": 2,
        "warmup_laps": 1,
        "laps_to_full_authority": 4,
        "failure_step_ratio": 1.0,
        "alpha_hold_cte_m": 1.5,
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl = RlController(cfg)

    # Lap 1: warmup (alpha_driven=0.0) must NOT set has_verified
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.4
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.has_verified is False and rl.alpha == pytest.approx(0.25)

    # Lap 2: clean post-warmup lap at alpha=0.25 -> sets actor_verified and exports it
    rl.actor_act.params[0][:] = 0.25
    verified_w = rl.actor_act.params[0].copy()
    rl.actor.params[0][:] = 9.0  # untested learner drift
    rl.lap_ticks = 100
    rl.lap_max_cte = 1.0
    rl.end_lap(completed=True, lap_time_s=18.0, synchronous_updates=True)
    assert rl.has_verified is True and rl.verified_alpha == pytest.approx(0.25)
    snap2 = np.load(tmp_path / "snapshots" / "lap_0002.npz")
    assert np.allclose(snap2["actor.p0"], verified_w)
    assert float(snap2["alpha"]) == pytest.approx(0.25)

    # Lap 3: sloppy completed lap at alpha=0.50 (max_cte=2.2 > 1.5) must NOT overwrite actor_verified or advance alpha
    rl.actor_act.params[0][:] = -3.0
    rl.lap_ticks = 100
    rl.lap_max_cte = 2.2
    rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.50)
    assert np.allclose(rl.actor_verified.params[0], verified_w)
    assert rl.verified_alpha == pytest.approx(0.25)

    # Lap 4: crash -> alpha drops to 0.25, snapshot lap_0004 still exports verified_w
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.25)
    snap4 = np.load(tmp_path / "snapshots" / "lap_0004.npz")
    assert np.allclose(snap4["actor.p0"], verified_w)
    assert float(snap4["alpha"]) == pytest.approx(0.25)

    # Lap 5: clean lap at alpha=0.25 -> alpha=0.50; Lap 6: clean lap at alpha=0.50 upgrades verified_w2
    rl.actor_act.params[0][:] = 0.50
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.8
    rl.end_lap(completed=True, lap_time_s=17.5, synchronous_updates=True)
    rl.actor_act.params[0][:] = 0.75
    verified_w2 = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.7
    rl.end_lap(completed=True, lap_time_s=17.0, synchronous_updates=True)
    assert rl.verified_alpha == pytest.approx(0.50)
    assert np.allclose(rl.actor_verified.params[0], verified_w2)

    # Crash drops alpha to 0.50 -> clean recovery at lower alpha=0.25 must NOT downgrade verified_alpha=0.50
    rl.alpha = 0.25
    rl.actor_act.params[0][:] = 0.11
    recovery_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.6
    rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
    assert np.allclose(rl.actor_safe.params[0], recovery_w)
    assert np.allclose(rl.actor_verified.params[0], verified_w2)
    assert rl.verified_alpha == pytest.approx(0.50)

    # Reload from checkpoint and verify actor_verified and actor_safe survived persistence
    rl.close()
    (tmp_path / "episode_ended_ok").write_text("")
    rl2 = RlController(cfg)
    assert rl2.has_verified is True and rl2.has_safe is True
    assert np.allclose(rl2.actor_verified.params[0], verified_w2)
    assert np.allclose(rl2.actor_safe.params[0], recovery_w)
    assert rl2.verified_alpha == pytest.approx(0.50)
    rl2.close()


def test_crash_backoff_unlocks_verified_snapshot_for_clean_recovery(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "snapshot_every_laps": 1,
        "warmup_laps": 1,
        "laps_to_full_authority": 20,
        "failure_step_ratio": 3.0,
        "alpha_hold_cte_m": 1.75,
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl = RlController(cfg)
    # Complete warmup, then simulate a verified clean lap at alpha=0.85
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.5
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)

    rl.alpha = 0.85
    rl.actor_act.params[0][:] = 0.42
    pre_crash_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_max_cte = 1.2
    rl.end_lap(completed=True, lap_time_s=52.0, synchronous_updates=True)
    assert rl.verified_alpha == pytest.approx(0.85)
    assert rl.alpha == pytest.approx(0.90)

    # Crash at alpha=0.90 backs off to 0.75 while crash snapshot keeps pre_crash_w at verified_alpha=0.85
    rl.actor_act.params[0][:] = -9.0
    rl.end_lap(completed=False, lap_time_s=float("nan"), synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.75)
    assert rl.crashed_since_verified is True
    assert rl.verified_alpha == pytest.approx(0.85)
    assert np.allclose(rl.actor_verified.params[0], pre_crash_w)
    crash_snap = np.load(tmp_path / "snapshots" / f"lap_{rl.laps:04d}.npz")
    assert np.allclose(crash_snap["actor.p0"], pre_crash_w)
    assert float(crash_snap["alpha"]) == pytest.approx(0.85)

    # Verify crashed_since_verified persists cleanly across restart
    rl.close()
    (tmp_path / "episode_ended_ok").write_text("")
    rl = RlController(cfg)
    assert rl.crashed_since_verified is True and rl.verified_alpha == pytest.approx(0.85)

    # Sloppy recovery lap at alpha=0.75 (max_cte=2.1 > 1.75) must still NOT overwrite actor_verified
    rl.actor_act.params[0][:] = -4.0
    rl.lap_ticks = 100
    rl.lap_max_cte = 2.1
    rl.end_lap(completed=True, lap_time_s=50.0, synchronous_updates=True)
    assert np.allclose(rl.actor_verified.params[0], pre_crash_w)
    assert rl.crashed_since_verified is True

    # Clean recovery lap at alpha=0.75 MUST unlock and update actor_verified (no stale pre-crash ratchet)
    rl.actor_act.params[0][:] = 0.88
    recovered_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_max_cte = 1.3
    rl.end_lap(completed=True, lap_time_s=47.5, synchronous_updates=True)
    assert np.allclose(rl.actor_verified.params[0], recovered_w)
    assert rl.verified_alpha == pytest.approx(0.75)
    assert rl.crashed_since_verified is False
    snap = np.load(tmp_path / "snapshots" / f"lap_{rl.laps:04d}.npz")
    assert np.allclose(snap["actor.p0"], recovered_w)
    assert float(snap["alpha"]) == pytest.approx(0.75)
    rl.close()


def test_pending_warmup_and_lap_end_updates_defer_alpha_and_commit(params):
    rl = RlController(
        {
            **params,
            "warmup_laps": 1,
            "laps_to_full_authority": 2,
            "warmup_pretrain_updates": 20,
            "max_updates_per_tick": 4,
            "policy_delay": 1,
            "update_every_ticks": 1000,
        }
    )
    rng = np.random.default_rng(13)
    for _ in range(rl.batch_size + 5):
        o = rng.normal(size=rl.obs_dim).astype(np.float32)
        rl.store(o, np.zeros(2, np.float32), 1.0, o, 0.0, 0.0)

    # Live lap completion queues all 20 warmup updates without blocking the tick or bumping alpha prematurely
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.4
    rl.end_lap(completed=True, lap_time_s=20.0)
    assert rl.alpha == 0.0
    assert rl.warmup_done is False
    assert rl.pending_updates == 20
    assert rl.pending_warmup_only is True
    assert rl.pending_commit_actor is True
    assert rl.q_std_n == 0

    # Drive 5 advancing ticks (6 calls total, first sets prev) -> 5 * 4 = 20 pending updates drain cleanly
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)
    for k in range(6):
        rl.step(ControllerInputs(k * DT_S, p0.x_m + k * 0.1, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
        if k < 5:
            assert rl.alpha == 0.0
    assert rl.pending_updates == 0
    assert rl.pending_warmup_only is False
    assert rl.pending_commit_actor is False
    assert rl.warmup_done is True
    assert rl.has_safe is True
    assert rl.alpha == pytest.approx(0.5)
    assert rl.q_std_n == 0
    assert np.allclose(rl.actor_act.params[0], rl.actor.params[0])
    assert np.allclose(rl.actor_safe.params[0], rl.actor.params[0])


def test_safety_features_are_speed_free_and_capture_physical_precursors(params):
    rl = RlController(params)
    diag_slow = {
        "cte": -1.4,
        "cte_dot": -0.8,  # outward velocity = +0.8 m/s
        "heading_error": -0.15,
        "beta_deg": -7.2,
        "r_excess_dps": 18.0,
        "ay_mps2": -6.5,
        "rear_slip": -0.22,  # rear braking lockup
        "steer_angle": -0.25,
        "steer_rate": -1.4,
        "vx": 4.0,
    }
    diag_fast = {**diag_slow, "vx": 15.0}
    act = np.array([0.4, -0.3], dtype=np.float64)
    prev_act = np.array([0.1, 0.2], dtype=np.float64)

    feat_slow = rl._safety_features(diag_slow, act, prev_act)
    feat_fast = rl._safety_features(diag_fast, act, prev_act)
    assert feat_slow.shape == (12,)
    # Strictly speed-free: changing raw vx must not alter any feature
    assert np.array_equal(feat_slow, feat_fast)
    assert feat_slow[0] == pytest.approx(1.4)  # |cte|
    assert feat_slow[1] == pytest.approx(0.8)  # outward_cte_vel
    assert feat_slow[6] == pytest.approx(0.22)  # |rear_slip|
    assert feat_slow[7] == pytest.approx(0.22)  # max(0, -rear_slip) brake lockup
    assert feat_slow[10] == pytest.approx(0.3)  # |da_speed|
    assert feat_slow[11] == pytest.approx(0.5)  # |da_steer|


def test_online_safety_risk_model_fit_episode_bounds_and_stationary_reward(params):
    rl = RlController(
        {
            **params,
            "safety_risk_weight": 0.0,
            "safety_risk_horizon_ticks": 40,
            "safety_risk_l2": 10.0,
            "safety_risk_threshold": 0.5,
            "n_step": 5,
            "gamma": 1.0,
        }
    )
    rng = np.random.default_rng(42)
    safe_feat = np.array([0.2, 0.0, 0.02, 1.0, 2.0, 2.0, 0.01, 0.0, 0.05, 0.1, 0.01, 0.01], dtype=np.float32)
    risky_feat = np.array([1.9, 1.5, 0.30, 12.0, 35.0, 8.0, 0.30, 0.30, 0.40, 2.5, 0.40, 0.35], dtype=np.float32)

    # Episode 1: 80 safe contiguous ticks (no crash) -> model must stay inactive
    ep1_obs = [rng.normal(size=rl.obs_dim).astype(np.float32) for _ in range(81)]
    for k in range(80):
        rl.store(ep1_obs[k], np.zeros(2, np.float32), 1.0, ep1_obs[k + 1], 0.0, 0.0, safe_feat)
    rl._fit_safety_model()
    assert rl.safety.ready is False
    assert rl.safety.predict(risky_feat) == 0.0
    assert np.all(rl.buf["risk"][: rl.size] == 0.0)

    # Episode 2 (disjoint obs from Episode 1 so boundary is clean): 15 safe + 15 risky ticks ending in crash
    ep2_obs = [rng.normal(size=rl.obs_dim).astype(np.float32) for _ in range(31)]
    for k in range(30):
        feat = safe_feat if k < 15 else risky_feat
        done = 1.0 if k == 29 else 0.0
        rl.store(ep2_obs[k], np.zeros(2, np.float32), 1.0, ep2_obs[k + 1], 0.0, done, feat)

    rl._fit_safety_model()
    assert rl.safety.ready is True
    p_safe = rl.safety.predict(safe_feat)
    p_risky = rl.safety.predict(risky_feat)
    assert p_safe < 0.35 and p_risky > 0.70

    # Stationary reward check: weight=0 gives unmodified base reward; weight=2 penalizes risky ticks, 0 on clean ticks
    safe_idx = np.array([10])
    risky_idx = np.array([80 + 20])
    ret_safe_0, _, _, _ = rl.n_step_returns(safe_idx)
    ret_risky_0, _, _, _ = rl.n_step_returns(risky_idx)
    assert float(ret_safe_0[0, 0]) == pytest.approx(5.0)
    assert float(ret_risky_0[0, 0]) == pytest.approx(5.0)

    rl.safety_risk_weight = 2.0
    ret_safe_w, _, _, _ = rl.n_step_returns(safe_idx)
    ret_risky_w, _, _, _ = rl.n_step_returns(risky_idx)
    # Clean ticks have p_safe < threshold (0.5) -> ZERO penalty
    assert float(ret_safe_w[0, 0]) == pytest.approx(5.0)
    # Risky ticks have 5 steps of excess risk (p_risky - 0.5) subtracted stationarily
    expected_risky = 5.0 - 5.0 * 2.0 * (p_risky - 0.5)
    assert float(ret_risky_w[0, 0]) == pytest.approx(expected_risky, rel=1e-4)


def test_online_safety_model_nan_guard_persistence_and_fit_speed(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "snapshot_every_laps": 1,
        "safety_risk_weight": 1.0,
        "safety_risk_horizon_ticks": 25,
        "safety_risk_l2": 10.0,
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl = RlController(cfg)
    rng = np.random.default_rng(7)

    # Constant/NaN features must not raise LinAlgError or produce non-finite parameters
    for k in range(80):
        o = np.full(rl.obs_dim, float(k), dtype=np.float32)
        o_next = np.full(rl.obs_dim, float(k + 1), dtype=np.float32)
        bad_feat = np.full(12, np.nan if k == 5 else 0.0, dtype=np.float32)
        rl.store(o, np.zeros(2, np.float32), 1.0, o_next, 0.0, 1.0 if k == 79 else 0.0, bad_feat)
    rl._fit_safety_model()
    assert rl.safety.ready is True
    assert np.all(np.isfinite(rl.safety.w)) and math.isfinite(rl.safety.b)
    assert math.isfinite(rl.safety.predict(np.full(12, np.nan, dtype=np.float32)))

    # Populate distinct safe & pre-crash features, end lap, verify learner.npz & snapshot persistence + eval reload
    safe_feat = np.zeros(12, dtype=np.float32)
    risky_feat = np.ones(12, dtype=np.float32)
    rl.buf["safety_feat"][:55] = safe_feat
    rl.buf["safety_feat"][55:80] = risky_feat
    rl.lap_ticks = 80
    rl.lap_max_cte = 0.5
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    p_before = rl.safety.predict(risky_feat)
    assert p_before > 0.65

    rl.close()
    (tmp_path / "episode_ended_ok").write_text("")
    rl2 = RlController(cfg)
    assert rl2.safety.ready is True
    assert np.allclose(rl2.safety.w, rl.safety.w)
    assert rl2.safety.b == pytest.approx(rl.safety.b)
    assert rl2.safety.predict(risky_feat) == pytest.approx(p_before)
    assert float(rl2.buf["risk"][70]) == pytest.approx(max(0.0, p_before - rl2.safety_risk_threshold), abs=1e-5)
    rl2.close()

    # Eval snapshot must also load the persisted online safety model for offline safety score reporting
    snap_path = tmp_path / "snapshots" / "lap_0001.npz"
    ev = RlController({**params, "checkpoint_dir": "", "eval_snapshot": str(snap_path)})
    assert ev.safety.ready is True
    assert ev.safety.predict(risky_feat) == pytest.approx(p_before)

    # Fit speed benchmark on 40,000 buffered ticks with 3 crashes (must stay well within tick budget)
    bench = RlController({**params, "buffer_capacity": 50000, "safety_risk_horizon_ticks": 150})
    n_bench = 40000
    bench.buf["obs"][:n_bench] = np.arange(n_bench, dtype=np.float32)[:, None]
    bench.buf["next_obs"][:n_bench] = np.arange(1, n_bench + 1, dtype=np.float32)[:, None]
    bench.buf["safety_feat"][:n_bench] = rng.uniform(0.0, 1.0, size=(n_bench, 12)).astype(np.float32)
    bench.buf["done"][[10000, 25000, 39999]] = 1.0
    bench.size = n_bench
    t0 = time.perf_counter()
    bench._fit_safety_model()
    fit_ms = (time.perf_counter() - t0) * 1000.0
    assert bench.safety.ready is True
    assert fit_ms < 100.0, f"safety model fit too slow: {fit_ms:.2f} ms"


def test_proactive_risk_warning_alpha_step_down_and_floor(params):
    rl = RlController(
        {
            **params,
            "warmup_laps": 1,
            "laps_to_full_authority": 20,
            "safety_warn_risk_prob": 0.85,
            "safety_warn_high_risk_pct": 0.04,
            "safety_warn_alpha_step_ratio": 1.0,
            "lap_end_updates": 0,
            "warmup_pretrain_updates": 0,
        }
    )
    # Complete warmup -> alpha = 0.05
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.4
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.05)

    # Establish a verified clean policy at alpha=0.50
    rl.alpha = 0.50
    rl.actor_act.params[0][:] = 0.33
    verified_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.8
    rl.end_lap(completed=True, lap_time_s=18.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.55)
    assert np.allclose(rl.actor_verified.params[0], verified_w)

    # Before safety model is ready, high-risk ticks cannot trigger proactive step-down
    rl.lap_ticks = 100
    rl.lap_high_risk_ticks = 20
    rl.lap_max_cte = 0.8
    rl.end_lap(completed=True, lap_time_s=18.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.60)

    # Activate safety model: high-risk warning (>4% ticks) steps alpha down by 1.0*0.05 and skips actor_verified
    prev_verified_w = rl.actor_verified.params[0].copy()
    rl.safety.ready = True
    rl.actor_act.params[0][:] = 0.99
    warn_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_high_risk_ticks = 6
    rl.lap_max_cte = 0.9
    rl.end_lap(completed=True, lap_time_s=17.5, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.55)
    assert np.allclose(rl.actor_verified.params[0], prev_verified_w)
    assert not np.allclose(rl.actor_verified.params[0], warn_w)
    assert rl.lap_high_risk_ticks == 0

    # Floor check: warning at alpha = alpha_step (0.05) never drops back to warmup (0.0)
    rl.alpha = 0.05
    rl.lap_ticks = 100
    rl.lap_high_risk_ticks = 10
    rl.lap_max_cte = 0.8
    rl.end_lap(completed=True, lap_time_s=19.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.05)

    # Clean lap under warning threshold (3% <= 4%) advances alpha and updates actor_verified
    rl.alpha = 0.60
    rl.actor_act.params[0][:] = 0.77
    clean_w = rl.actor_act.params[0].copy()
    rl.lap_ticks = 100
    rl.lap_high_risk_ticks = 3
    rl.lap_max_cte = 0.8
    rl.end_lap(completed=True, lap_time_s=17.0, synchronous_updates=True)
    assert rl.alpha == pytest.approx(0.65)
    assert np.allclose(rl.actor_verified.params[0], clean_w)

    # Causal step() counting: with safety model predicting ~0.95 risk, lap_high_risk_ticks increments each step
    rl.safety.w[:] = 0.0
    rl.safety.b = 3.0  # sigmoid(3.0) = 0.9526 >= 0.85
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)
    for k in range(5):
        t = k * DT_S
        dx = 5.0 * t
        rl.step(
            ControllerInputs(
                t, p0.x_m + dx * math.cos(h0), p0.y_m + dx * math.sin(h0), h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line
            )
        )
    assert rl.lap_high_risk_ticks == 4


def test_eval_alpha_override_sets_frozen_eval_authority(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "snapshot_every_laps": 1,
        "warmup_laps": 1,
        "lap_end_updates": 0,
        "warmup_pretrain_updates": 0,
    }
    rl = RlController(cfg)
    rl.lap_ticks = 100
    rl.end_lap(completed=True, lap_time_s=20.0, synchronous_updates=True)
    rl.alpha = 0.85
    rl.lap_ticks = 100
    rl.lap_max_cte = 0.6
    rl.end_lap(completed=True, lap_time_s=18.0, synchronous_updates=True)
    snap_path = str(tmp_path / "snapshots" / "lap_0002.npz")
    rl.close()

    # Default override (-1.0) preserves saved snapshot alpha
    ev_default = RlController({**params, "checkpoint_dir": "", "eval_snapshot": snap_path})
    assert ev_default.alpha == pytest.approx(0.85)

    # Explicit overrides in [0.0, 1.0] replace saved alpha cleanly
    for override in (0.0, 0.35, 0.75, 1.0):
        ev = RlController(
            {**params, "checkpoint_dir": "", "eval_snapshot": snap_path, "eval_alpha_override": override}
        )
        assert ev.training is False
        assert ev.alpha == pytest.approx(override)


def test_cold_start_command_history_matches_initial_velocity_and_steering(params):
    rl = RlController({**params, "max_speed_mps": 20.0})
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    # Standing start (vx=0.0 m/s, steer=0.0 rad): history seeds to (-1.0, 0.0), not (0.0, 0.0) = 10 m/s
    inp_standstill = ControllerInputs(0.0, p0.x_m, p0.y_m, h0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, line)
    pp_out = rl.pp.step(inp_standstill)
    rl._init_line_cache(rl.pp.line)
    s_m = rl.arc_position(rl.pp.line, rl.pp.line_index, inp_standstill.x_m, inp_standstill.y_m)
    obs_zero, _ = rl.observe(inp_standstill, pp_out, s_m)
    hist_slice = obs_zero[14 : 14 + 2 * rl.history_len]
    assert np.allclose(hist_slice[0::2], -1.0)
    assert np.allclose(hist_slice[1::2], 0.0)

    # After reset(), rolling start (vx=10.0 m/s -> 0.0, steer=+0.5*max_steer) re-seeds history from actual state
    rl.reset()
    inp_rolling = ControllerInputs(
        0.0, p0.x_m, p0.y_m, h0, 10.0, 0.0, 0.0, 10.0, 0.5 * rl.max_steering_rad, 0.0, line
    )
    pp_out_r = rl.pp.step(inp_rolling)
    rl._init_line_cache(rl.pp.line)
    s_m_r = rl.arc_position(rl.pp.line, rl.pp.line_index, inp_rolling.x_m, inp_rolling.y_m)
    obs_roll, _ = rl.observe(inp_rolling, pp_out_r, s_m_r)
    hist_roll = obs_roll[14 : 14 + 2 * rl.history_len]
    assert np.allclose(hist_roll[0::2], 0.0)
    assert np.allclose(hist_roll[1::2], 0.5)


def test_pathfinder_to_inputs_guards_stale_telemetry():
    pytest.importorskip("rclpy")
    from nav_msgs.msg import Odometry

    from autonomous_kart.nodes.pathfinder.pathfinder_node import to_inputs
    from kart_interfaces.msg import KartTelemetry, Line, TrackedObjectArray

    odom = Odometry()
    odom.twist.twist.linear.x = 7.5
    telemetry = KartTelemetry()  # default wheel_speed=0.0, steering_angle=0.0

    stale = to_inputs(
        1.0,
        odom,
        telemetry,
        TrackedObjectArray(),
        Line(),
        telemetry_fresh=False,
        fallback_steering_rad=0.18,
    )
    assert stale.wheel_speed_mps == pytest.approx(7.5)
    assert stale.steering_angle_rad == pytest.approx(0.18)
    assert stale.steering_motor_current_a == 0.0

    telemetry.wheel_speed = 8.1
    telemetry.steering_angle = -0.12
    fresh = to_inputs(
        1.0,
        odom,
        telemetry,
        TrackedObjectArray(),
        Line(),
        telemetry_fresh=True,
        fallback_steering_rad=0.18,
    )
    assert fresh.wheel_speed_mps == pytest.approx(8.1)
    assert fresh.steering_angle_rad == pytest.approx(-0.12)


def test_pathfinder_stale_odom_commands_zero_motion():
    rclpy = pytest.importorskip("rclpy")
    from nav_msgs.msg import Odometry
    from rclpy.duration import Duration
    from std_msgs.msg import String

    from autonomous_kart.nodes.pathfinder.pathfinder_node import PathfinderNode

    params_dir = os.path.join(os.path.dirname(__file__), "..", "autonomous_kart", "params")
    files = [os.path.join(params_dir, f) for f in ("system.yaml", "pathfinder.yaml")]
    rclpy.init(args=["--ros-args", "--params-file", files[0], "--params-file", files[1]])
    node = PathfinderNode()
    published = []
    node.cmd_pub = type("Recorder", (), {"publish": staticmethod(published.append)})()
    try:
        start = node.line_points[0]
        odom = Odometry()
        odom.pose.pose.position.x = start.x
        odom.pose.pose.position.y = start.y
        node.on_odom(odom)
        node.on_state(String(data="AUTONOMOUS"))
        node.tick()
        assert published[-1].speed_setpoint > 0.0

        # Stale odom beyond odom_timeout_s must fail safe to zero motion
        node.odom_time = node.get_clock().now() - Duration(seconds=node.odom_timeout_s + 0.1)
        node.tick()
        assert published[-1].speed_setpoint == 0.0 and published[-1].steering == 0.0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_crash_detector_physical_conditions_and_hold_timer(params):
    cd = CrashDetector(
        enabled=True,
        off_track_cte_m=3.5,
        wrong_way_rad=1.5708,
        reverse_speed_mps=0.5,
        hold_s=0.15,
        stamp_eps_s=params["stamp_eps_s"],
        max_gap_s=params["crash_max_gap_s"],
        hold_eps_s=params["crash_hold_eps_s"],
    )

    # Normal driving and deep recoverable corner slide inside thresholds never trigger
    for k in range(20):
        assert cd.update(k * 0.02, cte_m=2.0, heading_error_rad=0.6, vx_mps=8.0) is None
    assert cd.cause is None

    # Brief < hold_s off-track excursion resets cleanly when kart returns inside corridor
    assert cd.update(1.00, cte_m=4.0, heading_error_rad=0.1, vx_mps=6.0) is None
    assert cd.update(1.10, cte_m=4.1, heading_error_rad=0.1, vx_mps=6.0) is None
    assert cd.update(1.12, cte_m=2.0, heading_error_rad=0.1, vx_mps=6.0) is None
    assert cd.update(1.20, cte_m=4.0, heading_error_rad=0.1, vx_mps=6.0) is None
    assert cd.cause is None

    # Clock gap > 0.5 s resets pending timer so stale gap never causes an instant false trigger
    assert cd.update(2.00, cte_m=4.0, heading_error_rad=0.1, vx_mps=6.0) is None
    assert cd.update(2.02, cte_m=4.0, heading_error_rad=0.1, vx_mps=6.0) is None

    # Sustained off_track >= 0.15 s latches until reset()
    assert cd.update(2.16, cte_m=4.0, heading_error_rad=0.1, vx_mps=6.0) == "off_track"
    assert cd.cause == "off_track"
    assert cd.update(2.18, cte_m=0.0, heading_error_rad=0.0, vx_mps=8.0) == "off_track"

    # Sustained wrong_way >= 0.15 s
    cd.reset()
    assert cd.cause is None
    assert cd.update(3.00, cte_m=0.5, heading_error_rad=2.0, vx_mps=3.0) is None
    assert cd.update(3.15, cte_m=0.5, heading_error_rad=-2.1, vx_mps=3.0) == "wrong_way"

    # Sustained reversed >= 0.15 s
    cd.reset()
    assert cd.update(4.00, cte_m=0.5, heading_error_rad=0.1, vx_mps=-0.8) is None
    assert cd.update(4.15, cte_m=0.5, heading_error_rad=0.1, vx_mps=-0.9) == "reversed"


def test_rl_onboard_crash_stops_kart_records_crash_and_avoids_double_count(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "lap_end_updates": 2,
        "warmup_pretrain_updates": 2,
        "crash_off_track_cte_m": 3.5,
        "crash_hold_s": 0.15,
    }
    rl = RlController(cfg)
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    # Drive 10 normal ticks along the line so valid transitions are recorded
    for k in range(10):
        t = k * DT_S
        inp = ControllerInputs(
            t, p0.x_m + 6.0 * t * math.cos(h0), p0.y_m + 6.0 * t * math.sin(h0), h0, 6.0, 0.0, 0.0, 6.0, 0.0, 0.0, line
        )
        out = rl.step(inp)
        assert out.mechanical_brake is False

    # Move off-track (cte ~ 5.0 m > 3.5 m) and sustain >= 0.15 s
    nx, ny = -math.sin(h0), math.cos(h0)
    crash_out = None
    for j in range(10):
        t = (10 + j) * DT_S
        x_off = p0.x_m + 1.2 * math.cos(h0) + 5.0 * nx
        y_off = p0.y_m + 1.2 * math.sin(h0) + 5.0 * ny
        inp = ControllerInputs(t, x_off, y_off, h0, 4.0, 0.0, 0.0, 4.0, 0.0, 0.0, line)
        crash_out = rl.step(inp)
        if rl.last_crash_cause is not None:
            break

    assert rl.last_crash_cause == "off_track"
    assert crash_out.speed_setpoint_mps == 0.0
    assert crash_out.electrical_brake == 1.0
    assert crash_out.mechanical_brake is True
    assert rl.laps == 1 and rl.completed_laps == 0
    assert rl.buf["done"][rl.size - 1] == 1.0

    # Further ticks remain latched stopped without storing extra transitions
    size_at_crash = rl.size
    follow = rl.step(ControllerInputs(1.0, p0.x_m, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert (follow.speed_setpoint_mps, follow.electrical_brake, follow.mechanical_brake) == (0.0, 1.0, True)
    assert rl.size == size_at_crash
    rl.close()

    # Reload without episode_ended_ok must NOT double-count the already closed crash lap
    rl2 = RlController(cfg)
    assert rl2.laps == 1 and rl2.completed_laps == 0
    # Calling reset() rearms the controller for driving again
    rl2.reset()
    assert rl2.last_crash_cause is None
    rearmed = rl2.step(ControllerInputs(0.0, p0.x_m, p0.y_m, h0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, line))
    assert rearmed.mechanical_brake is False and rearmed.speed_setpoint_mps > 0.0
    rl2.close()


def test_rl_onboard_crash_before_moving_stops_without_logging_empty_crash_lap(params, tmp_path):
    cfg = {
        **params,
        "checkpoint_dir": str(tmp_path),
        "crash_wrong_way_rad": 1.5708,
        "crash_hold_s": 0.0,
    }
    rl = RlController(cfg)
    straight = tuple(LinePoint(float(i), 0.0, 0.0, 8.0) for i in range(50))

    # Placed facing wrong direction at tick 0 -> safe stop latches immediately with 0 logged crash laps
    out = rl.step(ControllerInputs(0.0, 0.0, 0.0, math.pi, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, straight))
    assert rl.last_crash_cause == "wrong_way"
    assert (out.speed_setpoint_mps, out.electrical_brake, out.mechanical_brake) == (0.0, 1.0, True)
    assert rl.laps == 0
    assert rl.size == 0
    rl.close()


def test_rl_onboard_crash_detector_can_be_disabled(params):
    rl = RlController({**params, "crash_detect_enabled": False, "crash_hold_s": 0.0})
    line = oval()
    p0 = line[0]
    h0 = Path(line).heading(0)

    inp = ControllerInputs(0.0, p0.x_m + 50.0, p0.y_m + 50.0, h0 + math.pi, -3.0, 0.0, 0.0, -3.0, 0.0, 0.0, line)
    out = rl.step(inp)
    assert rl.last_crash_cause is None
    assert out.mechanical_brake is False
    assert rl.laps == 0
