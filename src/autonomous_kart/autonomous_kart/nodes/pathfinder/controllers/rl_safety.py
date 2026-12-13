"""Logistic regression that scores how closely a tick resembles the ticks recorded before past crashes.

https://github.com/EVC-Purdue/A27/issues/36
"""

import math

import numpy as np

from autonomous_kart.nodes.pathfinder.controllers.path import clamp


def zero_nonfinite(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class SafetyRiskModel:
    def __init__(self, feat_dim: int, params: dict):
        self.feat_dim = feat_dim
        self.l2 = params["safety_risk_l2"]
        self.min_l2 = params["safety_min_l2"]
        self.bias_l2 = params["safety_bias_l2"]
        self.newton_steps = params["safety_fit_newton_steps"]
        self.step_scales = params["safety_fit_step_scales"]
        self.step_tol = params["safety_fit_step_tol"]
        self.loss_tol = params["safety_fit_loss_tol"]
        self.feature_clip = params["safety_feature_clip"]
        self.logit_clip = params["safety_logit_clip"]
        self.min_feature_std = params["safety_min_feature_std"]
        self.ready = False  # set by the first successful fit; predictions are 0 until then
        self.mu = np.zeros(feat_dim, dtype=np.float32)
        self.sd = np.ones(feat_dim, dtype=np.float32)
        self.w = np.zeros(feat_dim, dtype=np.float32)
        self.b = 0.0

    def predict(self, feat: np.ndarray) -> float:
        if not self.ready:
            return 0.0
        x = zero_nonfinite(np.asarray(feat, dtype=np.float64))
        z_vec = np.clip((x - self.mu) / self.sd, -self.feature_clip, self.feature_clip)
        z = clamp(float(np.dot(z_vec, self.w) + self.b), -self.logit_clip, self.logit_clip)
        return float(1.0 / (1.0 + math.exp(-z)))

    def predict_batch(self, feats: np.ndarray) -> np.ndarray:
        if not self.ready or len(feats) == 0:
            return np.zeros(len(feats), dtype=np.float32)
        feature_clip = np.float32(self.feature_clip)
        logit_clip = np.float32(self.logit_clip)
        z_mat = np.clip((zero_nonfinite(feats) - self.mu) / self.sd, -feature_clip, feature_clip)
        z = np.clip(z_mat @ self.w + np.float32(self.b), -logit_clip, logit_clip)
        return (np.float32(1.0) / (np.float32(1.0) + np.exp(-z))).astype(np.float32)

    def fit(self, feats: np.ndarray, labels: np.ndarray) -> None:
        x_raw = zero_nonfinite(feats.astype(np.float64))
        mu = np.mean(x_raw, axis=0)
        sd = np.std(x_raw, axis=0)
        sd = np.where(sd > self.min_feature_std, sd, 1.0)
        x = np.clip((x_raw - mu) / sd, -self.feature_clip, self.feature_clip)
        x = np.column_stack([x, np.ones(len(x), dtype=np.float64)])

        # Each class gets half of the total weight, however few crash ticks there are
        n = float(len(labels))
        n_pos = float(np.count_nonzero(labels))
        sample_w = np.where(labels, 0.5 * n / n_pos, 0.5 * n / (n - n_pos))
        labels = labels.astype(np.float64)
        reg = np.full(self.feat_dim + 1, max(self.l2, self.min_l2), dtype=np.float64)
        reg[-1] = self.bias_l2

        def loss(theta: np.ndarray) -> float:
            z = np.clip(x @ theta, -self.logit_clip, self.logit_clip)
            data_loss = np.sum(sample_w * (np.logaddexp(0.0, z) - labels * z))
            return float(data_loss + 0.5 * np.sum(reg * theta * theta))

        # Newton steps, each halved until the loss stops rising
        theta = np.zeros(self.feat_dim + 1, dtype=np.float64)
        theta_loss = loss(theta)
        for _ in range(self.newton_steps):
            p = 1.0 / (1.0 + np.exp(-np.clip(x @ theta, -self.logit_clip, self.logit_clip)))
            grad = x.T @ (sample_w * (p - labels)) + reg * theta
            curvature = sample_w * p * (1.0 - p)
            hess = (x * curvature[:, None]).T @ x + np.diag(reg)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            accepted = False
            for scale in self.step_scales:
                candidate = theta - scale * step
                candidate_loss = loss(candidate)
                if math.isfinite(candidate_loss) and candidate_loss <= theta_loss + self.loss_tol:
                    theta, theta_loss = candidate, candidate_loss
                    accepted = True
                    break
            if not accepted or float(np.max(np.abs(step))) < self.step_tol:
                break

        self.mu = mu.astype(np.float32)
        self.sd = sd.astype(np.float32)
        self.w = theta[:-1].astype(np.float32)
        self.b = float(theta[-1])
        self.ready = True

    def state(self) -> dict:
        return {
            "safety_mu": self.mu,
            "safety_sd": self.sd,
            "safety_w": self.w,
            "safety_b": np.array(self.b),
            "safety_ready": np.array(int(self.ready)),
        }

    def load(self, data) -> None:
        if "safety_ready" not in data:
            return
        self.ready = bool(int(data["safety_ready"]))
        if "safety_mu" in data and len(data["safety_mu"]) == self.feat_dim:
            self.mu = np.asarray(data["safety_mu"], dtype=np.float32).copy()
        if "safety_sd" in data and len(data["safety_sd"]) == self.feat_dim:
            self.sd = np.asarray(data["safety_sd"], dtype=np.float32).copy()
        if "safety_w" in data and len(data["safety_w"]) == self.feat_dim:
            self.w = np.asarray(data["safety_w"], dtype=np.float32).copy()
        if "safety_b" in data:
            self.b = float(data["safety_b"])
