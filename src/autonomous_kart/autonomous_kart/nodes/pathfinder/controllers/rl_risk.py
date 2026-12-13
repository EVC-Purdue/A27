"""Logistic regression that scores how closely a tick resembles the ticks recorded before past crashes.

https://github.com/EVC-Purdue/A27/issues/36
"""

import numpy as np


def zero_nonfinite(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


class CrashRiskModel:
    def __init__(self, num_features: int, params: dict):
        self.l2 = params["risk_l2"]
        self.newton_steps = params["risk_fit_newton_steps"]
        self.backtracks = params["risk_fit_backtracks"]
        self.feature_clip = params["risk_feature_clip"]
        self.ready = False  # False until the first fit; predictions are 0 until then
        self.mean = np.zeros(num_features, dtype=np.float32)
        self.std = np.ones(num_features, dtype=np.float32)
        self.weights = np.zeros(num_features, dtype=np.float32)
        self.bias = 0.0

    def predict(self, features: np.ndarray) -> np.ndarray:
        # Crash probability for one feature vector or for each row of a batch
        if not self.ready:
            return np.zeros(np.shape(features)[:-1], dtype=np.float32)
        standardized = (zero_nonfinite(features) - self.mean) / self.std
        standardized = np.clip(standardized, -self.feature_clip, self.feature_clip)
        return sigmoid(standardized @ self.weights + self.bias).astype(np.float32)

    def fit(self, features: np.ndarray, crashed: np.ndarray) -> None:
        features = zero_nonfinite(features.astype(np.float64))
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        std = np.where(std > 0.0, std, 1.0)
        x = np.clip((features - mean) / std, -self.feature_clip, self.feature_clip)
        x = np.column_stack([x, np.ones(len(x))])

        # Crash ticks and clean ticks each get half of the total weight, however few crash ticks there are
        num_crashed = np.count_nonzero(crashed)
        sample_weight = np.where(crashed, 0.5 / num_crashed, 0.5 / (len(crashed) - num_crashed)) * len(crashed)
        y = crashed.astype(np.float64)
        l2 = np.full(x.shape[1], self.l2)
        l2[-1] = 0.0  # the bias is not regularized

        def loss(theta):
            z = x @ theta
            return np.sum(sample_weight * (np.logaddexp(0.0, z) - y * z)) + 0.5 * np.sum(l2 * theta * theta)

        # Newton's method; a step that raises the loss is halved up to `backtracks` times
        theta = np.zeros(x.shape[1])
        theta_loss = loss(theta)
        for _ in range(self.newton_steps):
            p = sigmoid(x @ theta)
            gradient = x.T @ (sample_weight * (p - y)) + l2 * theta
            hessian = (x * (sample_weight * p * (1.0 - p))[:, None]).T @ x + np.diag(l2)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                break
            for _ in range(self.backtracks):
                if loss(theta - step) <= theta_loss:
                    break
                step = 0.5 * step
            else:
                break
            theta = theta - step
            theta_loss = loss(theta)

        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.weights = theta[:-1].astype(np.float32)
        self.bias = float(theta[-1])
        self.ready = True

    def state(self) -> dict:
        return {
            "risk_mean": self.mean,
            "risk_std": self.std,
            "risk_weights": self.weights,
            "risk_bias": np.array(self.bias),
            "risk_ready": np.array(self.ready),
        }

    def load(self, data) -> None:
        self.mean = data["risk_mean"]
        self.std = data["risk_std"]
        self.weights = data["risk_weights"]
        self.bias = float(data["risk_bias"])
        self.ready = bool(data["risk_ready"])
