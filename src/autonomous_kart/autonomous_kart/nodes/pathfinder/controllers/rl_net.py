"""Small NumPy MLP with LayerNorm and AdamW for the RL controller's actor and critic ensemble.

https://github.com/EVC-Purdue/A27/issues/36
"""

import math

import numpy as np


class Mlp:
    def __init__(
        self,
        sizes,
        rng,
        tanh_out=False,
        lr=3e-4,
        grad_clip=10.0,
        layer_norm=True,
        weight_decay=0.0,
    ):
        self.sizes = list(sizes)
        self.tanh_out = tanh_out
        self.lr = float(lr)
        self.grad_clip = float(grad_clip)
        self.layer_norm = bool(layer_norm)
        self.weight_decay = float(weight_decay)
        self.n_layers = len(self.sizes) - 1
        self.params = []
        self.is_weight = []
        for i, (a, b) in enumerate(zip(self.sizes, self.sizes[1:], strict=False)):
            last = i == self.n_layers - 1
            if last:
                w = rng.uniform(-3e-3, 3e-3, (a, b)).astype(np.float32)
            else:
                w = rng.normal(0.0, np.sqrt(2.0 / a), (a, b)).astype(np.float32)
            self.params.extend([w, np.zeros(b, np.float32)])
            self.is_weight.extend([True, False])
            if self.layer_norm and not last:
                self.params.extend([np.ones(b, np.float32), np.zeros(b, np.float32)])
                self.is_weight.extend([False, False])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        h = np.asarray(x, np.float32)
        cache = []
        p_idx = 0
        for i in range(self.n_layers):
            last = i == self.n_layers - 1
            w, b = self.params[p_idx], self.params[p_idx + 1]
            p_idx += 2
            h_in = h
            z = h_in @ w + b
            if not last:
                if self.layer_norm:
                    g, beta = self.params[p_idx], self.params[p_idx + 1]
                    p_idx += 2
                    mean = z.mean(axis=-1, keepdims=True)
                    var = np.mean((z - mean) ** 2, axis=-1, keepdims=True)
                    inv_std = (1.0 / np.sqrt(var + np.float32(1e-5))).astype(np.float32)
                    x_hat = (z - mean) * inv_std
                    y = x_hat * g + beta
                    h = np.maximum(y, np.float32(0.0))
                    cache.append((h_in, x_hat, inv_std, y > 0.0))
                else:
                    h = np.maximum(z, np.float32(0.0))
                    cache.append((h_in, z > 0.0))
            else:
                h = np.tanh(z) if self.tanh_out else z
                cache.append((h_in, h))
        return h, cache

    def __call__(self, x):
        return self.forward(x)[0]

    def backward(self, cache, grad_out):
        g = np.asarray(grad_out, np.float32)
        grads = [None] * len(self.params)
        # Map each layer to its starting parameter index
        starts = []
        p_idx = 0
        for i in range(self.n_layers):
            starts.append(p_idx)
            p_idx += 4 if (self.layer_norm and i < self.n_layers - 1) else 2

        for i in reversed(range(self.n_layers)):
            last = i == self.n_layers - 1
            s = starts[i]
            w = self.params[s]
            if last:
                h_in, h_out = cache[i]
                if self.tanh_out:
                    g = g * (np.float32(1.0) - h_out * h_out)
                grads[s] = h_in.T @ g
                grads[s + 1] = g.sum(axis=0)
                g = g @ w.T
            elif self.layer_norm:
                h_in, x_hat, inv_std, mask = cache[i]
                gamma = self.params[s + 2]
                dy = g * mask
                grads[s + 2] = np.sum(dy * x_hat, axis=0)
                grads[s + 3] = np.sum(dy, axis=0)
                dx_hat = dy * gamma
                dx_mean = dx_hat.mean(axis=-1, keepdims=True)
                dx_xhat_mean = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
                dz = inv_std * (dx_hat - dx_mean - x_hat * dx_xhat_mean)
                grads[s] = h_in.T @ dz
                grads[s + 1] = dz.sum(axis=0)
                g = dz @ w.T
            else:
                h_in, mask = cache[i]
                dz = g * mask
                grads[s] = h_in.T @ dz
                grads[s + 1] = dz.sum(axis=0)
                g = dz @ w.T
        return grads, g

    def apply(self, grads):
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
        if not math.isfinite(norm):
            return
        scale = np.float32(min(1.0, self.grad_clip / (norm + 1e-12)))
        self.t += 1
        b1_corr = np.float32(1.0 - 0.9**self.t)
        b2_corr = np.float32(1.0 - 0.999**self.t)
        lr = np.float32(self.lr)
        wd = np.float32(self.weight_decay)
        for p, g, m, v, is_w in zip(self.params, grads, self.m, self.v, self.is_weight, strict=True):
            gs = g * scale
            m *= np.float32(0.9)
            m += np.float32(0.1) * gs
            v *= np.float32(0.999)
            v += np.float32(0.001) * (gs * gs)
            if wd > 0.0 and is_w:
                p *= np.float32(1.0) - lr * wd
            p -= lr * (m / b1_corr) / (np.sqrt(v / b2_corr) + np.float32(1e-8))

    def copy_from(self, other):
        for p, q in zip(self.params, other.params, strict=True):
            p[...] = q

    def soft_update(self, other, tau):
        t = np.float32(tau)
        om = np.float32(1.0 - tau)
        for p, q in zip(self.params, other.params, strict=True):
            p *= om
            p += t * q

    def state(self, prefix, weights_only=False):
        out = {f"{prefix}.p{i}": p for i, p in enumerate(self.params)}
        if not weights_only:
            out.update({f"{prefix}.m{i}": m for i, m in enumerate(self.m)})
            out.update({f"{prefix}.v{i}": v for i, v in enumerate(self.v)})
            out[f"{prefix}.t"] = np.array(self.t)
        return out

    def load(self, data, prefix, weights_only=False):
        has_opt = (not weights_only) and (f"{prefix}.t" in data)
        for i, p in enumerate(self.params):
            p[...] = data[f"{prefix}.p{i}"]
            if has_opt:
                self.m[i][...] = data[f"{prefix}.m{i}"]
                self.v[i][...] = data[f"{prefix}.v{i}"]
        if has_opt:
            self.t = int(data[f"{prefix}.t"])
