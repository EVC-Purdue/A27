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
        params,
        tanh_out=False,
        lr=0.0,
        weight_decay=0.0,
    ):
        # lr and weight_decay are only needed by the networks that are trained
        self.tanh_out = tanh_out
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = params["grad_clip"]
        self.adam_beta1 = params["adam_beta1"]
        self.adam_beta2 = params["adam_beta2"]
        self.adam_eps = params["adam_eps"]
        self.grad_norm_eps = params["grad_norm_eps"]
        self.layer_norm_eps = params["layer_norm_eps"]
        layer_norm = params["layer_norm"]
        output_init_range = params["output_init_range"]

        # Hidden layers are linear, optional layer norm, ReLU; the output layer is linear with optional tanh
        self.params = []  # every array of every layer in one list, the order they are saved in
        self.layers = []  # the slice of params that belongs to each layer
        self.is_weight = []  # True for the weight matrices, the only params weight decay applies to
        layer_sizes = list(zip(sizes, sizes[1:], strict=False))
        output_layer = len(layer_sizes) - 1
        for i, (n_in, n_out) in enumerate(layer_sizes):
            if i == output_layer:
                weight = rng.uniform(-output_init_range, output_init_range, (n_in, n_out))
            else:
                weight = rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out))
            layer = [weight.astype(np.float32), np.zeros(n_out, np.float32)]
            if layer_norm and i != output_layer:
                layer += [np.ones(n_out, np.float32), np.zeros(n_out, np.float32)]
            self.layers.append(slice(len(self.params), len(self.params) + len(layer)))
            self.params.extend(layer)
            self.is_weight.extend([True] + [False] * (len(layer) - 1))

        # Adam moment estimates and step count
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def __call__(self, x):
        return self.forward(x)[0]

    def forward(self, x):
        # Returns the output and the per-layer values backward() needs
        h = np.asarray(x, np.float32)
        cache = []
        for layer in self.layers[:-1]:
            h, layer_cache = self._hidden_forward(h, *self.params[layer])
            cache.append(layer_cache)
        weight, bias = self.params[self.layers[-1]]
        z = h @ weight + bias
        out = np.tanh(z) if self.tanh_out else z
        cache.append((h, out))
        return out, cache

    def backward(self, cache, grad_out):
        # Returns the gradient of every param and the gradient with respect to the input
        grads = [None] * len(self.params)
        g = np.asarray(grad_out, np.float32)
        h_in, out = cache[-1]
        if self.tanh_out:
            g = g * (np.float32(1.0) - out * out)
        weight = self.params[self.layers[-1]][0]
        grads[self.layers[-1]] = [h_in.T @ g, g.sum(axis=0)]
        g = g @ weight.T
        for layer, layer_cache in zip(reversed(self.layers[:-1]), reversed(cache[:-1]), strict=True):
            grads[layer], g = self._hidden_backward(g, layer_cache, *self.params[layer])
        return grads, g

    def _hidden_forward(self, h_in, weight, bias, gain=None, shift=None):
        z = h_in @ weight + bias
        if gain is None:
            return np.maximum(z, np.float32(0.0)), (h_in, z > 0.0, None, None)
        mean = z.mean(axis=-1, keepdims=True)
        var = np.mean(np.square(z - mean), axis=-1, keepdims=True)
        inv_std = (1.0 / np.sqrt(var + np.float32(self.layer_norm_eps))).astype(np.float32)
        z_norm = (z - mean) * inv_std
        y = z_norm * gain + shift
        return np.maximum(y, np.float32(0.0)), (h_in, y > 0.0, z_norm, inv_std)

    @staticmethod
    def _hidden_backward(g, layer_cache, weight, bias, gain=None, shift=None):
        h_in, relu_on, z_norm, inv_std = layer_cache
        dy = g * relu_on
        if gain is None:
            return [h_in.T @ dy, dy.sum(axis=0)], dy @ weight.T
        dz_norm = dy * gain
        dz_norm_mean = dz_norm.mean(axis=-1, keepdims=True)
        dz_norm_proj = np.mean(dz_norm * z_norm, axis=-1, keepdims=True)
        dz = inv_std * (dz_norm - dz_norm_mean - z_norm * dz_norm_proj)
        grads = [h_in.T @ dz, dz.sum(axis=0), np.sum(dy * z_norm, axis=0), np.sum(dy, axis=0)]
        return grads, dz @ weight.T

    def apply(self, grads):
        # One AdamW step, with the gradient clipped to grad_clip in global norm
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
        if not math.isfinite(norm):
            return
        clip_scale = np.float32(min(1.0, self.grad_clip / (norm + self.grad_norm_eps)))
        self.t += 1
        m_correction = np.float32(1.0 - self.adam_beta1**self.t)
        v_correction = np.float32(1.0 - self.adam_beta2**self.t)
        lr = np.float32(self.lr)
        decay = np.float32(self.weight_decay)
        for p, g, m, v, is_weight in zip(self.params, grads, self.m, self.v, self.is_weight, strict=True):
            g = g * clip_scale
            m *= np.float32(self.adam_beta1)
            m += np.float32(1.0 - self.adam_beta1) * g
            v *= np.float32(self.adam_beta2)
            v += np.float32(1.0 - self.adam_beta2) * (g * g)
            if decay > 0.0 and is_weight:
                p *= np.float32(1.0) - lr * decay
            p -= lr * (m / m_correction) / (np.sqrt(v / v_correction) + np.float32(self.adam_eps))

    def copy_from(self, other):
        for p, q in zip(self.params, other.params, strict=True):
            p[...] = q

    def soft_update(self, other, tau):
        # Moves every param a fraction tau of the way to other's
        keep = np.float32(1.0 - tau)
        tau = np.float32(tau)
        for p, q in zip(self.params, other.params, strict=True):
            p *= keep
            p += tau * q

    def state(self, prefix, weights_only=False):
        # Arrays to save under `prefix`; weights_only leaves out the optimizer state
        out = {f"{prefix}.p{i}": p for i, p in enumerate(self.params)}
        if not weights_only:
            out.update({f"{prefix}.m{i}": m for i, m in enumerate(self.m)})
            out.update({f"{prefix}.v{i}": v for i, v in enumerate(self.v)})
            out[f"{prefix}.t"] = np.array(self.t)
        return out

    def load(self, data, prefix, weights_only=False):
        has_optimizer = not weights_only and f"{prefix}.t" in data
        for i, p in enumerate(self.params):
            p[...] = data[f"{prefix}.p{i}"]
            if has_optimizer:
                self.m[i][...] = data[f"{prefix}.m{i}"]
                self.v[i][...] = data[f"{prefix}.v{i}"]
        if has_optimizer:
            self.t = int(data[f"{prefix}.t"])
