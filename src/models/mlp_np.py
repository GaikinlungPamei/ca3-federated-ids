"""Tiny MLP in plain NumPy (no torch needed). Parameters live in ONE flat vector so that
federated aggregation is just a weighted sum of vectors. Architecture: in -> 64 -> 32 -> n_classes."""
import numpy as np


class MLP:
    def __init__(self, n_in, n_out, hidden=(64, 32), seed=0):
        self.sizes = [n_in, *hidden, n_out]
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        self.n_params = int(sum(np.prod(s) for s in self.shapes))
        rng = np.random.default_rng(seed)
        parts = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            parts += [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).ravel(), np.zeros(b)]
        self.w = np.concatenate(parts).astype(np.float32)

    def _unpack(self, w):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s)); out.append(w[i:i + n].reshape(s)); i += n
        return out

    def forward(self, w, X):
        p = self._unpack(w); acts = [X]; h = X
        for k in range(0, len(p) - 2, 2):
            h = np.maximum(h @ p[k] + p[k + 1], 0); acts.append(h)
        z = h @ p[-2] + p[-1]
        return z, acts

    def predict(self, w, X, bs=50_000):
        return np.concatenate([self.forward(w, X[i:i + bs])[0].argmax(1) for i in range(0, len(X), bs)])

    def grad(self, w, X, y):
        p = self._unpack(w); z, acts = self.forward(w, X)
        z = z - z.max(1, keepdims=True); e = np.exp(z); pr = e / e.sum(1, keepdims=True)
        n = len(y); d = pr; d[np.arange(n), y] -= 1; d /= n
        g = [None] * len(p)
        for k in range(len(p) - 2, -1, -2):
            g[k] = acts[k // 2].T @ d; g[k + 1] = d.sum(0)
            if k > 0:
                d = (d @ p[k].T) * (acts[k // 2] > 0)
        return np.concatenate([x.ravel() for x in g]).astype(np.float32)


def local_train(model, w0, X, y, epochs=1, lr=0.05, bs=256, mom=0.9, mu=0.0, rng=None, w_global=None):
    """SGD+momentum. mu>0 adds the FedProx proximal pull toward the global model."""
    w = w0.copy(); v = np.zeros_like(w); n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            g = model.grad(w, X[b], y[b])
            if mu > 0: g = g + mu * (w - w_global)
            v = mom * v + g; w = w - lr * v
    return w
