"""
Exact Grad-CAM for the LiteRT deployment, with no TensorFlow at serve time.

The model's head after the last conv layer is small and fixed:

    conv(ReLU) A -> MaxPool2x2 -> Flatten -> Dense(ReLU) -> Dense -> softmax

LiteRT gives us A (exported as a second model output by
scripts/export_tflite.py).  The head weights are saved next to the model in
head_weights.npz, so the gradient of a class logit with respect to A can be
computed here in numpy.  That is the same quantity tf.GradientTape returns,
just evaluated by hand.
"""
import numpy as np


class GradCamHead:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.W1, self.b1 = d["W1"].astype(np.float32), d["b1"].astype(np.float32)
        self.W2, self.b2 = d["W2"].astype(np.float32), d["b2"].astype(np.float32)

    def _pool(self, A):
        """2x2 / stride-2 max pool. Returns pooled map and the (first) argmax
        index inside each window, matching how TensorFlow routes gradients."""
        H, W, C = A.shape
        Hp, Wp = H // 2, W // 2
        win = A[: Hp * 2, : Wp * 2].reshape(Hp, 2, Wp, 2, C)
        win = win.transpose(0, 2, 4, 1, 3).reshape(Hp, Wp, C, 4)
        idx = win.argmax(axis=-1)
        pooled = np.take_along_axis(win, idx[..., None], axis=-1)[..., 0]
        return pooled, idx

    def logits(self, A):
        pooled, _ = self._pool(A)
        h = pooled.reshape(-1) @ self.W1 + self.b1
        return np.maximum(h, 0) @ self.W2 + self.b2

    def cam(self, A, class_index):
        """Grad-CAM heatmap at the resolution of A, scaled to [0, 1]."""
        H, W, C = A.shape
        pooled, idx = self._pool(A)
        Hp, Wp = pooled.shape[:2]
        h = pooled.reshape(-1) @ self.W1 + self.b1
        # d logit_c / d pooled : through Dense2, ReLU mask, Dense1
        g_pooled = (self.W1 @ ((h > 0) * self.W2[:, class_index])).reshape(Hp, Wp, C)
        # route through max-pool: only the argmax cell of each window gets gradient
        g_win = np.zeros((Hp, Wp, C, 4), dtype=np.float32)
        np.put_along_axis(g_win, idx[..., None], g_pooled[..., None], axis=-1)
        g = g_win.reshape(Hp, Wp, C, 2, 2).transpose(0, 3, 1, 4, 2).reshape(Hp * 2, Wp * 2, C)
        if g.shape[:2] != (H, W):                       # odd sizes: cropped border has no gradient
            g = np.pad(g, ((0, H - g.shape[0]), (0, W - g.shape[1]), (0, 0)))
        alpha = g.mean(axis=(0, 1))
        heat = np.maximum((A * alpha).sum(axis=-1), 0)
        return heat / (heat.max() + 1e-8)
