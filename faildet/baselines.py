"""Karşılaştırma yöntemleri (FAIL-Detect'teki ağlarla).

  RND             aksiyon ve son 2 gözlemle: eğitilen ağ, rastgele dondurulmuş ağın çıktısını taklit eder;
                  taklit hatası büyükse girdi tanıdık değildir (UQ_baselines/RND).
  PCAKMeans       gözlemin PCA uzayında en yakın k-means merkezine uzaklığı (UQ_baselines/PCA_kmeans):
                  55 bileşen, 64 küme, standardizasyon yok. Yazarların kodunda test girdisi PCA'ya
                  ortalaması çıkarılmadan sokuluyor; burada fit'teki gibi çıkarılır.
  demo_input      yazarların logpZO'sunun girdisi: son 2 gözlem, standardizasyon yok
                  (UQ_baselines/data_loader.py, adjust_xshape). Ağ ve eğitim FlowDetector ile aynı.
"""
import importlib.util
import sys

import numpy as np
import torch

from faildet.detector import FAIL_DETECT

COND_DIM, ACTION_DIM = 274, 10


def recent(hist):
    """(Q, 8, 137) -> (Q, 274): policy'nin koşullandığı son 2 gözlem (global_cond)."""
    return np.asarray(hist, np.float32)[:, -2:].reshape(len(hist), -1)


def demo_input(cond):
    """(N, 274) -> (N, 1, 28, 10), sonu sıfırla doldurulur."""
    return np.pad(cond, ((0, 0), (0, 280 - cond.shape[1]))).reshape(len(cond), 1, 28, 10).astype(np.float32)


class PCAKMeans:
    def __init__(self, seed, n_components=55, n_clusters=64, iters=100):
        self.seed, self.n_components, self.n_clusters, self.iters = seed, n_components, n_clusters, iters

    def fit(self, x):
        """x: (N, d). k-means++ başlangıcı ve Lloyd adımları, seed ile tekrarlanabilir."""
        x = np.asarray(x, np.float64)
        self.mean = x.mean(0)
        self.components = np.linalg.svd(x - self.mean, full_matrices=False)[2][:self.n_components]
        z = self.embed(x)
        rng = np.random.default_rng(self.seed)
        centers = [z[rng.integers(len(z))]]
        for _ in range(1, min(self.n_clusters, len(z))):
            d = ((z[:, None] - np.array(centers)[None]) ** 2).sum(-1).min(1)
            if d.sum() == 0:                                     # bütün noktalar zaten bir merkezde
                break
            centers.append(z[rng.choice(len(z), p=d / d.sum())])
        centers = np.array(centers)
        for _ in range(self.iters):
            label = self._dist(z, centers).argmin(1)
            new = np.array([z[label == k].mean(0) if (label == k).any() else centers[k] for k in range(len(centers))])
            if np.allclose(new, centers):
                break
            centers = new
        self.centers = centers
        return self

    def embed(self, x):
        return (np.asarray(x, np.float64) - self.mean) @ self.components.T

    @staticmethod
    def _dist(z, centers):
        return np.sqrt(np.maximum((z ** 2).sum(1)[:, None] - 2 * z @ centers.T + (centers ** 2).sum(1)[None], 0))

    def score(self, x):
        """(Q, d) -> (Q, 1)"""
        return self._dist(self.embed(x), self.centers).min(1, keepdims=True).astype(np.float32)


def _rnd_policy():
    if str(FAIL_DETECT) not in sys.path:
        sys.path.insert(0, str(FAIL_DETECT))
    spec = importlib.util.spec_from_file_location("fail_detect_rnd", FAIL_DETECT / "UQ_baselines" / "RND" / "net.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RNDPolicy(ACTION_DIM, COND_DIM)


class RNDDetector:
    def __init__(self, seed, device="cpu"):
        self.seed, self.device = seed, torch.device(device)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = _rnd_policy().to(self.device)

    def fit(self, cond, actions, epochs=200, batch=128, lr=1e-4):
        """cond: (N, 274), actions: (N, K, 16, 10). FlowDetector gibi her epoch'ta sorgu başına bir örnek."""
        cond, actions = (torch.as_tensor(x, dtype=torch.float32) for x in (cond, actions))
        gen = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.Adam(self.net.predictor.parameters(), lr=lr)
        self.net.train()
        self.losses = []
        for epoch in range(epochs):
            total = 0.0
            pick = torch.randint(actions.shape[1], (len(cond),), generator=gen)
            for idx in torch.randperm(len(cond), generator=gen).split(batch):
                loss = self.net(actions[idx, pick[idx]].to(self.device), cond[idx].to(self.device)).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Kayıp NaN/Inf (epoch {epoch})")
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.losses.append(total / len(cond))
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, cond, actions, batch=512):
        """(Q, 274), (Q, K, 16, 10) -> (Q, K)"""
        q, k = actions.shape[:2]
        c = torch.as_tensor(cond, dtype=torch.float32).repeat_interleave(k, 0)
        a = torch.as_tensor(actions, dtype=torch.float32).flatten(0, 1)
        out = [self.net(y.to(self.device), x.to(self.device)).sum(1).cpu() for x, y in zip(c.split(batch), a.split(batch))]
        return torch.cat(out).view(q, k).numpy()
