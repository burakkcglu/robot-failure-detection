"""Karşılaştırma yöntemleri (FAIL-Detect'teki ağlarla).

  RND             aksiyon ve son 2 gözlemle: eğitilen ağ, rastgele dondurulmuş ağın çıktısını taklit eder;
                  taklit hatası büyükse girdi tanıdık değildir (UQ_baselines/RND).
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
