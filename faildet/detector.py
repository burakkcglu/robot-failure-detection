"""Akış tabanlı anomali skoru (logpZO).

Ağ, kayıp ve skor FAIL-Detect ile aynıdır (UQ_baselines/logpZO/train.py, eval_load_baseline.py):
  t=0 veri, t=1 gürültü, hedef hız v = gürültü - veri
  skor = ||x + f(x, 0)||^2   (büyük skor: başarılı rollout'lara benzemiyor)
"""
import pathlib
import sys

import torch

FAIL_DETECT = pathlib.Path(__file__).resolve().parent.parent / "third_party" / "FAIL-Detect"


def make_unet(down_dims=(256, 512, 1024)):
    if str(FAIL_DETECT) not in sys.path:
        sys.path.insert(0, str(FAIL_DETECT))
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    return ConditionalUnet1D(input_dim=10, local_cond_dim=None, global_cond_dim=None,
                             diffusion_step_embed_dim=128, down_dims=list(down_dims),
                             kernel_size=5, n_groups=8, cond_predict_scale=False)


class FlowDetector:
    def __init__(self, seed, device="cpu", down_dims=(256, 512, 1024)):
        self.seed, self.device = seed, torch.device(device)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = make_unet(down_dims).to(self.device)

    def fit(self, x, epochs=200, batch=128, lr=1e-4):
        """x: (N, K, L, 10). Her epoch'ta her sorgunun K örneğinden biri rastgele seçilir; böylece
        aksiyonlu ve aksiyonsuz varyantlar aynı sayıda optimizasyon adımı görür."""
        x = torch.as_tensor(x, dtype=torch.float32)
        gen = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.net.train()
        self.losses = []
        for epoch in range(epochs):
            total = 0.0
            pick = torch.randint(x.shape[1], (len(x),), generator=gen)
            for idx in torch.randperm(len(x), generator=gen).split(batch):
                x0 = x[idx, pick[idx]]
                noise = torch.randn(x0.shape, generator=gen).to(self.device)
                t = torch.rand(len(x0), generator=gen).to(self.device)
                x0 = x0.to(self.device)
                v = noise - x0
                pred = self.net(x0 + t.view(-1, 1, 1) * v, (t * 100).long())
                loss = (pred - v).pow(2).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Kayıp NaN/Inf (epoch {epoch})")
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.losses.append(total / len(x))
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, x, batch=512):
        """x: (Q, K, L, 10) -> (Q, K) skorlar. Ana skor K üzerinden ortalamadır; [:, 0] tek örnek."""
        x = torch.as_tensor(x, dtype=torch.float32)
        out = []
        for b in x.flatten(0, 1).split(batch):
            b = b.to(self.device)
            z = b + self.net(b, torch.zeros(len(b), device=self.device))
            out.append(z.flatten(1).pow(2).sum(1).cpu())
        return torch.cat(out).view(x.shape[0], x.shape[1]).numpy()
