"""Kaydedilmiş rollout'lardan dedektör girdisi.

Bir rollout iki diziden oluşur (Q: sorgu sayısı, K: aksiyon örneği sayısı):
  hist    (Q, 8, 137)     her sorguda son 8 simülatör adımının gözlem vektörü, eskiden yeniye
  actions (Q, K, 16, 10)  policy'nin normalize uzaydaki aksiyon tahminleri

Varyantlar:
  base  son 2 gözlem
  A     son 2 gözlem + aksiyon örneği
  T     son 2 gözlem + önceki 6 gözlem (görsel kısma PCA)
  S     son 2 gözlem + 8 gözlemin GRU özeti
  HA    T + aksiyon örneği (önerideki isteğe bağlı varyant: T ve S'den iyi olanı, aksiyonla)

Bütün istatistikler (standardizasyon, PCA, GRU) yalnızca fit rollout'larından öğrenilir.
"""
import numpy as np
import torch
from torch import nn

OBS_DIM, HISTORY, ROW = 137, 8, 10
# flow_unet_hybrid_image_policy.py, self.slices['square']: iki kamera ve robot durumu
VISUAL = np.r_[0:64, 71:135]
PROPRIO = np.r_[64:71, 135:137]
VARIANTS = ("base", "A", "T", "S", "HA")
WITH_ACTIONS = ("A", "HA")
WITH_HISTORY = ("T", "S", "HA")


class Standardizer:
    """clip verilirse standardize değerler [-clip, clip] aralığında tutulur: fit verisinde neredeyse hep 0
    olan görsel boyutlar (std ~0.001) küçük bir oynamada onlarca std'ye çıkıp skoru tek başına belirlemesin."""
    def __init__(self, clip=None):
        self.clip = clip

    def fit(self, x):
        self.mean, std = x.mean(0), x.std(0)
        self.std = np.where(std < 1e-4, 1.0, std)      # neredeyse sabit boyutlar şişirilmez
        return self

    def __call__(self, x):
        z = (x - self.mean) / self.std
        return z if self.clip is None else np.clip(z, -self.clip, self.clip)


class PCA:
    def __init__(self, n):
        self.n = n

    def fit(self, x):
        self.mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.components = vt[:self.n]
        return self

    def __call__(self, x):
        return (x - self.mean) @ self.components.T


def step_sequence(hist):
    """Sorgu pencerelerinden adım adım gözlem dizisi: adım 0, 1, ..., 8(Q-1).
    Sorgular arası 8 adım ve pencere 8 adım olduğu için pencereler uç uca eklenir."""
    return np.concatenate([hist[0, -1:], hist[1:].reshape(-1, hist.shape[-1])])


class GRUEncoder(nn.Module):
    """Sonraki gözlemi tahmin ederek (öz-denetimli) eğitilen, sonra dondurulan özetleyici."""

    def __init__(self, hidden=64, seed=0, epochs=30, batch=256, lr=1e-3, device="cpu", clip=None):
        super().__init__()
        self.seed, self.epochs, self.batch, self.lr, self.device = seed, epochs, batch, lr, device
        self.clip = clip
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.gru = nn.GRU(OBS_DIM, hidden, batch_first=True)
            self.head = nn.Linear(hidden, OBS_DIM)
        self.to(device)

    def fit(self, hists):
        self.norm = Standardizer(self.clip).fit(np.concatenate([step_sequence(h) for h in hists]))
        xs, ys = [], []
        for h in hists:
            seq = self.norm(step_sequence(h)).astype(np.float32)
            padded = np.concatenate([np.repeat(seq[:1], HISTORY - 1, 0), seq])
            win = np.lib.stride_tricks.sliding_window_view(padded, HISTORY, axis=0).transpose(0, 2, 1)
            xs.append(win[:-1])
            ys.append(seq[1:])
        x = torch.from_numpy(np.concatenate(xs)).to(self.device)
        y = torch.from_numpy(np.concatenate(ys)).to(self.device)
        gen = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.losses = []
        for _ in range(self.epochs):
            total = 0.0
            for idx in torch.randperm(len(x), generator=gen).split(self.batch):
                idx = idx.to(self.device)
                loss = (self.head(self.gru(x[idx])[1][-1]) - y[idx]).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.losses.append(total / len(x))
        self.requires_grad_(False)
        return self

    @torch.no_grad()
    def encode(self, hist):
        x = torch.from_numpy(self.norm(hist).astype(np.float32)).to(self.device)
        return self.gru(x)[1][-1].cpu().numpy()


def _rows(x):
    """(N, d) -> (N, ceil(d/10), 10), sonu sıfırla doldurulur."""
    return np.pad(x, ((0, 0), (0, -x.shape[1] % ROW))).reshape(len(x), -1, ROW)


class FeatureBuilder:
    def __init__(self, variant, n_pca=64, gru=None, clip=None):
        if variant not in VARIANTS:
            raise ValueError(f"Bilinmeyen varyant: {variant}")
        if variant == "S" and gru is None:
            raise ValueError("S varyantı eğitilmiş bir GRUEncoder ister")
        self.variant, self.n_pca, self.gru, self.clip = variant, n_pca, gru, clip

    def fit(self, rollouts):
        hist = np.concatenate([r["hist"] for r in rollouts]).astype(np.float64)
        self.recent_norm = Standardizer(self.clip).fit(hist[:, -2:].reshape(len(hist), -1))
        if self.variant in WITH_ACTIONS:
            act = np.concatenate([r["actions"] for r in rollouts]).astype(np.float64)
            self.action_norm = Standardizer(self.clip).fit(act.reshape(-1, act.shape[-2] * act.shape[-1]))
        if self.variant in ("T", "HA"):
            self.pca = PCA(self.n_pca).fit(hist[:, :-2, VISUAL].reshape(len(hist), -1))
        if self.variant in WITH_HISTORY:
            self.context_norm = Standardizer(self.clip).fit(self._context(hist))
        return self

    def _context(self, hist):
        if self.variant == "S":
            return self.gru.encode(hist)
        old = hist[:, :-2]
        return np.concatenate([self.pca(old[:, :, VISUAL].reshape(len(hist), -1)),
                               old[:, :, PROPRIO].reshape(len(hist), -1)], axis=1)

    def transform(self, rollout):
        """(Q, K ya da 1, L, 10) float32; L her zaman 4'ün katı (UNet şartı)."""
        hist = np.asarray(rollout["hist"], np.float64)
        if hist.shape[1:] != (HISTORY, OBS_DIM):
            raise ValueError(f"hist şekli (Q, {HISTORY}, {OBS_DIM}) olmalı: {hist.shape}")
        q = len(hist)
        x = _rows(self.recent_norm(hist[:, -2:].reshape(q, -1)))
        if self.variant in WITH_HISTORY:
            x = np.concatenate([x, _rows(self.context_norm(self._context(hist)))], axis=1)
        x = x[:, None]
        if self.variant in WITH_ACTIONS:
            act = np.asarray(rollout["actions"], np.float64)
            k = act.shape[1]
            act = self.action_norm(act.reshape(q * k, -1)).reshape(q, k, -1, ROW)
            x = np.concatenate([np.repeat(x, k, axis=1), act], axis=2)
        return np.pad(x, ((0, 0), (0, 0), (0, -x.shape[2] % 4), (0, 0))).astype(np.float32)
