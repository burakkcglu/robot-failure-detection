"""Faz 1 duman testi: orijinal logpZO dedektörünün kısa eğitimi.

Repodaki UQ_baselines/logpZO/train.py ile aynı ağ, kayıp ve konvansiyon:
  - ağ: UQ_baselines/CFM/net_CFM.get_unet(in_dim)
  - veri: save_data.py çıktısı X (demo gözlemlerinin obs_encoder özellikleri),
    adjust_xshape ile (N, uzunluk, in_dim) biçimine getirilmiş
  - flow matching: t=0 veri, t=1 gürültü, v = gürültü - veri, zaman x100 ayrık
  - Adam, lr 1e-4, batch 128
Farklar: epoch sayısı parametre (repoda 200 sabit) ve çıktı yolu (results/smoke/).
third_party/ içinde hiçbir dosya değiştirilmez veya yazılmaz.

Kullanım (proje kökünden):
    bash colab/run.sh python colab/smoke_logpzo.py --task can --epochs 5
"""
import argparse
import pathlib
import sys
import time

import torch

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
FD_DIR = PROJECT_DIR / "third_party" / "FAIL-Detect"
sys.path[:0] = [str(FD_DIR), str(FD_DIR / "UQ_baselines"), str(FD_DIR / "UQ_baselines" / "CFM")]

import net_CFM  # noqa: E402  (UQ_baselines/CFM/net_CFM.py)
from data_loader import adjust_xshape  # noqa: E402  (UQ_baselines/data_loader.py)

IN_DIM = {"square": 10, "transport": 20, "tool_hang": 20, "can": 10}  # data_loader.py:22
TIME_SCALE = 100  # logpZO/train.py:63


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="can")
    parser.add_argument("--policy_type", default="flow", choices=["flow", "diffusion"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = FD_DIR / "data" / "outputs" / f"{args.task}_data_{args.policy_type}.pt"
    if not data_path.is_file():
        sys.exit(f"HATA: {data_path} yok. Önce smoke_test.sh'ın 'save' aşamasını çalıştırın.")
    data = torch.load(data_path)
    in_dim = IN_DIM[args.task]
    X = adjust_xshape(data["X"], in_dim)
    print(f"X ham: {tuple(data['X'].shape)}, UNet girdisi: {tuple(X.shape)}")

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X), batch_size=args.batch_size, shuffle=True)
    net = net_CFM.get_unet(in_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    losses = []
    start = time.time()
    for epoch in range(args.epochs):
        net.train()
        batch_losses = []
        for (x_batch,) in loader:
            x0 = x_batch.to(device)
            x1 = torch.randn_like(x0)
            v_true = x1 - x0
            t = torch.rand(len(x0), device=device).view(-1, *[1] * (x0.dim() - 1))
            x_t = x0 + t * v_true
            v_hat = net(x_t, (t.view(-1) * TIME_SCALE).long())
            loss = (v_hat - v_true).pow(2).mean()
            if torch.isnan(loss):
                sys.exit(f"HATA: epoch {epoch}'da kayıp NaN oldu.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        losses.append(sum(batch_losses) / len(batch_losses))
        print(f"epoch {epoch + 1}/{args.epochs}  kayıp {losses[-1]:.4f}  ({time.time() - start:.0f} s)",
              flush=True)

    out_dir = PROJECT_DIR / "results" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"logpzo_{args.task}_{args.policy_type}.ckpt"
    torch.save({"model": net.state_dict(), "in_dim": in_dim, "epochs": args.epochs,
                "losses": losses, "x_shape": tuple(X.shape)}, out)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
