"""train.py — 載入資料並訓練模型

用法：
    python train.py --data_root <資料夾> --mode contour --out runs/contour
    python train.py --data_root <資料夾> --mode region  --out runs/region

每一輪做的事：
  1. 用訓練集更新模型，記下訓練損失。
  2. 用驗證集算驗證損失。
  3. 用驗證集前 --val_metric_n 張算物件層級的指標（PQ、計數誤差…）。
  4. 驗證集 PQ 最高的那一輪存成 best.pt。測試集在這裡完全不會被讀到。

輸出（都在 --out 資料夾）：
    best.pt / last.pt   模型
    history.json        每一輪的損失和指標
    loss_curve.png      訓練損失、驗證損失的曲線
    config.json         這次訓練用的超參數
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from dataset import CocoCache
from eval import PP_DEFAULT, evaluate
from loss import SegLoss
from model import build_model


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="contour", choices=["contour", "region"])
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--no_pretrained", action="store_true")
    # 邊界圖怎麼定義
    ap.add_argument("--neigh", type=int, default=4, choices=[4, 8], help="邊界定義：四鄰域或八鄰域")
    ap.add_argument("--bd_width", type=int, default=1, help="邊界線加粗到幾格（1 = 不加粗）")
    # 損失
    ap.add_argument("--w_bd", type=float, default=10.0, help="邊界正樣本的權重")
    ap.add_argument("--w_fg", type=float, default=1.0, help="前景正樣本的權重")
    ap.add_argument("--dice", type=float, default=0.0, help="邊界 Dice 損失的比重（0 = 不用）")
    # 訓練
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300, help="前幾步把學習率從 0 慢慢拉上來")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--aug", action="store_true", help="資料增強：隨機縮放裁切＋顏色抖動（預設只有左右翻轉）。只會放大物件")
    ap.add_argument("--aug2", action="store_true",
                    help="12/19 雙向縮放增強：物件放大或縮小（0.6～1.6 倍取景）＋顏色抖動；裁剩的碎片不計分")
    # 12/18 小物件實驗
    ap.add_argument("--cache", default="cache", help="快取資料夾：cache（512）或 cache640（640）")
    ap.add_argument("--size_w", type=float, default=0.0,
                    help="小物件加權的參考面積（例如 4096 = 64×64；0 = 不用）")
    ap.add_argument("--size_wmax", type=float, default=10.0, help="小物件加權的上限")
    ap.add_argument("--contact_w0", type=float, default=0.0, help="相黏處加權的 w0（U-Net 用 10；0 = 不用）")
    ap.add_argument("--contact_sigma", type=float, default=5.0, help="相黏處加權的 σ（像素）")
    ap.add_argument("--extra_train", action="store_true",
                    help="訓練集加上 train_extra（再 2 萬張，共 3 萬張；先跑 prepare_data.py --only train_extra）")
    ap.add_argument("--limit_train", type=int, default=0, help="只用前幾張訓練（小量測試用）")
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--val_metric_n", type=int, default=500, help="每輪用幾張驗證圖算物件指標")
    # 後處理（驗證時用）
    ap.add_argument("--conn", type=int, default=PP_DEFAULT["conn"], choices=[4, 8],
                    help="內部做連通元件時用四連通或八連通")
    ap.add_argument("--t_bd", type=float, default=PP_DEFAULT["t_bd"])
    return ap.parse_args(argv)


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["val"]["PQ"] for h in history], label="val PQ")
    ax[1].plot(ep, [h["val"]["F1@0.5"] for h in history], label="val F1@0.5")
    ax[1].plot(ep, [h["val"]["bF1"] for h in history], label="val boundary F1")
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main(argv=None):
    args = get_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    train_ds = CocoCache(args.data_root, "train", args.neigh, args.bd_width, train=True, limit=args.limit_train,
                         aug=args.aug, cache=args.cache, size_w=args.size_w, size_wmax=args.size_wmax,
                         contact_w0=args.contact_w0, contact_sigma=args.contact_sigma, aug2=args.aug2)
    if args.extra_train:  # 12/19：加大訓練集，train（1 萬）＋ train_extra（2 萬）
        extra_ds = CocoCache(args.data_root, "train_extra", args.neigh, args.bd_width, train=True,
                             aug=args.aug, cache=args.cache, size_w=args.size_w, size_wmax=args.size_wmax,
                             contact_w0=args.contact_w0, contact_sigma=args.contact_sigma, aug2=args.aug2)
        train_ds = ConcatDataset([train_ds, extra_ds])
    # 驗證集的損失不加權（各模型才比得了），標註一律用 512 的
    val_ds = CocoCache(args.data_root, "val", args.neigh, args.bd_width, limit=args.limit_val,
                       cache=args.cache, gt_cache="cache")
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, batch_size=args.bs, shuffle=False, **kw)

    model = build_model(args.mode, args.backbone, not args.no_pretrained).to(device)
    criterion = SegLoss(args.mode, args.w_fg, args.w_bd, args.dice)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(train_dl)

    def lr_at(step):  # 先暖身，再照 cosine 慢慢降到 0
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(total_steps - args.warmup, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=amp)

    pp = dict(PP_DEFAULT, conn=args.conn, t_bd=args.t_bd)
    cfg = dict(vars(args), pp=pp, train_images=len(train_ds), val_images=len(val_ds),
               params_M=sum(p.numel() for p in model.parameters()) / 1e6, device=str(device))
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(json.dumps(cfg, ensure_ascii=False))

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run, parts_sum, n = 0.0, {}, 0
        for batch in train_dl:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            v = batch["valid"].to(device, non_blocking=True)
            pw = batch["weight"].to(device, non_blocking=True) if (args.size_w or args.contact_w0) else None
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
            loss, parts = criterion(logits, y, v, pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            n += 1
            for k, val in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + val
        train_time = time.time() - t0

        val = evaluate(model, val_dl, args.mode, device, pp, criterion, args.val_metric_n, amp)
        row = {"epoch": epoch, "train_loss": run / n,
               "train_parts": {k: s / n for k, s in parts_sum.items()},
               "val_loss": val.pop("loss"), "val": val,
               "lr": sched.get_last_lr()[0], "train_sec": train_time, "epoch_sec": time.time() - t0}
        history.append(row)
        print(f"[{epoch:3d}/{args.epochs}] train {row['train_loss']:.4f}  val {row['val_loss']:.4f}  "
              f"PQ {val['PQ']:.4f}  F1 {val['F1@0.5']:.4f}  bF1 {val['bF1']:.4f}  "
              f"count_mae {val['count_mae']:.2f}  ({row['epoch_sec']:.0f}s)", flush=True)

        state = {"model": model.state_dict(), "cfg": dict(cfg, epoch=epoch), "val": val}
        torch.save(state, os.path.join(args.out, "last.pt"))
        if val["PQ"] > best:  # 只用驗證集挑模型
            best = val["PQ"]
            torch.save(state, os.path.join(args.out, "best.pt"))
            with open(os.path.join(args.out, "best_val.json"), "w", encoding="utf-8") as f:
                json.dump(dict(val, epoch=epoch), f, indent=2)
        with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        plot_curves(history, os.path.join(args.out, "loss_curve.png"))
    print(f"完成。驗證集最佳 PQ = {best:.4f}，模型在 {os.path.join(args.out, 'best.pt')}")


if __name__ == "__main__":
    main()
