"""eval.py — 用訓練好的模型做推論與評估

用法：
    python eval.py --ckpt runs/contour/best.pt --data_root <資料夾> --split val
    python eval.py --ckpt runs/contour/best.pt --data_root <資料夾> --split val test --vis 30

規則：
- 推論完全不讀標註（後處理只吃模型輸出），標註只用來算分數。
- 所有圖都算進去，不會提早停止。
- 測試集只在最後才跑（要明確寫 --split test）；挑模型、調門檻一律用驗證集。

指標的意思寫在 metrics.py 最上面。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CocoCache, imwrite
from metrics import Evaluator
from model import build_model
from postprocess import extract_contours, to_instances
from visualize import panel

# 後處理的預設值（門檻只用驗證集調）
PP_DEFAULT = dict(t_fg=0.5, t_bd=0.5, conn=4, min_seed=8, min_area=64, max_grow=0, region_conn=8,
                  region_split="none", min_dist=10)


def labels_for(prob, mode, pp, gt_shape):
    """後處理，並把結果對齊標註的大小。

    門檻裡的面積（min_seed、min_area）一律用 512 圖的像素數表示。模型在比較大的圖上推論時
    （640 版），面積照比例放大；分完物件再用最近鄰縮回標註的大小，和 512 的標註比。
    """
    h, w = prob.shape[-2:]
    f = (h * w) / (gt_shape[0] * gt_shape[1])
    if f != 1:
        pp = dict(pp, min_seed=max(1, round(pp["min_seed"] * f)), min_area=round(pp["min_area"] * f))
    lab = to_instances(prob, mode, **pp)
    if lab.shape != tuple(gt_shape):
        ry = ((np.arange(gt_shape[0]) + 0.5) * h / gt_shape[0]).astype(int)  # 對齊像素中心
        rx = ((np.arange(gt_shape[1]) + 0.5) * w / gt_shape[1]).astype(int)
        lab = lab[ry][:, rx]
    return lab


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    # 12/18 以前訓練的模型，存檔裡寫著 max_grow=64（有 bug 的舊後處理）。拿掉，改用現在的預設（不設上限）。
    cfg.get("pp", {}).pop("max_grow", None)
    model = build_model(cfg["mode"], cfg["backbone"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def evaluate(model, loader, mode, device, pp, criterion=None, max_images=0, amp=True,
             vis_dir=None, vis_n=0):
    """跑完整個 loader。回傳 dict：有給 criterion 就含 loss，另含 metrics.py 的所有指標。

    max_images > 0 時，物件層級的指標只算前 max_images 張（訓練中途省時間用），
    損失還是算全部。
    """
    model.eval()
    ev = Evaluator()
    loss_sum, loss_n, seen, saved = 0.0, 0, 0, 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        if criterion is not None:
            loss, _ = criterion(logits, batch["target"].to(device), batch["valid"].to(device))
            loss_sum += loss.item() * len(x)
            loss_n += len(x)
        if max_images and seen >= max_images:
            continue
        prob = torch.sigmoid(logits.float()).cpu().numpy()
        inst = batch["inst"].numpy()
        for i in range(len(x)):
            if max_images and seen >= max_images:
                break
            lab = labels_for(prob[i], mode, pp, inst[i].shape)
            ev.update(inst[i], lab)
            if vis_dir and saved < vis_n and lab.shape == prob[i].shape[-2:]:
                raw = loader.dataset.load_raw(seen)[0]
                img = panel(raw, prob[i], extract_contours(lab), inst[i], mode)
                imwrite(os.path.join(vis_dir, f"{batch['id'][i]}.jpg"), img)
                saved += 1
            seen += 1
    out = ev.summary()
    if criterion is not None:
        out["loss"] = loss_sum / max(loss_n, 1)
    return out


@torch.no_grad()
def measure_time(model, dataset, mode, device, pp, n=200, warmup=10, amp=True):
    """一次一張，分開量「模型」和「後處理」各花多久（毫秒）。

    模型時間含 sigmoid；後處理時間含「搬到 CPU、分出物件、取出輪廓」。
    另外記錄輸出要存多少數字：輪廓要存的點數，對上遮罩要存的前景像素數。
    """
    model.eval()
    t_net, t_post, n_pts, n_pix, n_obj = [], [], [], [], []
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for i in range(min(len(dataset), n + warmup)):
        x = dataset[i]["image"][None].to(device)
        sync()
        t0 = time.perf_counter()
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            prob = torch.sigmoid(model(x).float())
        sync()
        t1 = time.perf_counter()
        p = prob[0].cpu().numpy()
        lab = labels_for(p, mode, pp, p.shape[-2:])  # 計時不含縮回 512，只放大面積門檻
        contours = extract_contours(lab)
        t2 = time.perf_counter()
        if i >= warmup:
            t_net.append((t1 - t0) * 1e3)
            t_post.append((t2 - t1) * 1e3)
            n_pts.append(sum(len(c) for cs in contours for c in cs))
            n_pix.append(int((lab > 0).sum()))
            n_obj.append(len(contours))
    return {
        "time_images": len(t_net),
        "net_ms": float(np.mean(t_net)), "post_ms": float(np.mean(t_post)),
        "total_ms": float(np.mean(t_net) + np.mean(t_post)),
        "contour_points_per_image": float(np.mean(n_pts)),
        "mask_pixels_per_image": float(np.mean(n_pix)),
        "objects_per_image": float(np.mean(n_obj)),
    }


@torch.no_grad()
def tune_postprocess(model, dataset, mode, device, pp, n=500, amp=True, verbose=True):
    """只用驗證集前 n 張，試幾組後處理門檻，回傳 PQ 最高的那組。

    12/18 審查後改成兩邊公平：
    - contour：先在前景門檻 0.5 下試 邊界門檻 t_bd × 種子最小面積 min_seed（7 × 7 組），
      再固定最好的那組，試前景門檻 t_fg（7 組）。門檻範圍 0.2–0.8（neon 建議放寬，
      因為邊界權重 1 或 20 的模型，最佳門檻會偏離 0.5）。
    - region ：前景門檻 t_fg（7 組）× 連通性 4／8，共 14 組。
    - region＋分水嶺：前景門檻 t_fg（7 組）× 山頂最小間距 min_dist（5、10、20），共 21 組。
    報分時要跳過這 n 張（main 的 --holdout），不然分數會偏樂觀。
    """
    model.eval()
    probs, insts = [], []
    for i in range(min(n, len(dataset))):
        item = dataset[i]
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            p = torch.sigmoid(model(item["image"][None].to(device)).float())[0]
        probs.append((p * 255).round().byte().cpu().numpy())  # 存成 0~255 省記憶體
        insts.append(item["inst"].numpy())

    rows = []

    def run(grid, base):
        for g in grid:
            cur = dict(base, **g)
            ev = Evaluator()
            for p, inst in zip(probs, insts):
                ev.update(inst, labels_for(p.astype(np.float32) / 255.0, mode, cur, inst.shape))
            s = ev.summary()
            rows.append(dict(g, PQ=s["PQ"], F1=s["F1@0.5"], count_mae=s["count_mae"]))
            if verbose:
                print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()},
                      flush=True)
        best = max(rows[-len(grid):], key=lambda r: r["PQ"])
        return {k: best[k] for k in grid[0]}

    ths = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    if mode == "contour":
        # 12/18：min_seed 原本最大試到 32，基準模型選在 32（格點邊緣）；加到 64 又全選 64，所以再加 128、256。
        best = run([dict(t_bd=t, min_seed=m) for t in ths for m in (4, 8, 16, 32, 64, 128, 256)], dict(pp, t_fg=0.5))
        best.update(run([dict(best, t_fg=t) for t in ths], pp))
    elif pp.get("region_split", "none") == "distance":
        best = run([dict(t_fg=t, min_dist=d) for t in ths for d in (5, 10, 20)], pp)
    else:
        best = run([dict(t_fg=t, region_conn=c) for t in ths for c in (4, 8)], pp)
    return best, rows


SHOW = ["PQ", "F1@0.5", "P@0.5", "R@0.5", "SQ", "F1@0.75", "fgIoU", "mIoU_largest", "mIoU_obj", "bF1",
        "count_mae", "count_acc", "count_bias", "count_mae_touch", "count_mae_apart",
        "R@0.5_small", "R@0.5_medium", "R@0.5_large"]


def print_metrics(title, m):
    print(f"\n== {title}（{m['images']} 張圖，標註 {m['n_gt']} 個物件，預測 {m['n_pred']} 個）")
    for k in SHOW:
        print(f"  {k:<18}{m[k]:.4f}")
    for k in ("net_ms", "post_ms", "total_ms", "contour_points_per_image", "mask_pixels_per_image"):
        if k in m:
            print(f"  {k:<26}{m[k]:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", nargs="+", default=["val"], choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="只用前幾張（0 = 全部）")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="", help="結果存哪（預設和 ckpt 同資料夾）")
    ap.add_argument("--vis", type=int, default=0, help="存幾張三連圖")
    ap.add_argument("--time_n", type=int, default=200, help="用幾張圖量時間（0 = 不量）")
    ap.add_argument("--tune", type=int, default=0,
                    help="先用驗證集前幾張調後處理門檻，結果存成 pp_tuned.json（0 = 不調）")
    ap.add_argument("--use_tuned", action="store_true", help="使用之前調好的 pp_tuned.json")
    ap.add_argument("--holdout", type=int, default=-1,
                    help="驗證集報分時跳過前幾張（預設 = --tune 的張數，避免用調參的圖報分）")
    ap.add_argument("--tag", default="", help="輸出檔名加的標記，例如 ws（region＋分水嶺）")
    for k, v in PP_DEFAULT.items():
        ap.add_argument(f"--{k}", type=type(v), default=None)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # 和訓練時一樣，計時才公平
    model, cfg = load_checkpoint(args.ckpt, device)
    pp = dict(PP_DEFAULT, **cfg.get("pp", {}))
    out_dir = args.out or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    cache_kw = dict(cache=cfg.get("cache", "cache"), gt_cache="cache")  # 640 的模型也用 512 的標註打分
    tuned_path = os.path.join(out_dir, f"pp_tuned{tag}.json")
    print(f"模型 {args.ckpt}（{cfg['mode']}，{cfg['backbone']}，第 {cfg.get('epoch', '?')} 輪）")
    pp.update({k: getattr(args, k) for k in PP_DEFAULT if getattr(args, k) is not None})
    if args.tune:  # 門檻只用驗證集調，測試集不參與
        print(f"用驗證集前 {args.tune} 張調後處理門檻：")
        val_ds = CocoCache(args.data_root, "val", cfg["neigh"], cfg["bd_width"], **cache_kw)
        best, rows = tune_postprocess(model, val_ds, cfg["mode"], device, pp, args.tune)
        with open(tuned_path, "w", encoding="utf-8") as f:
            json.dump({"best": best, "grid": rows}, f, indent=2)
        pp.update(best)
    elif args.use_tuned:
        pp.update(json.load(open(tuned_path, encoding="utf-8"))["best"])
    pp.update({k: getattr(args, k) for k in PP_DEFAULT if getattr(args, k) is not None})
    print("後處理設定", pp)

    holdout = args.holdout if args.holdout >= 0 else (args.tune or cfg.get("val_metric_n", 0))
    results = {}
    for split in args.split:
        skip = holdout if split == "val" else 0
        ds = CocoCache(args.data_root, split, cfg["neigh"], cfg["bd_width"], limit=args.limit, offset=skip, **cache_kw)
        if skip:
            print(f"驗證集跳過前 {skip} 張（挑模型、調門檻用過），用後 {len(ds)} 張報分")
        dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers)
        vis_dir = os.path.join(out_dir, f"vis_{split}{tag}") if args.vis else None
        if vis_dir:
            os.makedirs(vis_dir, exist_ok=True)
        m = evaluate(model, dl, cfg["mode"], device, pp, vis_dir=vis_dir, vis_n=args.vis)
        if args.time_n:
            m.update(measure_time(model, ds, cfg["mode"], device, pp, args.time_n))
        m["pp"] = pp
        m["skipped_first"] = skip
        print_metrics(split, m)
        results[split] = m
        with open(os.path.join(out_dir, f"metrics_{split}{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
    return results


if __name__ == "__main__":
    main()
