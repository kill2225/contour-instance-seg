"""ablation_study.py — 消融實驗

一次只改一個設定，其他都和基準一樣，看分數怎麼變。全部只用驗證集。

用法：
    python ablation_study.py --data_root <資料夾> --out runs/ablation --epochs 12
    python ablation_study.py --data_root <資料夾> --out runs/ablation --only base neigh8
    python ablation_study.py --data_root <資料夾> --out runs/ablation --table_only   # 只重新整理表格

基準（base）：contour 模式、四鄰域邊界、邊界權重 10、前景權重 1。

要訓練的組別（每組訓練一個模型）：
    A 邊界定義   ：neigh8（八鄰域）
    B 邊界權重   ：wbd1、wbd5、wbd20（對照基準的 10）。wbd1 = 完全不放大。
    C 前景權重   ：wfg2、wfg3（對照基準的 1）
    D 邊界粗細   ：width2（邊界線加粗到 2 格）
    E Dice 損失  ：dice（多加一項 Dice）
    R 對照組     ：region（只預測前景圖，沒有邊界圖）

不用重新訓練的組別（同一個模型，只改後處理）：
    連通元件用四連通或八連通（conn4／conn8），對 base 和 neigh8 各做一次。

已經跑完的組別會跳過（看 best.pt 在不在），所以中斷後重跑同一行指令就會接下去。
"""
import argparse
import json
import os
import subprocess
import sys

import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))

# 名稱: (說明, 相對於基準多加的 train.py 參數)
TRAIN_RUNS = {
    "base":   ("基準：contour、四鄰域、w_bd=10、w_fg=1", []),
    "neigh8": ("邊界定義改八鄰域", ["--neigh", "8"]),
    "wbd1":   ("邊界權重 1（不放大）", ["--w_bd", "1"]),
    "wbd5":   ("邊界權重 5", ["--w_bd", "5"]),
    "wbd20":  ("邊界權重 20", ["--w_bd", "20"]),
    "wfg2":   ("前景權重 2", ["--w_fg", "2"]),
    "wfg3":   ("前景權重 3", ["--w_fg", "3"]),
    "width2": ("邊界線加粗到 2 格", ["--bd_width", "2"]),
    "dice":   ("邊界多加 Dice 損失", ["--dice", "1"]),
    "region": ("對照組：只預測前景圖", ["--mode", "region"]),
}
# 只改後處理：(名稱, 用哪個模型, 連通性)
POST_RUNS = [("base", 4), ("base", 8), ("neigh8", 4), ("neigh8", 8)]

COLS = ["PQ", "F1@0.5", "SQ", "bF1", "fgIoU", "count_mae", "count_bias", "count_mae_touch", "count_mae_apart"]


def train_all(args, names):
    for name in names:
        out = os.path.join(args.out, name)
        if os.path.exists(os.path.join(out, "best.pt")) and os.path.exists(os.path.join(out, "done")):
            print(f"[跳過] {name} 已經跑完")
            continue
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--data_root", args.data_root,
               "--out", out, "--epochs", str(args.epochs), "--bs", str(args.bs),
               "--workers", str(args.workers), "--backbone", args.backbone,
               "--val_metric_n", str(args.val_metric_n)]
        if args.limit_train:
            cmd += ["--limit_train", str(args.limit_train)]
        if args.limit_val:
            cmd += ["--limit_val", str(args.limit_val)]
        cmd += TRAIN_RUNS[name][1]
        print(f"\n[訓練] {name}：{TRAIN_RUNS[name][0]}\n  {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=HERE)
        open(os.path.join(out, "done"), "w").close()


def eval_all(args, names):
    """每個模型在整個驗證集上重新評估一次（訓練時每輪只算前幾百張）。"""
    sys.path.insert(0, HERE)
    from dataset import CocoCache
    from eval import PP_DEFAULT, evaluate, load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    def run(name, tag, **pp_over):
        ckpt = os.path.join(args.out, name, "best.pt")
        if not os.path.exists(ckpt):
            return
        cache = os.path.join(args.out, name, f"val_full_{tag}.json")
        if os.path.exists(cache) and not args.re_eval:
            m = json.load(open(cache, encoding="utf-8"))
        else:
            model, cfg = load_checkpoint(ckpt, device)
            pp = dict(PP_DEFAULT, **cfg.get("pp", {}))
            pp.update(pp_over)
            ds = CocoCache(args.data_root, "val", cfg["neigh"], cfg["bd_width"], limit=args.limit_val)
            dl = DataLoader(ds, batch_size=args.bs, num_workers=args.workers)
            m = evaluate(model, dl, cfg["mode"], device, pp)
            m["epoch"] = cfg.get("epoch")
            json.dump(m, open(cache, "w", encoding="utf-8"), indent=2)
        rows.append((tag, m))

    for name in names:
        run(name, name)
    for name, conn in POST_RUNS:
        if name in names:
            run(name, f"{name}+conn{conn}", conn=conn)
    return rows


def write_table(args, rows):
    desc = {k: v[0] for k, v in TRAIN_RUNS.items()}
    lines = ["| 組別 | 說明 | 最佳輪 | " + " | ".join(COLS) + " |", "|---|---|---|" + "---|" * len(COLS)]
    for tag, m in rows:
        d = desc.get(tag, f"{tag.split('+')[0]} 的模型，連通元件用 {tag[-1]} 連通")
        lines.append(f"| {tag} | {d} | {m.get('epoch', '')} | " + " | ".join(f"{m[c]:.3f}" for c in COLS) + " |")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "ablation_results.md"), "w", encoding="utf-8") as f:
        f.write("# 消融實驗（驗證集）\n\n" + text + "\n")
    with open(os.path.join(args.out, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump({tag: m for tag, m in rows}, f, indent=2)
    print("\n" + text)
    print(f"\n表格存到 {os.path.join(args.out, 'ablation_results.md')}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs/ablation")
    ap.add_argument("--only", nargs="+", default=None, help="只跑這幾組，例如 base neigh8")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backbone", default="resnet34")
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--val_metric_n", type=int, default=500)
    ap.add_argument("--table_only", action="store_true", help="不訓練，只評估並整理表格")
    ap.add_argument("--re_eval", action="store_true", help="忽略已存的評估結果，重新評估")
    args = ap.parse_args(argv)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)

    names = args.only or list(TRAIN_RUNS)
    unknown = [n for n in names if n not in TRAIN_RUNS]
    if unknown:
        raise SystemExit(f"沒有這些組別：{unknown}，可用的有 {list(TRAIN_RUNS)}")
    if not args.table_only:
        train_all(args, names)
    write_table(args, eval_all(args, list(TRAIN_RUNS) if args.table_only else names))


if __name__ == "__main__":
    main()
