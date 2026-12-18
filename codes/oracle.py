"""oracle.py — 上限檢查：不訓練模型，直接把標註當成模型輸出

問題：假如模型把前景圖和邊界圖預測得完全正確，後處理能把物件分得多好？
這個分數是我們這個方法的上限，也能在訓練前就看出四鄰域和八鄰域差多少。
（Part I 對射線法做過同樣的事，上限是 IoU 0.87。）

用法：
    python oracle.py --data_root <資料夾> --out ../runs/oracle

每一列的意思：
    neigh  邊界圖用四鄰域或八鄰域定義
    width  邊界線粗細
    conn   內部做連通元件時用四連通或八連通
    region 那一列是對照組：前景圖完全正確，直接做連通元件
"""
import argparse
import json
import os

import numpy as np

from boundary import IGNORE, boundary_map
from dataset import CocoCache
from metrics import Evaluator
from postprocess import to_instances

COLS = ["PQ", "F1@0.5", "SQ", "bF1", "count_mae", "count_bias", "count_mae_touch", "count_mae_apart",
        "R@0.5_small", "R@0.5_medium", "R@0.5_large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="../runs/oracle")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min_seed", type=int, nargs="+", default=[1, 16],
                    help="種子最小面積；1 = 理論上限，16 = 和正式實驗一樣（astra 建議兩個都報）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = CocoCache(args.data_root, args.split, limit=args.limit)
    configs = [(n, w, c, m) for m in args.min_seed for n in (4, 8) for w in (1, 2) for c in (4, 8)]
    evs = {cfg: Evaluator() for cfg in configs}
    ev_region = Evaluator()
    ev_region_ws = Evaluator()
    for i in range(len(ds)):
        _, inst = ds.load_raw(i)
        fg = ((inst > 0) & (inst != IGNORE)).astype(np.float32)
        ev_region.update(inst, to_instances(fg[None], "region"))
        ev_region_ws.update(inst, to_instances(fg[None], "region", region_split="distance"))
        for n in (4, 8):
            for w in (1, 2):
                bd = boundary_map(inst, n, w).astype(np.float32)
                for c in (4, 8):
                    for m in args.min_seed:
                        evs[(n, w, c, m)].update(inst, to_instances(np.stack([fg, bd]), "contour", conn=c, min_seed=m))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ds)}", flush=True)

    rows = [("region（只有前景圖）", ev_region.summary()),
            ("region＋距離轉換分水嶺", ev_region_ws.summary())]
    rows += [(f"neigh{n} width{w} conn{c} min_seed{m}", evs[(n, w, c, m)].summary()) for n, w, c, m in configs]
    lines = ["| 設定 | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
    for name, m in rows:
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in COLS) + " |")
    text = "\n".join(lines)
    print(f"\n{args.split}：{len(ds)} 張\n" + text)
    with open(os.path.join(args.out, "oracle.md"), "w", encoding="utf-8") as f:
        f.write(f"# 上限檢查（{args.split}，{len(ds)} 張，標註當成模型輸出）\n\n" + text + "\n")
    with open(os.path.join(args.out, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump({name: m for name, m in rows}, f, indent=2)


if __name__ == "__main__":
    main()
