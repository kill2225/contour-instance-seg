"""data_stats.py — 三份資料的統計（報告「資料分佈」那一節用）

用法：
    python data_stats.py --data_root <資料夾> --out ../runs/data_stats

每一份（train／val／test）算：
- 幾張圖、幾個物件、每張圖平均／中位數／最多幾個物件
- 前景像素佔比、邊界像素佔比（四鄰域、八鄰域各算一次）
- 有相黏物件的圖佔幾成（這種圖是 region 對照組會數錯的）
- 物件大小：小（< 32²）、中、大（> 96²）各幾成
- 不計分像素佔比（crowd 和太小的物件）
"""
import argparse
import json
import os

import numpy as np

from boundary import IGNORE, boundary_map
from dataset import CocoCache
from metrics import has_touching


def stats_of(ds):
    n_obj, touch, fg, b4, b8, ign, areas = [], [], 0, 0, 0, 0, []
    for i in range(len(ds)):
        _, inst = ds.load_raw(i)
        valid = inst != IGNORE
        gt = np.where(valid, inst, 0)
        k = int(gt.max())
        n_obj.append(k)
        touch.append(has_touching(gt))
        fg += int((gt > 0).sum())
        b4 += int(boundary_map(inst, 4).sum())
        b8 += int(boundary_map(inst, 8).sum())
        ign += int((~valid).sum())
        if k:
            areas.extend(np.bincount(gt.ravel(), minlength=k + 1)[1:].tolist())
    n_obj, areas = np.array(n_obj), np.array(areas)
    total = len(ds) * inst.size
    size_bin = np.bincount(np.digitize(areas, [32 * 32, 96 * 96]), minlength=3)
    hist_edges = [0, 1, 2, 3, 6, 11, 10 ** 6]
    hist = np.histogram(n_obj, bins=hist_edges)[0]
    return {
        "images": len(ds), "objects": int(n_obj.sum()),
        "objects_per_image_mean": float(n_obj.mean()), "objects_per_image_median": float(np.median(n_obj)),
        "objects_per_image_max": int(n_obj.max()),
        "count_hist": {"0": int(hist[0]), "1": int(hist[1]), "2": int(hist[2]), "3-5": int(hist[3]),
                       "6-10": int(hist[4]), ">10": int(hist[5])},
        "fg_ratio": fg / total, "boundary4_ratio": b4 / total, "boundary8_ratio": b8 / total,
        "boundary4_over_fg": b4 / max(fg, 1), "boundary8_over_fg": b8 / max(fg, 1),
        "neg_pos_ratio_boundary4": (total - ign - b4) / max(b4, 1),
        "touching_image_ratio": float(np.mean(touch)),
        "size_small": float(size_bin[0] / max(len(areas), 1)),
        "size_medium": float(size_bin[1] / max(len(areas), 1)),
        "size_large": float(size_bin[2] / max(len(areas), 1)),
        "ignore_ratio": ign / total,
        "_n_obj": n_obj.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="../runs/data_stats")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res = {}
    for split in ("train", "val", "test"):
        res[split] = stats_of(CocoCache(args.data_root, split, limit=args.limit))
        print(split, {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in res[split].items() if not k.startswith("_")}, flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for split in res:
        n = np.clip(res[split].pop("_n_obj"), 0, 20)
        ax.hist(n, bins=np.arange(-0.5, 21.5), histtype="step", density=True, label=split)
    ax.set_xlabel("objects per image (20 = 20 or more)"); ax.set_ylabel("fraction of images"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "objects_per_image.png"), dpi=130)

    with open(os.path.join(args.out, "data_stats.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    rows = [("圖片數", "images", "{:,}"), ("物件數", "objects", "{:,}"),
            ("每張圖平均幾個物件", "objects_per_image_mean", "{:.2f}"),
            ("每張圖物件數的中位數", "objects_per_image_median", "{:.0f}"),
            ("一張圖最多幾個", "objects_per_image_max", "{}"),
            ("有相黏物件的圖", "touching_image_ratio", "{:.1%}"),
            ("前景像素佔比", "fg_ratio", "{:.1%}"),
            ("邊界像素佔比（四鄰域）", "boundary4_ratio", "{:.2%}"),
            ("邊界像素佔比（八鄰域）", "boundary8_ratio", "{:.2%}"),
            ("非邊界：邊界（四鄰域）", "neg_pos_ratio_boundary4", "{:.0f} : 1"),
            ("小物件", "size_small", "{:.1%}"), ("中物件", "size_medium", "{:.1%}"),
            ("大物件", "size_large", "{:.1%}"), ("不計分像素", "ignore_ratio", "{:.1%}")]
    lines = ["| 項目 | train | val | test |", "|---|---|---|---|"]
    for name, key, fmt in rows:
        lines.append(f"| {name} | " + " | ".join(fmt.format(res[s][key]) for s in res) + " |")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "data_stats.md"), "w", encoding="utf-8") as f:
        f.write("# 資料統計（縮成 512×512 之後）\n\n" + text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
