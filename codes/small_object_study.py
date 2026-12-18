"""small_object_study.py — 小物件為什麼抓不到？（12/18 加的診斷實驗，只用驗證集）

問題：contour 在小物件（< 32×32 像素）只找到約 13%，大物件約 54%。
上限檢查（標註直接丟進後處理）小物件能到 98%，所以方法本身做得到，問題出在模型輸出或後處理門檻。

這支程式回答兩件事：

一、沒找到的標註物件，卡在哪一步？（漏抓原因分類，依大小分開統計）
    A 沒看到：     物件裡不到一半的像素被判成前景，模型根本沒看到它。
    B 被邊界吃光： 有看到，但物件裡每一格都被判成邊界，挖完沒有內部。
    C 種子太小：   有內部，但最大的一塊比「種子最小面積」還小，被當成雜訊丟掉。
    D 黏到別人：   有種子，但它被併進一個比它大兩倍以上的預測物件（和鄰居黏在一起）。
    E 其他：       有自己的預測物件，但形狀不夠準（IoU ≤ 0.5），例如被切碎。
    region 對照組沒有邊界圖，所以只會出現 A、C、D、E（C 指「前景塊小於最小面積」）。

二、不重新訓練，只改推論方式，小物件能救回多少？代價是什麼？
    1. 種子最小面積調小（32 → 16、8、4、1）
    2. 邊界門檻調高（0.5 → 0.6、0.7、0.8）：只有很確定的才算邊界
    3. 邊界細化：把判成邊界的區域細化成 1 格寬的骨架，再挖內部（邊界粗細不再吃掉小物件）
    4. 放大推論：圖先放大 1.5 倍、2 倍再丟進模型，後處理也在大圖上做（面積門檻跟著放大），
       最後縮回 512 和標註比。模型學到的邊界寬度（像素）不變，物件卻變大，內部比較不會被吃光。
       注意：本機只有 512 的快取，放大不會多出細節；要用原圖解析度得到 4090 上做（下一步）。

用法（在 codes/ 裡）：
    python small_object_study.py --data_root ../data/coco_local \
        --ckpt_contour ../runs/local/base/best.pt --ckpt_region ../runs/local/region/best.pt \
        --pp_dir ../results/final --out ../results/small_object
驗證集前 500 張是拿來調門檻的，這裡預設用後 1,500 張（--offset 500），和正式報分同一批。
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from boundary import IGNORE
from dataset import CocoCache
from eval import PP_DEFAULT, load_checkpoint
from metrics import Evaluator, iou_matrix
from postprocess import instances_from_contour, instances_from_region

SIZE_NAMES = ("small", "medium", "large")
CATS = ("A", "B", "C", "D", "E")
CAT_NAMES = {"A": "沒看到", "B": "被邊界吃光", "C": "種子太小被丟掉", "D": "黏到別的物件", "E": "形狀不準／被切碎"}


def thin_boundary(p_bd, t_bd):
    """把 p_bd > t_bd 的區域細化成 1 格寬的骨架。8 連通的細線一樣能把 4 連通的內部隔開。"""
    from skimage.morphology import thin
    return thin(p_bd > t_bd)


def run_contour(p_fg, p_bd, pp, scale=1.0, thin=False):
    s2 = scale * scale
    kw = dict(t_fg=pp["t_fg"], t_bd=pp["t_bd"], conn=pp["conn"],
              min_seed=max(1, int(round(pp["min_seed"] * s2))), min_area=max(1, int(round(pp["min_area"] * s2))))
    if thin:
        bd = thin_boundary(p_bd, pp["t_bd"]).astype(np.float32)   # 細化後：邊界 = 1、其他 = 0
        return instances_from_contour(p_fg, bd, **dict(kw, t_bd=0.5))
    return instances_from_contour(p_fg, p_bd, **kw)


def run_region(p_fg, pp, scale=1.0):
    return instances_from_region(p_fg, t_fg=pp["t_fg"], conn=pp["region_conn"],
                                 min_area=max(1, int(round(pp["min_area"] * scale * scale))))


def down_label(lab, size=512):
    """大圖上的物件編號圖縮回 size×size（取最近的像素，不混色）。"""
    if lab.shape[0] == size:
        return lab
    idx = (np.arange(size) + 0.5) * lab.shape[0] / size
    idx = np.minimum(idx.astype(np.int64), lab.shape[0] - 1)
    return lab[idx][:, idx]


def diagnose(gt_raw, lab, p_fg, p_bd, pp, mode, rows, img_id):
    """把每個標註物件分到 找到／A～E，結果加進 rows。全部在 512 的格子上算。"""
    valid = gt_raw != IGNORE
    gt = np.where(valid, gt_raw, 0).astype(np.int32)
    g = int(gt.max())
    if g == 0:
        return
    area_g = np.bincount(gt.ravel(), minlength=g + 1)
    fg = p_fg > pp["t_fg"]
    interior = fg & (p_bd < pp["t_bd"]) if mode == "contour" else fg
    min_keep = pp["min_seed"] if mode == "contour" else pp["min_area"]
    conn = pp["conn"] if mode == "contour" else pp["region_conn"]
    n_c, comp = cv2.connectedComponents(interior.astype(np.uint8), connectivity=conn)
    comp_size = np.bincount(comp.ravel(), minlength=n_c)
    fg_cov = np.bincount(gt[fg], minlength=g + 1) / np.maximum(area_g, 1)
    int_px = np.bincount(gt[interior], minlength=g + 1)
    # 每個標註物件裡，碰到的內部塊中最大的那塊有多大
    sel = (gt > 0) & (comp > 0)
    max_seed = np.zeros(g + 1, np.int64)
    if sel.any():
        np.maximum.at(max_seed, gt[sel], comp_size[comp[sel]])

    pred = np.where(valid, lab, 0).astype(np.int32)
    _, pred = np.unique(pred, return_inverse=True)          # 重新編號成連續
    pred = pred.reshape(gt.shape).astype(np.int32)
    if pred.max() > 0:
        iou, _, area_p = iou_matrix(gt, pred)
        best = iou.max(1)
        inter = np.zeros((g + 1, int(pred.max()) + 1), np.int64)
        np.add.at(inter, (gt.ravel(), pred.ravel()), 1)
        j = inter[1:, 1:].argmax(1)                            # 和這個物件重疊最多的預測
        ov_area = area_p[j]
        ov_any = inter[1:, 1:].max(1) > 0
    else:
        best = np.zeros(g)
        ov_area = np.zeros(g)
        ov_any = np.zeros(g, bool)

    for k in range(1, g + 1):
        a = int(area_g[k])
        size = SIZE_NAMES[int(np.digitize(a, [32 * 32, 96 * 96]))]
        if best[k - 1] > 0.5:
            cat = "found"
        elif fg_cov[k] < 0.5:
            cat = "A"
        elif mode == "contour" and int_px[k] == 0:
            cat = "B"
        elif max_seed[k] < min_keep:
            cat = "C"
        elif ov_any[k - 1] and ov_area[k - 1] > 2 * a:
            cat = "D"
        else:
            cat = "E"
        rows.append((img_id, k, a, size, cat, round(float(best[k - 1]), 3), round(float(fg_cov[k]), 3),
                     int(int_px[k]), int(max_seed[k])))


def summarize_diag(rows):
    out = {}
    for size in SIZE_NAMES + ("all",):
        rs = [r for r in rows if size == "all" or r[3] == size]
        n = len(rs)
        d = {"n": n, "found": sum(r[4] == "found" for r in rs) / max(n, 1)}
        for c in CATS:
            d[c] = sum(r[4] == c for r in rs) / max(n, 1)
        out[size] = d
    return out


@torch.no_grad()
def probs_at(model, x, scale, amp=True):
    """x：[1,3,512,512]。回傳放大 scale 倍後的機率圖 numpy [C,S,S]，S 取 32 的倍數。"""
    S = int(round(512 * scale / 32)) * 32
    xi = x if S == 512 else F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
    with torch.autocast("cuda", enabled=amp and x.is_cuda):
        logits = model(xi)
    return torch.sigmoid(logits.float())[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_contour", required=True)
    ap.add_argument("--ckpt_region", required=True)
    ap.add_argument("--pp_dir", default="../results/final", help="讀 base/pp_tuned.json、region/pp_tuned.json")
    ap.add_argument("--offset", type=int, default=500)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--out", default="../results/small_object")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mc, cfg_c = load_checkpoint(args.ckpt_contour, dev)
    mr, cfg_r = load_checkpoint(args.ckpt_region, dev)
    pp_c = dict(PP_DEFAULT, **cfg_c.get("pp", {}))
    pp_c.update(json.load(open(os.path.join(args.pp_dir, "base", "pp_tuned.json"), encoding="utf-8"))["best"])
    pp_r = dict(PP_DEFAULT, **cfg_r.get("pp", {}))
    pp_r.update(json.load(open(os.path.join(args.pp_dir, "region", "pp_tuned.json"), encoding="utf-8"))["best"])
    print("contour 門檻", {k: pp_c[k] for k in ("t_fg", "t_bd", "min_seed", "min_area", "conn")})
    print("region  門檻", {k: pp_r[k] for k in ("t_fg", "min_area", "region_conn")})

    # 要比較的推論方式：(名稱, 說明, 模型, scale, 後處理參數, 細化)
    variants = [("contour", "contour（調好的門檻）", "c", 1.0, pp_c, False),
                ("region", "region（調好的門檻）", "r", 1.0, pp_r, False)]
    for ms in (16, 8, 4, 1):
        variants.append((f"contour_seed{ms}", f"種子最小面積 {pp_c['min_seed']} → {ms}", "c", 1.0, dict(pp_c, min_seed=ms), False))
    for tb in (0.6, 0.7, 0.8):
        variants.append((f"contour_tbd{tb}", f"邊界門檻 {pp_c['t_bd']} → {tb}", "c", 1.0, dict(pp_c, t_bd=tb), False))
    variants.append(("contour_thin", "邊界細化成 1 格寬", "c", 1.0, pp_c, True))
    for s in args.scales:
        if s == 1.0:
            continue
        variants.append((f"contour_x{s}", f"放大 {s} 倍推論", "c", s, pp_c, False))
        variants.append((f"contour_x{s}_thin", f"放大 {s} 倍＋邊界細化", "c", s, pp_c, True))
        variants.append((f"region_x{s}", f"region 放大 {s} 倍推論", "r", s, pp_r, False))
    diag_for = {"contour", "region", "contour_thin"} | {f"contour_x{s}" for s in args.scales} | {f"region_x{s}" for s in args.scales}

    ev = {v[0]: Evaluator() for v in variants}
    t_post = {v[0]: 0.0 for v in variants}
    diag_rows = {v: [] for v in diag_for if v in ev}
    ds = CocoCache(args.data_root, "val", offset=args.offset, limit=args.limit)
    t0 = time.time()
    for i in range(len(ds)):
        b = ds[i]
        x = b["image"][None].to(dev)
        gt = b["inst"].numpy()
        probs = {}
        for name, _, which, s, pp, thin in variants:
            key = (which, s)
            if key not in probs:
                probs[key] = probs_at(mc if which == "c" else mr, x, s)
            pr = probs[key]
            t1 = time.perf_counter()
            if which == "c":
                lab = run_contour(pr[0], pr[1], pp, s, thin)
            else:
                lab = run_region(pr[0], pp, s)
            lab = down_label(lab)
            t_post[name] += time.perf_counter() - t1
            ev[name].update(gt, lab)
            if name in diag_rows:
                p_small = pr if s == 1.0 else np.stack([cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA) for c in pr])
                p_bd = (thin_boundary(p_small[1], pp["t_bd"]).astype(np.float32) if thin
                        else p_small[1]) if which == "c" else np.zeros_like(p_small[0])
                diagnose(gt, lab, p_small[0], p_bd, pp, "contour" if which == "c" else "region",
                         diag_rows[name], b["id"])
        if (i + 1) % 100 == 0:
            m = ev["contour"].summary()
            print(f"  {i + 1}/{len(ds)}  contour PQ {m['PQ']:.3f}  R_small {m['R@0.5_small']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    res = {}
    for name, desc, which, s, pp, thin in variants:
        m = ev[name].summary()
        m["desc"], m["post_ms"] = desc, 1000 * t_post[name] / len(ds)
        res[name] = m
    diag = {name: summarize_diag(rows) for name, rows in diag_rows.items()}
    json.dump({"variants": res, "diagnosis": diag, "images": len(ds), "offset": args.offset},
              open(os.path.join(args.out, "small_object.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for name, rows in diag_rows.items():
        with open(os.path.join(args.out, f"per_object_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "gt_id", "area", "size", "category", "best_iou", "fg_cover", "interior_px", "max_seed"])
            w.writerows(rows)

    # 表格
    L = [f"# 小物件診斷實驗（驗證集第 {args.offset + 1}～{args.offset + len(ds)} 張，共 {len(ds)} 張）", "",
         "## 一、沒找到的物件卡在哪一步（各大小物件的比例，每列加起來 = 1）", "",
         "| 推論方式 | 大小 | 物件數 | 找到 | " + " | ".join(f"{c} {CAT_NAMES[c]}" for c in CATS) + " |",
         "|---|---|---|---|" + "---|" * len(CATS)]
    for name in diag:
        for size in SIZE_NAMES + ("all",):
            d = diag[name][size]
            L.append(f"| {name} | {size} | {d['n']} | {d['found']:.3f} | " + " | ".join(f"{d[c]:.3f}" for c in CATS) + " |")
    L += ["", "## 二、只改推論方式（不重新訓練）", "",
          "| 名稱 | 改了什麼 | PQ | P | R | R 小 | R 中 | R 大 | 每張多／少算 | 後處理 ms |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in res.items():
        L.append(f"| {name} | {m['desc']} | {m['PQ']:.3f} | {m['P@0.5']:.3f} | {m['R@0.5']:.3f} | {m['R@0.5_small']:.3f} | "
                 f"{m['R@0.5_medium']:.3f} | {m['R@0.5_large']:.3f} | {m['count_bias']:+.2f} | {m['post_ms']:.1f} |")
    open(os.path.join(args.out, "small_object.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"完成，{time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
