"""make_figures.py — 產生 Part II 簡報用的圖（不含數字圖表，數字圖表在簡報裡用原生圖表畫）

用法（在 slides/ 裡執行）：
    python make_figures.py --data_root ../data/coco_local --ckpt_dir ../runs/local --out fig

產生：
    fig/boundary_demo.png   兩個相黏物件的小格子例子（前景圖、邊界圖、內部）
    fig/pipeline.png        一張真實驗證圖的完整流程（原圖→前景圖→邊界圖→內部→長回去→輪廓）
    fig/forward.png         模型前向流程（每一層的大小）
    fig/data_samples.png    三份資料各兩張代表圖（標註輪廓疊在原圖上）
    fig/examples.png        同一張圖：標註／region／contour 的比較
    fig/picked.json         挑了哪些圖、為什麼

挑圖只用驗證集「後 1,500 張」（前 500 張用來調門檻），挑法寫在 pick_examples()。
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "codes"))
from boundary import IGNORE, boundary_map  # noqa: E402
from dataset import CocoCache  # noqa: E402
from eval import PP_DEFAULT, load_checkpoint  # noqa: E402
from metrics import Evaluator, has_touching  # noqa: E402
from postprocess import _components, to_instances  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#172540"
BLUE = "#2F6FD6"
ORANGE = "#B5400F"
GRAY = "#A8A399"
LIGHT = "#F7F6F3"

import colorsys
_rng = np.random.RandomState(3)
# 鮮明、彼此分得開的顏色（色相用黃金角度分開）
PALETTE = np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.85, 1.0) for i in range(512)])


def color_labels(lab):
    out = np.ones(lab.shape + (3,))
    for i in range(1, int(lab.max()) + 1):
        out[lab == i] = PALETTE[i % 512]
    return out


def overlay_outlines(img, lab, color=None, thick=3):
    """把每個物件的輪廓畫在原圖上（RGB）。"""
    out = img.copy()
    for i in range(1, int(lab.max()) + 1):
        m = (lab == i).astype(np.uint8)
        if m.sum() == 0:
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = color if color is not None else tuple(int(v * 255) for v in PALETTE[i % 512])
        cv2.drawContours(out, cs, -1, c, thick)
    return out


def gt_clean(inst):
    return np.where(inst == IGNORE, 0, inst).astype(np.int32)


# ---------------------------------------------------------------- 小格子例子
def boundary_demo(out):
    fg = np.zeros((6, 8), int)
    fg[1:5, 1:4] = 1
    fg[1:5, 4:7] = 2
    bd = boundary_map(fg, 4)
    interior = (fg > 0) & (bd == 0)
    panels = [("前景圖：24 格連成一塊\n只看它 → 數到 1 個", fg > 0, None),
              ("邊界圖：鄰居不是同一個物件\n中間也有一條線", bd > 0, None),
              ("內部 = 前景 − 邊界\n剩兩塊 → 數到 2 個", interior, interior)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    for ax, (title, m, inner) in zip(axes, panels):
        ax.set_xlim(0, 8); ax.set_ylim(6, 0); ax.set_aspect("equal"); ax.axis("off")
        for y in range(6):
            for x in range(8):
                if inner is not None and m[y, x]:
                    c = BLUE if x < 4 else ORANGE
                elif m[y, x]:
                    c = ORANGE if title.startswith("邊界") else GRAY
                else:
                    c = "white"
                ax.add_patch(plt.Rectangle((x + .05, y + .05), .9, .9, fc=c, ec="#BBBBBB", lw=1))
        ax.set_title(title, fontsize=17, color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "boundary_demo.png"), dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 模型推論
@torch.no_grad()
def predict(model, ds, idxs, device):
    probs = {}
    for i in idxs:
        x = ds[i]["image"][None].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            probs[i] = torch.sigmoid(model(x).float())[0].cpu().numpy()
    return probs


def per_image_pq(inst, lab):
    ev = Evaluator()
    ev.update(inst, lab)
    s = ev.summary()
    return s["PQ"], s["n_pred"], s["n_gt"]


def pick_examples(ds, pc, pr, pp_c, pp_r, n=3):
    """從驗證集後段挑示意圖：標註 3～12 個物件、有相黏物件，
    contour 的 PQ 高而且數對（或只差 1），region 少算比較多。"""
    rows = []
    for i in pc:
        _, inst = ds.load_raw(i)
        g = gt_clean(inst)
        if not (3 <= g.max() <= 12 and has_touching(g)):
            continue
        lc = to_instances(pc[i], "contour", **pp_c)
        lr = to_instances(pr[i], "region", **pp_r)
        q_c, n_c, n_g = per_image_pq(inst, lc)
        q_r, n_r, _ = per_image_pq(inst, lr)
        if abs(n_c - n_g) <= 1 and q_c >= 0.4:
            rows.append((q_c - q_r, q_c, i, n_g, n_c, n_r, q_r))
    rows.sort(reverse=True)
    exact = [r for r in rows if r[3] == r[4]]       # contour 數得剛好對的，放流程圖
    first = exact[0] if exact else rows[0]
    return [first] + [r for r in rows if r is not first][:n - 1]


# ---------------------------------------------------------------- 流程圖
def pipeline(ds, i, prob, pp, out):
    img, inst = ds.load_raw(i)
    fg = prob[0] > pp["t_fg"]
    interior = fg & (prob[1] < pp["t_bd"])
    seeds, k = _components(interior, pp["conn"], pp["min_seed"])
    lab = to_instances(prob, "contour", **pp)
    panels = [
        ("① 原圖", img),
        ("② 模型輸出：前景圖", prob[0]),
        ("③ 模型輸出：邊界圖", prob[1]),
        (f"④ 內部 = 前景 − 邊界\n連通元件 → {k} 塊", color_labels(seeds)),
        (f"⑤ 每塊往外長回前景\n→ {int(lab.max())} 個物件", color_labels(lab)),
        (f"⑥ 輪廓疊回原圖\n（標註 {int(gt_clean(inst).max())} 個）", overlay_outlines(img, lab)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.0))
    for ax, (t, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1 if im.ndim == 2 else None)
        ax.set_title(t, fontsize=19, color=NAVY, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pipeline.png"), dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 前向流程
def forward_diagram(out):
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=15, color=tc, weight="bold")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=13, color=tc)

    enc = [("輸入", "3×512×512"), ("stem", "64×256×256"), ("layer1", "64×128×128"),
           ("layer2", "128×64×64"), ("layer3", "256×32×32"), ("layer4", "512×16×16")]
    dec = [("up0", "32×512×512"), ("up1", "64×256×256"), ("up2", "64×128×128"),
           ("up3", "128×64×64"), ("up4", "256×32×32")]
    xs = [0.2 + 2.1 * j for j in range(6)]
    for j, (t, s) in enumerate(enc):
        box(xs[j], 3.45, 1.85, 1.1, t, s, "#E9EDF4" if j else "white", BLUE if j else GRAY)
        if j:
            ax.annotate("", (xs[j], 4.0), (xs[j - 1] + 1.85, 4.0),
                        arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.4))
    for j, (t, s) in enumerate(dec):
        box(xs[j], 1.55, 1.85, 1.1, t, s, "#FBEFE9", ORANGE)
        ax.annotate("", (xs[j] + 1.85, 2.1), (xs[j + 1], 2.1) if j < 4 else (xs[5] + 0.9, 3.45),
                    arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.4))
        # 跳接：同樣大小的編碼器特徵接到解碼器
        if j >= 1:
            ax.annotate("", (xs[j] + 0.92, 2.65), (xs[j] + 0.92, 3.45),
                        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2, ls="--"))
    box(xs[0], 0.1, 1.85, 1.0, "輸出", "2×512×512", NAVY, NAVY, tc="white")
    ax.annotate("", (xs[0] + 0.92, 1.1), (xs[0] + 0.92, 1.55), arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.4))
    ax.text(2.3, 0.75, "第 0 張：前景圖（這格是不是物件）\n第 1 張：邊界圖（這格是不是邊界）\nregion 對照組只輸出第 0 張",
            fontsize=14, color=NAVY, va="center")
    ax.text(6.9, 0.75, "編碼器：ResNet-34（ImageNet 預訓練），每層長寬減半\n解碼器：放大 2 倍 → 接上同大小的編碼器特徵（虛線）→ 兩次 3×3 卷積\n參數 24.5 M，兩個模型只差最後一層的輸出張數",
            fontsize=14, color=NAVY, va="center")
    fig.savefig(os.path.join(out, "forward.png"), dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 資料代表圖
def data_samples(root, out, picked):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for col, split in enumerate(("train", "val", "test")):
        ds = CocoCache(root, split)
        counts = []
        for i in range(min(300, len(ds))):
            counts.append(int(gt_clean(ds.load_raw(i)[1]).max()))
        counts = np.array(counts)
        # 一張「物件少」、一張「物件多又相黏」
        few = int(np.where((counts >= 1) & (counts <= 2))[0][0])
        many_c = [i for i in np.where((counts >= 8) & (counts <= 20))[0] if has_touching(gt_clean(ds.load_raw(i)[1]))]
        many = int(many_c[0])
        for row, i in enumerate((few, many)):
            img, inst = ds.load_raw(i)
            g = gt_clean(inst)
            vis = overlay_outlines(img, g)
            vis[inst == IGNORE] = (vis[inst == IGNORE] * 0.35).astype(np.uint8)
            axes[row, col].imshow(vis)
            axes[row, col].set_title(f"{split}：{int(g.max())} 個物件", fontsize=20, color=NAVY, loc="left")
            axes[row, col].axis("off")
            picked.setdefault("data_samples", []).append({"split": split, "id": ds.ids[i], "objects": int(g.max())})
    fig.tight_layout()
    fig.savefig(os.path.join(out, "data_samples.png"), dpi=140, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 比較圖
def examples(ds, rows, pc, pr, pp_c, pp_r, out):
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4.3 * len(rows)))
    for r, (_, q_c, i, n_g, n_c, n_r, q_r) in enumerate(rows):
        img, inst = ds.load_raw(i)
        lc = to_instances(pc[i], "contour", **pp_c)
        lr = to_instances(pr[i], "region", **pp_r)
        for c, (t, lab) in enumerate(((f"標註：{n_g} 個", gt_clean(inst)),
                                      (f"region：{n_r} 個（PQ {q_r:.2f}）", lr),
                                      (f"contour：{n_c} 個（PQ {q_c:.2f}）", lc))):
            axes[r, c].imshow(overlay_outlines(img, lab))
            axes[r, c].set_title(t, fontsize=21, color=NAVY, loc="left")
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "examples.png"), dpi=140, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(HERE, "..", "data", "coco_local"))
    ap.add_argument("--ckpt_dir", default=os.path.join(HERE, "..", "runs", "local"))
    ap.add_argument("--pp_dir", default=os.path.join(HERE, "..", "results"),
                    help="從這裡讀調好的門檻（final_v3/、找不到退回 final/ 的 base、region pp_tuned.json）")
    ap.add_argument("--out", default=os.path.join(HERE, "fig"))
    ap.add_argument("--n_pick", type=int, default=400, help="從驗證集後段推論幾張來挑圖")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    picked = {}

    boundary_demo(args.out)
    forward_diagram(args.out)
    data_samples(args.data_root, args.out, picked)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc, cfg_c = load_checkpoint(os.path.join(args.ckpt_dir, "base", "best.pt"), device)
    mr, cfg_r = load_checkpoint(os.path.join(args.ckpt_dir, "region", "best.pt"), device)

    def tuned(name, cfg):
        pp = dict(PP_DEFAULT, **cfg.get("pp", {}))
        for d in (name.replace("final/", "final_v3/"), name):   # 先用新格點（種子上限 256）調的門檻
            f = os.path.join(args.pp_dir, d, "pp_tuned.json")
            if os.path.exists(f):
                pp.update(json.load(open(f, encoding="utf-8"))["best"])
                break
        return pp

    pp_c, pp_r = tuned("final/base", cfg_c), tuned("final/region", cfg_r)
    ds = CocoCache(args.data_root, "val")
    idxs = list(range(500, min(500 + args.n_pick, len(ds))))  # 只用後段（前 500 張調過門檻）
    pc, pr = predict(mc, ds, idxs, device), predict(mr, ds, idxs, device)
    rows = pick_examples(ds, pc, pr, pp_c, pp_r, n=4)
    pipeline(ds, rows[0][2], pc[rows[0][2]], pp_c, args.out)
    examples(ds, [rows[1], rows[3]] if len(rows) > 3 else rows[1:3], pc, pr, pp_c, pp_r, args.out)
    picked["pipeline"] = ds.ids[rows[0][2]]
    picked["examples"] = [dict(id=ds.ids[r[2]], gt=r[3], contour=r[4], region=r[5],
                               pq_contour=round(r[1], 3), pq_region=round(r[6], 3)) for r in rows]
    picked["rule"] = ("驗證集第 501～900 張中，標註 3～12 個且有相黏、contour 數對或只差 1、contour PQ ≥ 0.4，"
                      "依（contour PQ − region PQ）由大到小；流程圖用其中 contour 數得剛好對的第一張")
    picked["pp_contour"], picked["pp_region"] = pp_c, pp_r
    json.dump(picked, open(os.path.join(args.out, "picked.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(picked, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
