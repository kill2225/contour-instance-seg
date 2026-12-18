"""collect_numbers.py — 把 results/ 底下的結果整理成 numbers.json，給 build_deck.js 用

用法（在 slides/ 裡執行）：python collect_numbers.py

讀的檔案（找不到新版就退回舊版，並在 numbers.json 的 "source" 註明）：
    results/data_stats.json
    results/oracle_v2/oracle.json            （審查後的上限檢查；舊版 results/oracle.json）
    results/ablation_v3/ablation_results.json（門檻格點放寬到 256 後重調；退回 v2、舊版）
    results/final_v3/<名稱>/metrics_val*.json （含計時的正式評估，新格點；退回 results/final/）
    results/final/base/metrics_val.json       （舊格點，種子上限 32：講 bug 修正前後用）
    results/smallobj/g3_<名稱>/metrics_val.json（小物件重訓實驗，新格點）
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")


def load(*paths):
    for p in paths:
        f = os.path.join(R, p)
        if os.path.exists(f):
            return json.load(open(f, encoding="utf-8")), p
    return None, None


def pick(m, keys):
    return {k: m.get(k) for k in keys}


KEYS = ["PQ", "F1@0.5", "P@0.5", "R@0.5", "SQ", "bF1", "fgIoU", "count_mae", "count_bias", "mIoU_largest", "mIoU_obj",
        "count_mae_touch", "count_mae_apart", "count_bias_touch", "count_bias_apart",
        "R@0.5_small", "R@0.5_medium", "R@0.5_large", "images", "n_gt", "n_pred", "epoch", "pp"]
TIME = ["net_ms", "post_ms", "total_ms", "contour_points_per_image", "mask_pixels_per_image"]


def main():
    out = {"source": {}}
    ds, src = load("data_stats.json")
    out["source"]["data"] = src
    out["data"] = {s: {k: v for k, v in d.items() if not k.startswith("_")} for s, d in ds.items()}

    orc, src = load("oracle_v2/oracle.json", "oracle.json")
    out["source"]["oracle"] = src

    def o(*names):
        for n in names:
            if n in orc:
                return pick(orc[n], KEYS)
        return None
    out["oracle"] = {
        "region": o("region（只有前景圖）"),
        "region_ws": o("region＋距離轉換分水嶺"),
        "contour4_seed1": o("neigh4 width1 conn4 min_seed1", "neigh4 width1 conn4"),
        "contour4_seed16": o("neigh4 width1 conn4 min_seed16"),
        "contour8_seed1": o("neigh8 width1 conn4 min_seed1", "neigh8 width1 conn4"),
    }

    abl, src = load("ablation_v3/ablation_results.json", "ablation_v2/ablation_results.json", "ablation/ablation_results.json")
    out["source"]["ablation"] = src
    out["ablation"] = {k: pick(v, KEYS) for k, v in abl.items()}

    final = {}
    for name, tag in (("base", ""), ("region", ""), ("region", "_ws"), ("aug_dice", ""),
                      ("aug_region", ""), ("aug_region", "_ws"), ("res640", "")):
        m, src = load(f"final_v3/{name}/metrics_val{tag}.json", f"final/{name}/metrics_val{tag}.json")
        if m is None and tag == "":
            m, src = load(f"main_{name}/metrics_val.json")
        if m is not None:
            final[name + tag] = dict(pick(m, KEYS), **pick(m, TIME), source=src, skipped_first=m.get("skipped_first", 0))
    out["final"] = final
    before = {}
    for name in ("base", "region"):
        m, src = load(f"main_{name}/metrics_val.json")
        if m is not None:
            before[name] = dict(pick(m, KEYS), source=src)
    out["before_fix"] = before   # 審查修正前（64 步上限、調參和報分同一批圖）
    m, src = load("final/base/metrics_val.json")
    out["old_grid"] = dict(pick(m, KEYS), source=src) if m else None   # 修正後、但種子格點上限 32
    so = {"base": final.get("base"), "res640": final.get("res640")}
    for name in ("sizew", "contact", "both"):
        m, src = load(f"smallobj/g3_{name}/metrics_val.json")
        if m is not None:
            so[name] = dict(pick(m, KEYS), source=src)
    # 計時：同一批次量的（smallobj/<名稱>/、基準是 base_retune），彼此才好比
    for name, d in (("base", "base_retune"), ("sizew", "sizew"), ("contact", "contact"), ("both", "both"), ("res640", "res640")):
        m, _ = load(f"smallobj/{d}/metrics_val.json")
        if m is not None and so.get(name):
            so[name] = dict(so[name], **{"so_" + k: m.get(k) for k in TIME[:3]})
    out["smallobj"] = so
    t, _ = load("smallobj/tune_pq_by_min_seed.json")
    out["pq_by_min_seed"] = t
    # 小物件診斷（舊格點、種子 32；docs/design_decisions.md 12/18 小物件診斷實驗）
    out["small_diag"] = {"found": 0.134, "unseen": 0.548, "eaten": 0.003, "seed": 0.015, "merged": 0.231, "shape": 0.069,
                         "zoom2_small": 0.194, "zoom2_large": 0.437, "orig_small": 0.134, "orig_large": 0.539}
    # Part I 簡報（presentation — ＜ 4 ＞.pdf）的「每張最大物件 mask IoU」
    out["part1_iou"] = {"part1_region": 0.189, "part1_contour": 0.151, "prev_region": 0.4414, "prev_contour": 0.2515}
    json.dump(out, open(os.path.join(HERE, "numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out["source"], ensure_ascii=False))
    print("final:", {k: (round(v["PQ"], 3), v["source"]) for k, v in final.items()})


if __name__ == "__main__":
    main()
