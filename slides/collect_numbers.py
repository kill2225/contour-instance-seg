"""collect_numbers.py — 把 results/ 底下的結果整理成 numbers.json，給 build_deck.js 用

用法（在 slides/ 裡執行）：python collect_numbers.py

讀的檔案（找不到新版就退回舊版，並在 numbers.json 的 "source" 註明）：
    results/data_stats.json
    results/oracle_v2/oracle.json            （審查後的上限檢查；舊版 results/oracle.json）
    results/ablation_v2/ablation_results.json（審查後的消融；舊版 results/ablation/ablation_results.json）
    results/final/<名稱>/metrics_val*.json    （含計時的正式評估）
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


KEYS = ["PQ", "F1@0.5", "P@0.5", "R@0.5", "SQ", "bF1", "fgIoU", "count_mae", "count_bias",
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

    abl, src = load("ablation_v2/ablation_results.json", "ablation/ablation_results.json")
    out["source"]["ablation"] = src
    out["ablation"] = {k: pick(v, KEYS) for k, v in abl.items()}

    final = {}
    for name, tag in (("base", ""), ("region", ""), ("region", "_ws"), ("aug_dice", ""),
                      ("aug_region", ""), ("aug_region", "_ws")):
        m, src = load(f"final/{name}/metrics_val{tag}.json")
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
    json.dump(out, open(os.path.join(HERE, "numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out["source"], ensure_ascii=False))
    print("final:", {k: (round(v["PQ"], 3), v["source"]) for k, v in final.items()})


if __name__ == "__main__":
    main()
