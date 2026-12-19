"""prepare_data.py — 下載 COCO 2017 需要的部分，切成三份，做成快取

用法：
    python prepare_data.py --root D:/dip_final/data                # 全部（約 1.7 萬張）
    python prepare_data.py --root data --n_train 200 --n_val 50 --n_test 50   # 小量測試

三份資料怎麼來的：
    train：COCO train2017 隨機抽 10,000 張
    val  ：COCO train2017 另外抽 2,000 張（和 train 不重複），用來挑模型、調門檻
    test ：COCO val2017 全部有物件的圖（約 4,950 張），最後才用
抽樣用固定的亂數種子，抽到的圖片編號存在 splits/ 資料夾（會進版控），
所以每個人拿到的三份資料都一樣。splits/ 裡已經有清單時，直接照清單，不重抽。

做完之後的資料夾：
    <root>/annotations/instances_{train,val}2017.json   官方標註
    <root>/images/<split>/<檔名>.jpg                     原圖
    <root>/cache/<split>/<id>.jpg、<id>.png              512x512 的圖和物件編號圖
    <root>/meta_<split>.json                            每張圖有幾個物件等統計

加大訓練集（12/19）：
    python prepare_data.py --root D:/dip_final/data --only train_extra --n_extra 20000
    從 train2017 再抽 2 萬張，和 train、val 都不重複，放在 cache/train_extra。
    抽法：沿用當初切 train／val 的同一個洗牌順序，train 是第 1～10,000 張、val 是第 10,001～12,000 張，
    train_extra 就接著取第 12,001～32,000 張。清單存成 splits/train_extra.txt。
    train.py 加 --extra_train 就會把 train 和 train_extra 合起來訓練（3 萬張）。

640 解析度版（12/18 小物件實驗）：
    python prepare_data.py --root D:/dip_final/data --size 640 --min_area 100 --cache_name cache640 --only train val
    原圖已經下載過就不會重抓；min_area 照面積比例放大（64 × (640/512)² = 100），不計分的物件和 512 版一樣。
"""
import argparse
import json
import os
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from dataset import build_instance_map, imread, imwrite

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{sub}/{name}"
HERE = os.path.dirname(os.path.abspath(__file__))
SUBSET = {"train": "train2017", "val": "train2017", "test": "val2017", "train_extra": "train2017"}


def download(url, dst, retries=3):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    tmp = dst + ".part"
    for k in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            return
        except Exception as e:  # 網路偶爾會斷，重試
            if k == retries - 1:
                raise RuntimeError(f"下載失敗 {url}：{e}")


def get_annotations(root):
    ann_dir = os.path.join(root, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    need = ["instances_train2017.json", "instances_val2017.json"]
    if all(os.path.exists(os.path.join(ann_dir, n)) for n in need):
        return ann_dir
    zpath = os.path.join(root, "annotations_trainval2017.zip")
    print("下載標註（約 241 MB）…", flush=True)
    download(ANN_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for n in need:
            with z.open("annotations/" + n) as src, open(os.path.join(ann_dir, n), "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
    return ann_dir


def load_coco(path):
    """回傳 (圖片資訊 dict, 每張圖的標註 list dict)。"""
    print("讀", os.path.basename(path), "…", flush=True)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    images = {im["id"]: im for im in d["images"]}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    return images, anns


def usable(anns):
    """這張圖至少有一個「個別標出來」的物件。"""
    return any(a.get("iscrowd", 0) == 0 and isinstance(a.get("segmentation"), list) for a in anns)


def choose_splits(args, tr_images, tr_anns, va_images, va_anns):
    os.makedirs(args.splits, exist_ok=True)
    paths = {s: os.path.join(args.splits, f"{s}.txt") for s in ("train", "val", "test")}
    if all(os.path.exists(p) for p in paths.values()) and not args.resplit:
        print("沿用已有的清單", args.splits)
        return {s: [int(x) for x in open(p).read().split()] for s, p in paths.items()}
    ids = sorted(i for i in tr_images if usable(tr_anns.get(i, [])))
    random.Random(args.seed).shuffle(ids)
    test = sorted(i for i in va_images if usable(va_anns.get(i, [])))
    if args.n_test:
        random.Random(args.seed).shuffle(test)
        test = sorted(test[:args.n_test])
    splits = {"train": sorted(ids[:args.n_train]),
              "val": sorted(ids[args.n_train:args.n_train + args.n_val]),
              "test": test}
    assert not set(splits["train"]) & set(splits["val"])
    for s, p in paths.items():
        with open(p, "w") as f:
            f.write("\n".join(map(str, splits[s])) + "\n")
    return splits


def choose_extra(args, tr_images, tr_anns, splits):
    """接著當初的洗牌順序，再取 n_extra 張，和 train、val 都不重複。"""
    path = os.path.join(args.splits, "train_extra.txt")
    if os.path.exists(path):
        print("沿用已有的清單", path)
        return [int(x) for x in open(path).read().split()]
    ids = sorted(i for i in tr_images if usable(tr_anns.get(i, [])))
    random.Random(args.seed).shuffle(ids)
    n_tr, n_va = len(splits["train"]), len(splits["val"])
    # 確認洗牌順序和當初一樣：前 n_tr 張正好是 train、接著 n_va 張正好是 val
    assert sorted(ids[:n_tr]) == splits["train"], "洗牌順序和當初不同，train 對不上"
    assert sorted(ids[n_tr:n_tr + n_va]) == splits["val"], "洗牌順序和當初不同，val 對不上"
    extra = sorted(ids[n_tr + n_va:n_tr + n_va + args.n_extra])
    assert not set(extra) & (set(splits["train"]) | set(splits["val"]))
    with open(path, "w") as f:
        f.write("\n".join(map(str, extra)) + "\n")
    return extra


def process(root, split, ids, images, anns, size, min_area, threads, cache_name="cache"):
    img_dir = os.path.join(root, "images", split)
    cache_dir = os.path.join(root, cache_name, split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    def one(i):
        info = images[i]
        raw = os.path.join(img_dir, info["file_name"])
        out = os.path.join(cache_dir, str(i))
        if os.path.exists(out + ".png") and os.path.exists(out + ".jpg"):
            inst = imread(out + ".png", cv2.IMREAD_UNCHANGED)
            n_obj = int(np.where(inst == 65535, 0, inst).max())
            return {"id": i, "n_obj": n_obj, "cached": True}
        download(IMG_URL.format(sub=SUBSET[split], name=info["file_name"]), raw)
        img = imread(raw)
        if img is None:
            os.remove(raw)
            raise RuntimeError(f"圖檔壞了：{raw}，重跑一次會重新下載")
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        inst, n_obj, n_small = build_instance_map(anns.get(i, []), info["height"], info["width"], size, min_area)
        imwrite(out + ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        imwrite(out + ".png", inst)
        return {"id": i, "file": info["file_name"], "h": info["height"], "w": info["width"],
                "n_obj": n_obj, "n_small_ignored": n_small,
                "n_crowd": sum(a.get("iscrowd", 0) for a in anns.get(i, []))}

    meta, done = [], 0
    with ThreadPoolExecutor(threads) as ex:
        for m in ex.map(one, ids):
            meta.append(m)
            done += 1
            if done % 500 == 0 or done == len(ids):
                print(f"  {split}: {done}/{len(ids)}", flush=True)
    meta_path = os.path.join(root, f"meta_{split}.json" if cache_name == "cache" else f"meta_{cache_name}_{split}.json")
    if not all(m.get("cached") for m in meta):
        with open(meta_path, "w") as f:
            json.dump(meta, f)
    n = [m["n_obj"] for m in meta]
    print(f"  {split}: {len(meta)} 張，平均每張 {np.mean(n):.2f} 個物件，最多 {max(n)} 個，"
          f"沒有物件的 {sum(v == 0 for v in n)} 張")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="資料放哪")
    ap.add_argument("--splits", default=os.path.join(HERE, "splits"), help="圖片編號清單放哪")
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=0, help="0 = val2017 全部")
    ap.add_argument("--n_extra", type=int, default=20000, help="train_extra 要再抽幾張（12/19 加大訓練集）")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--min_area", type=int, default=64, help="縮圖後小於這個像素數的物件不計分")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resplit", action="store_true", help="忽略已有的清單，重新抽")
    ap.add_argument("--cache_name", default="cache", help="快取資料夾名稱（640 版用 cache640）")
    ap.add_argument("--only", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test", "train_extra"])
    args = ap.parse_args()

    os.makedirs(args.root, exist_ok=True)
    ann_dir = get_annotations(args.root)
    tr_images, tr_anns = load_coco(os.path.join(ann_dir, "instances_train2017.json"))
    va_images, va_anns = load_coco(os.path.join(ann_dir, "instances_val2017.json"))
    splits = choose_splits(args, tr_images, tr_anns, va_images, va_anns)
    if "train_extra" in args.only:
        splits["train_extra"] = choose_extra(args, tr_images, tr_anns, splits)
    for s in args.only:
        images, anns = (va_images, va_anns) if s == "test" else (tr_images, tr_anns)
        process(args.root, s, splits[s], images, anns, args.size, args.min_area, args.threads, args.cache_name)
    print("完成")


if __name__ == "__main__":
    main()
