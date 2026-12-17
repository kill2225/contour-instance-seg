"""make_toy_data.py — 產生假資料，用來確認整條流程是對的（不需要 COCO）

每張圖是雜訊背景上放幾個顏色不同的橢圓和方塊，故意讓一部分互相貼著或重疊。
這種圖很簡單，程式如果是對的，contour 模型應該幾乎都數對，
而 region 模型在相黏的圖上會少算。資料格式和 prepare_data.py 做出來的快取一樣。

用法：
    python make_toy_data.py --root toy_data
"""
import argparse
import os

import cv2
import numpy as np

from dataset import imwrite


def make_one(rng, size=256):
    img = rng.randint(90, 130, (size, size, 3)).astype(np.uint8)
    inst = np.zeros((size, size), np.uint16)
    n = rng.randint(1, 7)
    cx, cy = rng.randint(40, size - 40, 2)
    k = 0
    for _ in range(n):
        if rng.rand() < 0.6:  # 六成機率放在上一個旁邊，製造相黏／重疊
            cx = int(np.clip(cx + rng.randint(-45, 46), 20, size - 20))
            cy = int(np.clip(cy + rng.randint(-45, 46), 20, size - 20))
        else:
            cx, cy = rng.randint(30, size - 30, 2)
        a, b = rng.randint(14, 40, 2)
        color = tuple(int(c) for c in rng.randint(0, 256, 3))
        k += 1
        if rng.rand() < 0.5:
            ang = int(rng.randint(0, 180))
            cv2.ellipse(img, (int(cx), int(cy)), (int(a), int(b)), ang, 0, 360, color, -1)
            cv2.ellipse(inst, (int(cx), int(cy)), (int(a), int(b)), ang, 0, 360, k, -1)
        else:
            p0, p1 = (int(cx - a), int(cy - b)), (int(cx + a), int(cy + b))
            cv2.rectangle(img, p0, p1, color, -1)
            cv2.rectangle(inst, p0, p1, k, -1)
    # 被完全蓋住或剩太少的物件拿掉，編號重排
    areas = np.bincount(inst.ravel(), minlength=k + 1)
    remap = np.zeros(k + 1, np.uint16)
    new = 0
    for i in range(1, k + 1):
        if areas[i] >= 64:
            new += 1
            remap[i] = new
        elif areas[i] > 0:
            remap[i] = 65535
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, remap[inst]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="toy_data")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n", type=int, nargs=3, default=[600, 100, 100], help="train val test 各幾張")
    args = ap.parse_args()
    rng = np.random.RandomState(0)
    for split, n in zip(("train", "val", "test"), args.n):
        d = os.path.join(args.root, "cache", split)
        os.makedirs(d, exist_ok=True)
        for i in range(n):
            img, inst = make_one(rng, args.size)
            imwrite(os.path.join(d, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            imwrite(os.path.join(d, f"{i:05d}.png"), inst)
        print(split, n, "張 →", d)


if __name__ == "__main__":
    main()
