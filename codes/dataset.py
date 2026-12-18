"""dataset.py — 讀資料、做標籤

資料先由 prepare_data.py 整理成「快取」：
    <data_root>/cache/<split>/<image_id>.jpg   縮成 512x512 的圖
    <data_root>/cache/<split>/<image_id>.png   物件編號圖（16 位元：0 背景、1..N 物件、65535 不計分）

訓練時才從物件編號圖算出前景圖和邊界圖，所以換四鄰域／八鄰域不用重做快取。
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from boundary import IGNORE, boundary_map

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------- 讀寫圖檔（路徑有中文也能用） ----------
def imread(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, np.uint8), flag)


def imwrite(path, img, params=None):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, params or [])
    if not ok:
        raise IOError(f"寫不出 {path}")
    buf.tofile(path)


# ---------- COCO 標註 → 物件編號圖 ----------
def rle_to_mask(rle):
    """COCO 沒壓縮的 RLE（crowd 用的）解成 0/1 圖。壓縮過的回傳 None。"""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, str):
        return None
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((h, w), order="F")


def build_instance_map(anns, orig_h, orig_w, size=512, min_area=64):
    """把一張圖的所有標註畫成物件編號圖。

    - 每張圖保留所有物件（不是只取最大的）。
    - 大的先畫、小的後畫，重疊的地方算小物件的（小物件通常在前面）。
    - crowd（一群人那種沒分開標的）和縮圖後不到 min_area 像素的物件，標成 IGNORE，
      訓練和評估都不算。
    回傳：(編號圖, 物件數, 因為太小被忽略的數量)
    """
    sx, sy = size / orig_w, size / orig_h
    inst = np.zeros((size, size), np.uint16)

    for a in anns:
        seg = a.get("segmentation")
        if a.get("iscrowd", 0) == 1 or isinstance(seg, dict):
            m = rle_to_mask(seg) if isinstance(seg, dict) else None
            if m is None:  # 解不出來就用外框
                x, y, w, h = a["bbox"]
                m = np.zeros((orig_h, orig_w), np.uint8)
                m[int(y):int(y + h) + 1, int(x):int(x + w) + 1] = 1
            m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
            inst[m > 0] = IGNORE

    objs = [a for a in anns
            if a.get("iscrowd", 0) == 0 and isinstance(a.get("segmentation"), list) and a["segmentation"]]
    objs.sort(key=lambda a: -a.get("area", 0))
    k = 0
    for a in objs:
        polys = []
        for p in a["segmentation"]:
            pts = np.asarray(p, np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                pts = pts * (sx, sy)
                polys.append(np.round(pts).astype(np.int32))
        if not polys:
            continue
        k += 1
        for poly in polys:  # 一塊一塊畫，避免同一物件的兩塊互相挖洞
            cv2.fillPoly(inst, [poly], k)

    areas = np.bincount(inst.ravel(), minlength=65536)
    remap = np.zeros(65536, np.uint16)
    remap[IGNORE] = IGNORE
    n_obj, n_small = 0, 0
    for i in range(1, k + 1):
        if areas[i] >= min_area:
            n_obj += 1
            remap[i] = n_obj
        elif areas[i] > 0:
            remap[i] = IGNORE
            n_small += 1
    return remap[inst], n_obj, n_small


# ---------- 資料增強（只在訓練時用） ----------
def random_scale_crop(img, inst, lo=0.6):
    """隨機裁一塊（邊長是原圖的 lo～1 倍），再放大回原大小。物件會變大，邊界會重新算成 1 格粗。"""
    h, w = inst.shape
    s = np.random.uniform(lo, 1.0)
    ch, cw = int(h * s), int(w * s)
    y, x = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
    img = cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    inst = cv2.resize(inst[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_NEAREST)
    return img, inst


def color_jitter(img, b=0.2, c=0.2, sat=0.2):
    """隨機調亮度、對比、飽和度（各 ±20%）。"""
    x = img.astype(np.float32)
    x = x * np.random.uniform(1 - b, 1 + b)
    m = x.mean()
    x = (x - m) * np.random.uniform(1 - c, 1 + c) + m
    gray = x.mean(2, keepdims=True)
    x = (x - gray) * np.random.uniform(1 - sat, 1 + sat) + gray
    return np.clip(x, 0, 255).astype(np.uint8)


# ---------- 訓練／評估用的資料集 ----------
class CocoCache(Dataset):
    """回傳一個 dict：
        image  [3,H,W]  已正規化的圖
        target [2,H,W]  第 0 張是前景圖，第 1 張是邊界圖
        valid  [H,W]    1 = 要算損失，0 = 不計分
        inst   [H,W]    物件編號圖（評估時用，推論不會讀它）
        id     圖片編號
    """

    def __init__(self, data_root, split, neigh=4, bd_width=1, train=False, limit=0, offset=0, aug=False):
        self.dir = os.path.join(data_root, "cache", split)
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"找不到 {self.dir}，請先跑 prepare_data.py")
        self.ids = sorted(f[:-4] for f in os.listdir(self.dir) if f.endswith(".png"))
        if offset:  # 跳過前 offset 張（驗證集前幾張留給挑模型、調門檻）
            self.ids = self.ids[offset:]
        if limit:
            self.ids = self.ids[:limit]
        self.neigh, self.bd_width, self.train, self.aug = neigh, bd_width, train, aug

    def __len__(self):
        return len(self.ids)

    def load_raw(self, i):
        """回傳 (RGB 圖 uint8, 物件編號圖 uint16)，沒有正規化，畫圖用。"""
        name = os.path.join(self.dir, self.ids[i])
        img = imread(name + ".jpg")[:, :, ::-1]
        inst = imread(name + ".png", cv2.IMREAD_UNCHANGED)
        return np.ascontiguousarray(img), inst

    def __getitem__(self, i):
        img, inst = self.load_raw(i)
        if self.train and torch.rand(1).item() < 0.5:  # 左右翻轉
            img = np.ascontiguousarray(img[:, ::-1])
            inst = np.ascontiguousarray(inst[:, ::-1])
        if self.train and self.aug:  # 12/18 審查後加的資料增強（--aug）
            img, inst = random_scale_crop(img, inst)
            img = color_jitter(img)

        valid = inst != IGNORE
        fg = (inst > 0) & valid
        bd = boundary_map(inst, self.neigh, self.bd_width)

        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "target": torch.from_numpy(np.stack([fg, bd]).astype(np.float32)),
            "valid": torch.from_numpy(valid.astype(np.float32)),
            "inst": torch.from_numpy(inst.astype(np.int32)),
            "id": self.ids[i],
        }
