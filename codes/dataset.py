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


def random_scale_crop2(img, inst, lo=0.6, hi=1.6, min_area=64):
    """雙向縮放（12/19，neon 指出舊版只放大）：s 是「取景框邊長 ÷ 原圖邊長」，在 lo～hi 之間隨機取。

    - s < 1：裁一塊放大（物件變大，和舊版一樣）。
    - s > 1：取景框比原圖大，原圖隨機放在框裡、其餘補黑（背景），整框縮回原大小 → 物件變小。
      例如 s = 1.5，物件邊長變成 2/3、面積變成 0.44 倍：中物件會變成小物件，模型多看到小物件的樣子。
    放大縮小後，面積不到 min_area 的物件（被裁到只剩一角、或縮得太小）標成不計分，
    和標註的規則一樣（縮圖後不到 64 像素的不計分）。
    """
    h, w = inst.shape
    s = np.random.uniform(lo, hi)
    ch, cw = int(round(h * s)), int(round(w * s))
    if s <= 1:
        y, x = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
        img, inst = img[y:y + ch, x:x + cw], inst[y:y + ch, x:x + cw]
    else:
        y, x = np.random.randint(0, ch - h + 1), np.random.randint(0, cw - w + 1)
        big_img = np.zeros((ch, cw, 3), img.dtype)
        big_inst = np.zeros((ch, cw), inst.dtype)
        big_img[y:y + h, x:x + w], big_inst[y:y + h, x:x + w] = img, inst
        img, inst = big_img, big_inst
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR)
    inst = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
    areas = np.bincount(inst.ravel(), minlength=IGNORE + 1)
    small = (areas > 0) & (areas < min_area)
    small[0] = small[IGNORE] = False
    if small.any():
        inst = np.where(small[inst], IGNORE, inst).astype(inst.dtype)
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


# ---------- 損失的逐像素權重（12/18 小物件實驗） ----------
def size_weight(inst, ref=4096.0, wmax=10.0):
    """小物件加權：物件裡每一格乘上 sqrt(ref / 物件面積)，限制在 1～wmax。

    沒加權時，一個 10×10 的杯子只有 100 格，一張桌子有 4 萬格，杯子對損失幾乎沒影響。
    ref = 4096（64×64）：比 64×64 小的物件才加權；10×10 的物件權重 6.4，最小的 8×8 物件權重 8。
    背景和不計分區域權重是 1。
    """
    ids, cnt = np.unique(inst, return_counts=True)
    lut = np.ones(65536, np.float32)
    for k, c in zip(ids, cnt):
        if 0 < k < IGNORE:
            lut[k] = min(max(np.sqrt(ref / c), 1.0), wmax)
    return lut[inst]


def contact_weight(inst, w0=10.0, sigma=5.0):
    """相黏處加權（U-Net 原論文 Ronneberger et al. 2015 的權重圖）：

        w(x) = w0 · exp(-(d1 + d2)² / (2σ²))

    d1、d2 是這一格到「最近」和「第二近」物件的距離（在物件裡面，d1 = 0）。
    兩個物件貼在一起或只隔幾格的地方，d1 + d2 很小，權重接近 w0；離其他物件越遠越接近 0。
    回傳的是「額外」權重，用的時候是 1 + w(x)。少於兩個物件的圖全部是 0。
    """
    ids = [k for k in np.unique(inst) if 0 < k < IGNORE]
    if len(ids) < 2:
        return np.zeros(inst.shape, np.float32)
    d1 = np.full(inst.shape, 1e6, np.float32)
    d2 = np.full(inst.shape, 1e6, np.float32)
    for k in ids:
        d = cv2.distanceTransform((inst != k).astype(np.uint8), cv2.DIST_L2, 3)
        d2 = np.minimum(d2, np.maximum(d1, d))
        d1 = np.minimum(d1, d)
    return (w0 * np.exp(-((d1 + d2) ** 2) / (2 * sigma ** 2))).astype(np.float32)


# ---------- 訓練／評估用的資料集 ----------
class CocoCache(Dataset):
    """回傳一個 dict：
        image  [3,H,W]  已正規化的圖
        target [2,H,W]  第 0 張是前景圖，第 1 張是邊界圖
        valid  [H,W]    1 = 要算損失，0 = 不計分
        inst   [H,W]    物件編號圖（評估時用，推論不會讀它）
        weight [H,W]    損失的逐像素權重（沒開小物件／相黏加權時全是 1）
        id     圖片編號

    cache：快取資料夾名稱（cache = 512，cache640 = 640）。
    gt_cache：評估用的標註從哪個快取讀。640 的模型也用 512 的標註打分，和其他模型才公平；
              這時 inst 是 512 的，image／target 是 640 的（後處理完再把結果縮回 512 比）。
    """

    def __init__(self, data_root, split, neigh=4, bd_width=1, train=False, limit=0, offset=0, aug=False,
                 cache="cache", gt_cache=None, size_w=0.0, size_wmax=10.0, contact_w0=0.0, contact_sigma=5.0,
                 aug2=False):
        self.dir = os.path.join(data_root, cache, split)
        self.gt_dir = os.path.join(data_root, gt_cache, split) if gt_cache and gt_cache != cache else None
        self.size_w, self.size_wmax, self.contact_w0, self.contact_sigma = size_w, size_wmax, contact_w0, contact_sigma
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(f"找不到 {self.dir}，請先跑 prepare_data.py")
        self.ids = sorted(f[:-4] for f in os.listdir(self.dir) if f.endswith(".png"))
        if offset:  # 跳過前 offset 張（驗證集前幾張留給挑模型、調門檻）
            self.ids = self.ids[offset:]
        if limit:
            self.ids = self.ids[:limit]
        self.neigh, self.bd_width, self.train, self.aug, self.aug2 = neigh, bd_width, train, aug, aug2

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
        if self.train and self.aug2:  # 12/19：雙向縮放（--aug2）
            img, inst = random_scale_crop2(img, inst)
            img = color_jitter(img)
        elif self.train and self.aug:  # 12/18 審查後加的資料增強（--aug，只放大）
            img, inst = random_scale_crop(img, inst)
            img = color_jitter(img)

        valid = inst != IGNORE
        fg = (inst > 0) & valid
        bd = boundary_map(inst, self.neigh, self.bd_width)
        weight = np.ones(inst.shape, np.float32)
        if self.size_w > 0:
            weight *= size_weight(inst, self.size_w, self.size_wmax)
        if self.contact_w0 > 0:
            weight *= 1.0 + contact_weight(inst, self.contact_w0, self.contact_sigma)

        gt = inst
        if self.gt_dir:
            gt = imread(os.path.join(self.gt_dir, self.ids[i] + ".png"), cv2.IMREAD_UNCHANGED)

        x = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return {
            "image": torch.from_numpy(x.transpose(2, 0, 1).copy()),
            "target": torch.from_numpy(np.stack([fg, bd]).astype(np.float32)),
            "valid": torch.from_numpy(valid.astype(np.float32)),
            "weight": torch.from_numpy(weight),
            "inst": torch.from_numpy(gt.astype(np.int32)),
            "id": self.ids[i],
        }
