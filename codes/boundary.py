"""boundary.py — 由「物件編號圖」產生邊界圖

物件編號圖 inst：每個像素寫它屬於第幾個物件，0 是背景，IGNORE 是不計分的區域。

邊界的定義（課本）：一個前景像素，只要鄰居裡有一格「不屬於同一個物件」，它就是邊界。
- 鄰居可以是背景，也可以是另一個物件，所以兩個相黏的物件中間也會有邊界線。
- 圖片外面當成背景，所以貼著圖片邊緣的物件，輪廓一樣是封閉的。
- neigh=4：只看上下左右；neigh=8：連斜角也看（邊界會比較厚）。

直接執行這個檔案會印出兩個小例子，用來驗證程式是對的：
    python boundary.py
"""
import cv2
import numpy as np

IGNORE = 65535  # 不計分的區域（COCO 的 crowd、太小的物件）

N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
N8 = N4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def boundary_map(inst, neigh=4, width=1):
    """回傳和 inst 一樣大的 0/1 圖，1 代表邊界像素。

    width > 1 時，把邊界線往物件裡外加粗（仍限制在前景內）。
    """
    assert neigh in (4, 8), "neigh 只能是 4 或 8"
    inst = np.asarray(inst)
    h, w = inst.shape
    pad = np.zeros((h + 2, w + 2), inst.dtype)  # 外面補一圈 0（背景）
    pad[1:-1, 1:-1] = inst

    differs = np.zeros((h, w), bool)
    for dy, dx in (N4 if neigh == 4 else N8):
        neighbour = pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        differs |= neighbour != inst

    is_object = (inst > 0) & (inst != IGNORE)
    bd = differs & is_object
    if width > 1:
        shape = cv2.MORPH_CROSS if neigh == 4 else cv2.MORPH_RECT
        kernel = cv2.getStructuringElement(shape, (3, 3))
        bd = cv2.dilate(bd.astype(np.uint8), kernel, iterations=width - 1) > 0
        bd &= is_object
    return bd.astype(np.uint8)


def _demo():
    # 例子 1：老師投影片第 4 頁的圖。圈起來的那格（第 4 列第 3 行）
    # 上下左右都是前景，只有右上斜角是背景。
    teacher = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ])
    b4, b8 = boundary_map(teacher, 4), boundary_map(teacher, 8)
    print("例子 1：老師的圖，前景", int((teacher > 0).sum()), "格")
    print("  四鄰域邊界", int(b4.sum()), "格；圈起來那格 =", int(b4[3, 2]))
    print("  八鄰域邊界", int(b8.sum()), "格；圈起來那格 =", int(b8[3, 2]))
    assert b4[3, 2] == 0 and b8[3, 2] == 1 and b4.sum() == 9 and b8.sum() == 10

    # 例子 2：兩個 3x4 的物件左右相黏。
    cats = np.zeros((6, 8), int)
    cats[1:5, 1:4] = 1
    cats[1:5, 4:7] = 2
    b = boundary_map(cats, 4)
    interior = (cats > 0) & (b == 0)
    n_fg = cv2.connectedComponents((cats > 0).astype(np.uint8), connectivity=4)[0] - 1
    n_in = cv2.connectedComponents(interior.astype(np.uint8), connectivity=4)[0] - 1
    print("例子 2：兩個相黏的物件")
    print("  邊界圖：\n" + "\n".join("  " + " ".join(map(str, r)) for r in b))
    print("  只看前景，連通塊 =", n_fg, "；前景去掉邊界，連通塊 =", n_in)
    assert n_fg == 1 and n_in == 2
    print("通過")


if __name__ == "__main__":
    _demo()
