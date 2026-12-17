"""visualize.py — 畫出老師示意圖那種三連圖：原圖 → 邊界圖 → 輪廓疊回原圖"""
import cv2
import numpy as np

from boundary import IGNORE, boundary_map

_rng = np.random.RandomState(7)
_COLORS = _rng.randint(60, 256, (4096, 3)).tolist()


def draw_contours(img_bgr, contours, thickness=2):
    out = img_bgr.copy()
    for i, cs in enumerate(contours):
        cv2.polylines(out, [c.astype(np.int32) for c in cs], True, _COLORS[i % 4096], thickness)
    return out


def _label(img, text):
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def panel(img_rgb, prob, contours, gt_inst=None, mode="contour"):
    """回傳一張橫向拼起來的 BGR 圖。

    1 原圖｜2 模型輸出的邊界圖（region 模式是前景圖）｜3 預測輪廓疊回原圖｜4 標註的輪廓（有給才畫）
    """
    img = np.ascontiguousarray(img_rgb[:, :, ::-1])
    p = prob[1] if mode == "contour" else prob[0]
    pmap = cv2.cvtColor((p * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    pred = draw_contours(img, contours)
    tiles = [_label(img.copy(), "image"),
             _label(pmap, "boundary map" if mode == "contour" else "foreground map"),
             _label(pred, f"pred: {len(contours)} objects")]
    if gt_inst is not None:
        gt = np.where(gt_inst == IGNORE, 0, gt_inst)
        g = img.copy()
        bd = boundary_map(gt, 8) > 0
        g[bd] = (0, 255, 0)
        g[gt_inst == IGNORE] = (g[gt_inst == IGNORE] * 0.4).astype(np.uint8)
        tiles.append(_label(g, f"GT: {int(gt.max())} objects"))
    return np.concatenate(tiles, 1)
