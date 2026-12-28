"""隣のタイルでの確認（HANDOVER 9.24・9.25）の、位置と番号の計算だけをまとめた部品。

考え方：1タイルの照合で出た1位（地点・タイル番号・回転）を「仮の答え」とし、写真に写っている隣のタイルも
別に全登録タイルと照合する。隣のタイル自身の1位が「仮の答えの地点の、その位置にあるはずのタイル・同じ回転」なら
一致。1枚でも一致すれば受理、なければ（確かめられる隣が写っていない場合も）棄却。しきい値はない。

照合そのものは step4_teian_grout.check_neighbours が行う。正解ラベルはどこでも使わない。
"""
from __future__ import annotations

import cv2
import numpy as np

from step4_teian import order_quad

# 写真の中での隣の方向。選んだタイルの四隅（order_quad の順＝左上から時計回り）を単位正方形とみたときの移動量。
SIDES = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}
SIDE_TEXT = {"right": "右", "left": "左", "up": "上", "down": "下"}
# 計算した位置と検出済みの候補がこれ以上重なれば、候補の四隅を使う（同じタイルとみなす）。
SAME_TILE_IOU = 0.7
# 特徴点がこれより少ない隣のタイルは確認に使わない。
MIN_POINTS = 100


def expected_tile(tile: int, turns: int, side: str):
    """仮の答えのタイル番号（1=左上,2=右上,3=左下,4=右下）と回転から、写真で side 側にあるはずのタイル番号。

    登録した2×2の外になるときは None。回転は rotate_features と同じ向き（(x, y) → (y, S-x) を turns 回）。
    """
    dx, dy = SIDES[side]
    for _ in range(turns % 4):
        dx, dy = dy, -dx
    column, row = (tile - 1) % 2 + dx, (tile - 1) // 2 + dy
    return row * 2 + column + 1 if 0 <= column <= 1 and 0 <= row <= 1 else None


def overlap_ratio(a, b) -> float:
    a, b = np.float32(a), np.float32(b)
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / max(abs(cv2.contourArea(a)) + abs(cv2.contourArea(b)) - inter, 1)


def neighbour_quad(main_quad, side: str, shape, candidates=()) -> dict:
    """選んだタイルの四隅を格子として1マス延長し、side 側の隣のタイルの四隅を求める。

    戻り値の status：ok／behind（カメラの後ろ側）／outside（写真に全体が写っていない）／bad_shape。
    turn_offset：order_quad で四隅の開始角がずれた回数。隣のタイルの回転を選んだタイルの向きにそろえるのに使う。
    """
    main_quad = np.float32(main_quad)
    dx, dy = SIDES[side]
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), main_quad)
    corners = np.array([[dx, dy, 1], [dx + 1, dy, 1], [dx + 1, dy + 1, 1], [dx, dy + 1, 1]], float) @ matrix.T
    if (corners[:, 2] <= 0).any():
        return {"status": "behind"}
    quad, source = np.float32(corners[:, :2] / corners[:, 2:]), "grid"
    best = max(candidates, key=lambda q: overlap_ratio(q, quad), default=None)
    if best is not None and overlap_ratio(best, quad) >= SAME_TILE_IOU:
        shifts = [np.linalg.norm(np.roll(best, -s, axis=0) - quad, axis=1).sum() for s in range(4)]
        quad, source = np.float32(np.roll(best, -int(np.argmin(shifts)), axis=0)), "detected"
    height, width = shape[:2]
    if quad.min() < 0 or quad[:, 0].max() > width - 1 or quad[:, 1].max() > height - 1:
        return {"status": "outside", "source": source}
    try:
        ordered = order_quad(quad)
    except ValueError:
        return {"status": "bad_shape", "source": source}
    offset = int(np.argmin([np.linalg.norm(np.roll(quad, -s, axis=0) - ordered) for s in range(4)]))
    return {"status": "ok", "source": source, "quad": quad, "turn_offset": offset}
