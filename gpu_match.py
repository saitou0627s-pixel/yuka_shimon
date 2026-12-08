"""照合の重い2処理をGPUで行う（--device gpu）。結果はCPU版と完全に同じになるように作る。

GPUに移すのは次の2つだけ（合成データの計測で照合時間の約95%）。
  1. spatial_matches   ：登録点ごとに、18px以内でHamming距離が最小の撮影点を選ぶ
  2. validate_alignment：Homographyで重ねた登録点ごとに、5px以内にHamming距離100以下の点があるか
RANSAC・Homography推定・判定はCPU版をそのまま使う。

CPU版は点を1個ずつPythonで回している。GPU版は「登録点×撮影点」の表をまとめて計算する。
  * 座標の距離：全組の二乗距離を同じ精度（float64）で計算し、半径以内かを判定する
  * Hamming距離：記述子を0/1の256列に展開し、行列積で一致ビット数を数える
      Hamming = (aの1の数) + (bの1の数) − 2 ×（両方1のビット数）　※整数のまま正確に求まる
  * 同じ距離の候補が複数あるとき、CPU版と同じ順番（3×3の升目を上から、升目内は点番号順）で先頭を選ぶ
  * 1対1にする処理（距離・登録点番号の順に並べ、使われていない撮影点だけ採用）もCPU版と同じ
同じ記述子の組（4回転は座標だけが違う）では、Hamming距離の表を1回だけ計算して使い回す。

GPU（CUDA）が使えるのはNVIDIAのGPUだけ。CuPyを入れる：
  pip install cupy-cuda12x        （ドライバがCUDA 12系のとき。nvidia-smi右上の「CUDA Version」で確認）
確認：python gpu_match.py --self-test        （numpyで同じ計算をして、CPU版と一致するかを検査）
      python gpu_match.py --self-test --gpu  （GPUでも一致するかを検査）
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import sys
import time

import cv2
import numpy as np


class MatchBackend:
    """xp に numpy（検査用）か cupy（GPU）を渡す。どちらも同じコードで動く。"""

    def __init__(self, xp, name: str, cache_size: int = 1024):
        self.xp = xp
        self.name = name
        self.cache_size = cache_size
        self._bits = OrderedDict()   # id(記述子配列) -> (配列, 0/1展開, 1の数)
        self._last_ham = None        # (登録記述子, 撮影記述子, Hamming表)

    # ---------- 共通の下準備 ----------
    def _to_host(self, value):
        return value.get() if hasattr(value, "get") else np.asarray(value)

    def _descriptor_bits(self, descriptors: np.ndarray):
        key = id(descriptors)
        entry = self._bits.get(key)
        if entry is not None and entry[0] is descriptors:
            self._bits.move_to_end(key)
            return entry[1], entry[2]
        xp = self.xp
        bits = xp.asarray(np.unpackbits(np.ascontiguousarray(descriptors, np.uint8), axis=1))
        ones = bits.sum(axis=1, dtype=xp.int32)
        # 配列そのものを持つので、使用中にidが別の配列へ再利用されることはない。
        self._bits[key] = (descriptors, bits, ones)
        while len(self._bits) > self.cache_size:
            self._bits.popitem(last=False)
        return bits, ones

    def hamming_table(self, desc1: np.ndarray, desc2: np.ndarray):
        """全組のHamming距離（int32、行=desc1、列=desc2）。"""
        last = self._last_ham
        if last is not None and last[0] is desc1 and last[1] is desc2:
            return last[2]
        xp = self.xp
        b1, n1 = self._descriptor_bits(desc1)
        b2, n2 = self._descriptor_bits(desc2)
        # 0/1の積和は最大256。float32の行列積でも整数として正確に求まる。
        both = b1.astype(xp.float32) @ b2.astype(xp.float32).T
        table = n1[:, None] + n2[None, :] - 2 * xp.rint(both).astype(xp.int32)
        self._last_ham = (desc1, desc2, table)
        return table

    def _squared_distance(self, points_a, points_b):
        """CPU版と同じ (dx)^2 + (dy)^2 を同じ精度で計算する。"""
        xp = self.xp
        dtype = np.result_type(points_a.dtype, points_b.dtype)
        a = xp.asarray(points_a, dtype=dtype)
        b = xp.asarray(points_b, dtype=dtype)
        dx = b[None, :, 0] - a[:, None, 0]
        dy = b[None, :, 1] - a[:, None, 1]
        return dx * dx + dy * dy, a, b

    # ---------- 1. 対応点の探索 ----------
    def spatial_matches(self, registered: dict, query: dict, c):
        reg_points, query_points = registered["points"], query["points"]
        if not len(reg_points) or not len(query_points):
            return []
        xp = self.xp
        radius = c.spatial_radius
        d2, reg_dev, query_dev = self._squared_distance(reg_points, query_points)
        near = d2 <= radius ** 2
        # CPU版の候補の並び順：升目を (dy, dx) = (-1,-1),(-1,0),…,(1,1) の順、升目内は点番号順。
        reg_cell = xp.floor(reg_dev / radius).astype(xp.int64)
        query_cell = xp.floor(query_dev / radius).astype(xp.int64)
        cell_order = ((query_cell[None, :, 1] - reg_cell[:, None, 1] + 1) * 3
                      + (query_cell[None, :, 0] - reg_cell[:, None, 0] + 1))
        count = len(query_points)
        order = cell_order * count + xp.arange(count, dtype=xp.int64)[None, :]
        hamming = self.hamming_table(registered["descriptors"], query["descriptors"])
        span = 9 * count
        key = hamming.astype(xp.int64) * span + order
        key = xp.where(near, key, xp.int64(np.iinfo(np.int64).max))
        best_target = xp.argmin(key, axis=1)
        best_key = xp.take_along_axis(key, best_target[:, None], axis=1)[:, 0]
        has = best_key != np.iinfo(np.int64).max
        best_distance = xp.where(has, best_key // span, 0)
        accepted = has & (best_distance <= c.hamming)
        sources = np.flatnonzero(self._to_host(accepted))
        targets = self._to_host(best_target)[sources].astype(np.int64)
        distances = self._to_host(best_distance)[sources].astype(np.int64)
        # CPU版：(距離, 登録点, 撮影点) の昇順に並べ、未使用の撮影点だけ採用。登録点は重複しない。
        ranked = np.lexsort((sources, distances))
        targets_sorted = targets[ranked]
        _, first = np.unique(targets_sorted, return_index=True)
        keep = ranked[np.sort(first)]
        return [cv2.DMatch(int(s), int(t), float(d))
                for s, t, d in zip(sources[keep], targets[keep], distances[keep])]

    # ---------- 2. 一致割合 ----------
    def validate_alignment(self, points1, desc1, points2, desc2, homography, query_shape, c):
        result = {"denominator": len(points1), "projected_inside": 0,
                  "with_nearby_feature": 0, "hamming_le_100": 0,
                  "fraction": 0.0, "success": False, "homography_available": False}
        if homography is None or not len(points1):
            return result
        result["homography_available"] = True
        # 射影と画像内判定はCPU版と同じ式（numpy）。
        projected_h = np.column_stack((points1, np.ones(len(points1)))) @ homography.T
        finite = np.isfinite(projected_h).all(axis=1) & (np.abs(projected_h[:, 2]) > 1e-12)
        projected = np.full((len(points1), 2), np.nan, dtype=np.float64)
        projected[finite] = projected_h[finite, :2] / projected_h[finite, 2, None]
        height, width = query_shape
        inside = finite & (projected[:, 0] >= 0) & (projected[:, 0] < width)
        inside &= (projected[:, 1] >= 0) & (projected[:, 1] < height)
        result["projected_inside"] = int(inside.sum())
        rows = np.flatnonzero(inside)
        if len(rows) and len(points2):
            xp = self.xp
            d2, _, _ = self._squared_distance(projected[rows], np.asarray(points2))
            near = d2 <= c.validation_radius_px ** 2
            hamming = self.hamming_table(desc1, desc2)[xp.asarray(rows)]
            result["with_nearby_feature"] = int(near.any(axis=1).sum())
            result["hamming_le_100"] = int((near & (hamming <= c.validation_hamming)).any(axis=1).sum())
        result["fraction"] = result["hamming_le_100"] / len(points1)
        result["success"] = result["fraction"] > c.validation_threshold
        return result

    # ---------- 3. RANSAC（--ransac-mode best のときだけGPU） ----------
    def paper_ransac(self, src: np.ndarray, dst: np.ndarray, c):
        """step3_senko_saigen.paper_ransac と同じ結果を返す。

        first：CPU版をそのまま呼ぶ（最初に条件を満たしたモデルで止まるので軽い）。
        best ：3対応の選び方（乱数）と第3対応の検査はCPU版と同じコードでCPUで行い、重い「検査に通った全モデルの
               対応数の数え上げ」だけをGPUでまとめて行う。式と計算順はCPU版と同じ（掛け算・足し算を1つずつ）。
               最後に、最大に近いモデルだけCPU版の式で数え直して確定する（数値の丸めで結果が変わらないように）。
        """
        from step3_senko_saigen import paper_ransac as cpu_ransac
        if c.ransac_mode != "best":
            return cpu_ransac(src, dst, c)
        count = len(src)
        empty_mask = np.zeros(count, dtype=bool)
        details = {"trials": 0, "full_checks": 0, "best_consensus": 0}
        if count < c.min_consensus:
            return None, empty_mask, details
        xp = self.xp
        rng = np.random.default_rng(c.random_seed)
        tol_sq = c.geometry_tolerance_px ** 2
        params = []  # 検査に通ったモデルの (試行番号, a, b, tx, ty)
        for start in range(0, c.ransac_trials, 2048):
            # ---- ここから step3_senko_saigen.paper_ransac と同じ（乱数の使い方・式を変えない） ----
            batch_size = min(2048, c.ransac_trials - start)
            triples = rng.integers(0, count, size=(batch_size, 3))
            repeated = ((triples[:, 0] == triples[:, 1])
                        | (triples[:, 0] == triples[:, 2])
                        | (triples[:, 1] == triples[:, 2]))
            while repeated.any():
                triples[repeated] = rng.integers(0, count, size=(int(repeated.sum()), 3))
                repeated = ((triples[:, 0] == triples[:, 1])
                            | (triples[:, 0] == triples[:, 2])
                            | (triples[:, 1] == triples[:, 2]))
            p0, p1, p2 = (src[triples[:, i]] for i in range(3))
            q0, q1, q2 = (dst[triples[:, i]] for i in range(3))
            u, v = p1 - p0, q1 - q0
            denominator = (u * u).sum(axis=1)
            safe_denominator = np.maximum(denominator, 1e-12)
            a = (u * v).sum(axis=1) / safe_denominator
            b = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / safe_denominator
            tx = q0[:, 0] - a * p0[:, 0] + b * p0[:, 1]
            ty = q0[:, 1] - b * p0[:, 0] - a * p0[:, 1]
            predicted = np.column_stack((a * p2[:, 0] - b * p2[:, 1] + tx,
                                         b * p2[:, 0] + a * p2[:, 1] + ty))
            tri_src = u[:, 0] * (p2 - p0)[:, 1] - u[:, 1] * (p2 - p0)[:, 0]
            tri_dst = v[:, 0] * (q2 - q0)[:, 1] - v[:, 1] * (q2 - q0)[:, 0]
            passes = (denominator > 1e-12) & ((v * v).sum(axis=1) > 1e-12)
            passes &= (np.abs(tri_src) > 1e-9) & (np.abs(tri_dst) > 1e-9)
            passes &= ((predicted - q2) ** 2).sum(axis=1) <= tol_sq
            # ---- ここまで同じ ----
            ids = np.flatnonzero(passes)
            if len(ids):
                params.append(np.column_stack((start + ids, a[ids], b[ids], tx[ids], ty[ids])))
            details["trials"] = start + batch_size
        if not params:
            return None, empty_mask, details
        params = np.concatenate(params)
        details["full_checks"] = len(params)
        sx, sy = xp.asarray(src[:, 0])[None, :], xp.asarray(src[:, 1])[None, :]
        dx, dy = xp.asarray(dst[:, 0])[None, :], xp.asarray(dst[:, 1])[None, :]
        counts = []
        chunk = max(1, min(4096, 4_000_000 // max(count, 1)))
        for lo in range(0, len(params), chunk):
            block = xp.asarray(params[lo:lo + chunk])
            ca, cb = block[:, 1:2], block[:, 2:3]
            # CPU版（best）と同じ式・順番：x = ca*sx - cb*sy + tx、y = cb*sx + ca*sy + ty
            x = ca * sx - cb * sy + block[:, 3:4]
            y = cb * sx + ca * sy + block[:, 4:5]
            ex, ey = x - dx, y - dy
            counts.append(self._to_host(((ex * ex + ey * ey) <= tol_sq).sum(axis=1)))
        counts = np.concatenate(counts).astype(np.int64)

        # 最大から2以内のモデルだけ、CPU版（best）と同じ式（numpy、256件ずつ）で数え直し、
        # 最大（同数なら試行順で最初）を採用する。
        near_top = np.flatnonzero(counts >= counts.max() - 2)
        exact_counts = []
        for lo in range(0, len(near_top), 256):
            rows = params[near_top[lo:lo + 256]]
            ca, cb = rows[:, 1][:, None], rows[:, 2][:, None]
            x = ca * src[:, 0] - cb * src[:, 1] + rows[:, 3][:, None]
            y = cb * src[:, 0] + ca * src[:, 1] + rows[:, 4][:, None]
            exact_counts.append(((x - dst[:, 0]) ** 2 + (y - dst[:, 1]) ** 2 <= tol_sq).sum(axis=1))
        exact_counts = np.concatenate(exact_counts)
        best = near_top[int(np.argmax(exact_counts))]
        row = params[best]
        best_matrix = np.array([[row[1], -row[2], row[3]], [row[2], row[1], row[4]]], dtype=np.float64)
        transformed = src @ best_matrix[:, :2].T + best_matrix[:, 2]
        mask = ((transformed - dst) ** 2).sum(axis=1) <= tol_sq
        details["best_consensus"] = int(mask.sum())
        if details["best_consensus"] >= c.min_consensus:
            return best_matrix, mask, details
        return None, empty_mask, details


def make_backend(device: str):
    """device：'cpu' なら None（従来のCPU版）、'gpu' ならCuPy、'numpy' なら検査用。"""
    if device == "cpu":
        return None
    if device == "numpy":
        return MatchBackend(np, "numpy")
    try:
        import cupy
    except ImportError as exc:
        raise RuntimeError("GPU照合にはCuPyが必要です。NVIDIAのGPUで "
                           "pip install cupy-cuda12x を実行してください。") from exc
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:  # ドライバなし・CUDAなし
        raise RuntimeError(f"CUDAのGPUが使えません：{exc}") from exc
    if not count:
        raise RuntimeError("CUDAのGPUが見つかりません（nvidia-smiで確認してください）。")
    name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
    name = name.decode() if isinstance(name, bytes) else name
    return MatchBackend(cupy, f"gpu:{name}")


def describe(backend) -> str:
    return "CPU（従来版）" if backend is None else backend.name


# ---------------- 自己テスト：CPU版と完全に一致するか ----------------
def _same_report(a: dict, b: dict) -> bool:
    keys = ("score", "success", "candidate_matches", "inliers", "ransac_trials",
            "ransac_full_checks", "homography_sane", "validation")
    if any(a[k] != b[k] for k in keys):
        return False
    if [(m.queryIdx, m.trainIdx, m.distance) for m in a["matches"]] != \
       [(m.queryIdx, m.trainIdx, m.distance) for m in b["matches"]]:
        return False
    if not np.array_equal(a["mask"], b["mask"]):
        return False
    ha, hb = a["homography"], b["homography"]
    return (ha is None and hb is None) or (ha is not None and hb is not None and np.array_equal(ha, hb))


def self_test(device: str) -> None:
    from step4_teian import (Config, compare_tiles, extract_features, normalize_tile,
                             rectify_tile, rotate_features)
    backend = make_backend(device)
    c = Config()
    rng = np.random.default_rng(9)

    def texture():
        gray = cv2.GaussianBlur(rng.integers(30, 220, (512, 512), np.uint8), (3, 3), .6)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    tile = texture()
    p = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
    q = np.float32([[90, 50], [830, 85], [790, 830], [60, 780]])
    photo = cv2.warpPerspective(tile, cv2.getPerspectiveTransform(p, q), (900, 900))
    registered = extract_features(normalize_tile(tile, c), c)
    same = extract_features(rectify_tile(photo, q, c), c)
    other = extract_features(normalize_tile(texture(), c), c)
    # 座標を整数にそろえ、距離・升目境界の同点がわざと多く出る組も作る。
    coarse = {**other, "points": np.round(other["points"] / 6) * 6}
    reg_coarse = {**registered, "points": np.round(registered["points"] / 6) * 6}
    empty = {"points": np.empty((0, 2)), "descriptors": np.empty((0, 32), np.uint8)}
    pairs = [("同じタイル", registered, same), ("別のタイル", registered, other),
             ("同点の多い組", reg_coarse, coarse), ("同点の多い組（逆）", coarse, reg_coarse),
             ("空", empty, empty), ("片方が空", registered, empty)]
    pairs += [(f"同じタイル・{n}回転", registered, rotate_features(same, n, c.tile_size)) for n in range(4)]
    failures = 0
    from dataclasses import replace
    for mode in ("first", "best"):
        cm = replace(c, ransac_mode=mode)
        for name, reg, qry in pairs:
            start = time.perf_counter()
            expected = compare_tiles(reg, qry, cm)
            cpu_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            actual = compare_tiles(reg, qry, cm, backend=backend)
            dev_ms = (time.perf_counter() - start) * 1000
            ok = _same_report(expected, actual)
            failures += not ok
            print(f"{'一致' if ok else '不一致'}：[{mode}] {name}（対応{expected['candidate_matches']}・"
                  f"一致割合{expected['score'] * 100:.1f}%）CPU {cpu_ms:.1f}ms / {backend.name} {dev_ms:.1f}ms")
    if failures:
        raise SystemExit(f"自己テスト失敗：{failures}組でCPU版と結果が違います。")
    print(f"自己テスト成功：{backend.name} の照合結果はCPU版と完全に一致しました。"
          "※ここでの時間は参考値（初回はGPUの準備時間を含む）。")


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU照合の確認")
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", help="CuPy（GPU）で検査する。省略時はnumpyで同じ計算を検査")
    args = parser.parse_args()
    self_test("gpu" if args.gpu else "numpy")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"実行できませんでした：{exc}", file=sys.stderr)
        raise SystemExit(1)
