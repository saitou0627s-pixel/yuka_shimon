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
from collections.abc import Sequence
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
    @staticmethod
    def _best_hypotheses(src: np.ndarray, dst: np.ndarray, c):
        """best の前半：3対応の選び方（乱数）と第3対応の検査。step3_senko_saigen.paper_ransac と同じコード。

        戻り値：検査に通ったモデルの (試行番号, a, b, tx, ty) の配列（無ければ None）と details。
        """
        count = len(src)
        details = {"trials": 0, "full_checks": 0, "best_consensus": 0}
        rng = np.random.default_rng(c.random_seed)
        tol_sq = c.geometry_tolerance_px ** 2
        # 乱数は CPU版と同じ順番・同じ回数で引く（2048回ずつ引き、重複があればその場で引き直す）。
        drawn = []
        for start in range(0, c.ransac_trials, 2048):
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
            drawn.append(triples)
            details["trials"] = start + batch_size
        # 計算は1試行ごとに独立なので、全試行をまとめて1回で行う（式は step3_senko_saigen.paper_ransac と同じ）。
        triples = np.concatenate(drawn)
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
        ids = np.flatnonzero(passes)
        params = [np.column_stack((ids, a[ids], b[ids], tx[ids], ty[ids]))] if len(ids) else []
        if not params:
            return None, details
        params = np.concatenate(params)
        details["full_checks"] = len(params)
        return params, details

    def _count_consensus(self, jobs, tol_sq):
        """best の重い部分：各モデルの対応数をGPUでまとめて数える。

        jobs：[(src, dst, params), ...]（複数の組をまとめて渡せる）。戻り値：組ごとの対応数の配列。
        式と計算順は step3_senko_saigen.paper_ransac（best）と同じ：x = a*sx - b*sy + tx、y = b*sx + a*sy + ty。
        点数の違う組は NaN で埋めて同じ大きさにそろえる（NaN の比較は常に偽なので数に入らない）。
        """
        xp = self.xp
        longest = max(len(s) for s, _, _ in jobs)
        n = len(jobs)
        pad = np.full((4, n, longest), np.nan)
        for j, (s, d, _) in enumerate(jobs):
            pad[0, j, :len(s)], pad[1, j, :len(s)] = s[:, 0], s[:, 1]
            pad[2, j, :len(d)], pad[3, j, :len(d)] = d[:, 0], d[:, 1]
        sx, sy, dx, dy = xp.asarray(pad)
        owner = np.concatenate([np.full(len(p), j, np.int64) for j, (_, _, p) in enumerate(jobs)])
        allp = np.concatenate([p for _, _, p in jobs])
        counts = np.empty(len(allp), np.int64)
        chunk = max(1, min(8192, 8_000_000 // max(longest, 1)))
        for lo in range(0, len(allp), chunk):
            block = xp.asarray(allp[lo:lo + chunk])
            who = xp.asarray(owner[lo:lo + chunk])
            ca, cb = block[:, 1:2], block[:, 2:3]
            x = ca * sx[who] - cb * sy[who] + block[:, 3:4]
            y = cb * sx[who] + ca * sy[who] + block[:, 4:5]
            ex, ey = x - dx[who], y - dy[who]
            counts[lo:lo + chunk] = self._to_host(((ex * ex + ey * ey) <= tol_sq).sum(axis=1))
        bounds = np.cumsum([0] + [len(p) for _, _, p in jobs])
        return [counts[bounds[j]:bounds[j + 1]] for j in range(n)]

    @staticmethod
    def _best_finish(src, dst, c, params, counts, details):
        """best の後半：最大から2以内のモデルだけ CPU版（best）と同じ式で数え直し、最大（同数なら試行順で最初）を採用。"""
        count = len(src)
        empty_mask = np.zeros(count, dtype=bool)
        tol_sq = c.geometry_tolerance_px ** 2
        near_top = np.flatnonzero(counts >= counts.max() - 2)
        exact_counts = []
        for lo in range(0, len(near_top), 256):
            rows = params[near_top[lo:lo + 256]]
            ca, cb = rows[:, 1][:, None], rows[:, 2][:, None]
            x = ca * src[:, 0] - cb * src[:, 1] + rows[:, 3][:, None]
            y = cb * src[:, 0] + ca * src[:, 1] + rows[:, 4][:, None]
            exact_counts.append(((x - dst[:, 0]) ** 2 + (y - dst[:, 1]) ** 2 <= tol_sq).sum(axis=1))
        exact_counts = np.concatenate(exact_counts)
        row = params[near_top[int(np.argmax(exact_counts))]]
        best_matrix = np.array([[row[1], -row[2], row[3]], [row[2], row[1], row[4]]], dtype=np.float64)
        transformed = src @ best_matrix[:, :2].T + best_matrix[:, 2]
        mask = ((transformed - dst) ** 2).sum(axis=1) <= tol_sq
        details["best_consensus"] = int(mask.sum())
        if details["best_consensus"] >= c.min_consensus:
            return best_matrix, mask, details
        return None, empty_mask, details

    def paper_ransac(self, src: np.ndarray, dst: np.ndarray, c):
        """step3_senko_saigen.paper_ransac と同じ結果を返す（1組ずつ呼ぶ場合）。

        first：CPU版をそのまま呼ぶ（最初に条件を満たしたモデルで止まるので軽い）。
        best ：_best_hypotheses（CPU）→ _count_consensus（GPU）→ _best_finish（CPU）。
        """
        from step3_senko_saigen import paper_ransac as cpu_ransac
        if c.ransac_mode != "best":
            return cpu_ransac(src, dst, c)
        empty_mask = np.zeros(len(src), dtype=bool)
        if len(src) < c.min_consensus:
            return None, empty_mask, {"trials": 0, "full_checks": 0, "best_consensus": 0}
        params, details = self._best_hypotheses(src, dst, c)
        if params is None:
            return None, empty_mask, details
        counts = self._count_consensus([(src, dst, params)], c.geometry_tolerance_px ** 2)[0]
        return self._best_finish(src, dst, c, params, counts, details)

    # ---------- 4. 全タイル×4回転をまとめて照合（step4_teian_grout.run_condition から呼ぶ） ----------
    def _stacked_db(self, registered_list):
        """登録タイル全体の座標・記述子をつなげてGPUに置く（同じ組なら使い回す）。"""
        key = tuple(id(r["descriptors"]) for r in registered_list)
        cached = getattr(self, "_db_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        xp = self.xp
        counts = np.array([len(r["points"]) for r in registered_list], np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        points = np.concatenate([np.asarray(r["points"]) for r in registered_list])
        desc = np.concatenate([np.ascontiguousarray(r["descriptors"], np.uint8) for r in registered_list])
        stacked = dict(counts=counts, offsets=offsets, points=points, points_dev=xp.asarray(points),
                       desc=xp.asarray(desc))
        # 参照を持っておき、id が別の配列に再利用されないようにする。
        self._db_cache = (key, stacked, [r["descriptors"] for r in registered_list])
        return stacked

    def _popcount(self, xored):
        """uint8 配列（…×32）のビット数の合計（Hamming距離）。整数のまま正確。"""
        xp = self.xp
        lut = getattr(self, "_lut", None)
        if lut is None:
            lut = self._lut = xp.asarray(np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
                                         .sum(axis=1).astype(np.int32))
        return lut[xored].sum(axis=-1, dtype=xp.int32)

    def _cell_table(self, points, radius):
        """撮影点を升目（一辺=radius）ごとに番号順で並べた表。周りの升目を引くときに使う。"""
        xp = self.xp
        cells = xp.floor(points / radius).astype(xp.int64)          # (n, 2)：x, y の升目
        origin = cells.min(axis=0) - 1                              # 周りの升目まで入るように1つ広げる
        shifted = cells - origin
        width = int(self._to_host(shifted[:, 0].max())) + 2
        height = int(self._to_host(shifted[:, 1].max())) + 2
        cell_id = shifted[:, 1] * width + shifted[:, 0]
        order = xp.argsort(cell_id * len(points) + xp.arange(len(points)))   # 升目順、升目内は点番号順
        sorted_id = cell_id[order]
        counts = xp.bincount(sorted_id, minlength=width * height)
        starts = xp.cumsum(counts) - counts
        k = max(1, int(self._to_host(counts.max())))
        rank = xp.arange(len(points)) - starts[sorted_id]
        table = xp.full((width * height, k), -1, xp.int64)
        table[sorted_id, rank] = order
        return cells, dict(table=table, counts=counts, width=width, height=height, origin=origin, k=k)

    _OFFSETS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]   # CPU版の並び：(dy,dx)=(-1,-1),(-1,0),…

    def _neighbour_cells(self, cell, info):
        """升目 cell（行×2）の周り3×3の升目番号（行×9）。表の外は -1。"""
        xp = self.xp
        off = getattr(self, "_off_dev", None)
        if off is None:
            off = self._off_dev = xp.asarray(np.array(self._OFFSETS, np.int64))
        shifted = (cell - info["origin"])[:, None, :] + off[None, :, :]          # (行, 9, 2)
        x, y = shifted[:, :, 0], shifted[:, :, 1]
        inside = (x >= 0) & (x < info["width"]) & (y >= 0) & (y < info["height"])
        return xp.where(inside, y * info["width"] + x, -1)

    def _candidate_groups(self, cell, info, small=16):
        """周り3×3の撮影点番号を、行ごとに必要な幅だけ取り出す（点が集中した升目に接する行だけ幅を広げる）。

        戻り値：[(行番号の配列, 候補 (行, 9K))…]。候補が無い所は -1。並びは升目順・升目内は点番号順。
        """
        xp = self.xp
        ids = self._neighbour_cells(cell, info)                                  # (行, 9)
        safe_ids = xp.where(ids >= 0, ids, 0)
        k_full = info["k"]
        if k_full <= small:
            groups = [(xp.arange(len(cell)), k_full)]
        else:
            need = xp.where(ids >= 0, info["counts"][safe_ids], 0).max(axis=1)
            narrow = need <= small
            groups = [(xp.flatnonzero(narrow), small), (xp.flatnonzero(~narrow), k_full)]
        result = []
        for rows, k in groups:
            if not len(rows):
                continue
            part = info["table"][safe_ids[rows], :k]                             # (行, 9, k)
            part = xp.where((ids[rows] >= 0)[:, :, None], part, -1)
            result.append((rows, part.reshape(len(rows), -1)))
        return result

    def _triples(self, seed, count, trials):
        """CPU版 paper_ransac と同じ乱数の引き方で選んだ3対応（試行×3）。

        並びは seed・対応点の数・試行回数だけで決まる（点の座標には依らない）ので、一度引いたものを覚えて使い回す。
        """
        key = (seed, count, trials)
        cache = getattr(self, "_triple_cache", None)
        if cache is None:
            cache = self._triple_cache = OrderedDict()
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit
        rng = np.random.default_rng(seed)
        drawn = []
        for start in range(0, trials, 2048):
            batch_size = min(2048, trials - start)
            t3 = rng.integers(0, count, size=(batch_size, 3))
            repeated = (t3[:, 0] == t3[:, 1]) | (t3[:, 0] == t3[:, 2]) | (t3[:, 1] == t3[:, 2])
            while repeated.any():
                t3[repeated] = rng.integers(0, count, size=(int(repeated.sum()), 3))
                repeated = (t3[:, 0] == t3[:, 1]) | (t3[:, 0] == t3[:, 2]) | (t3[:, 1] == t3[:, 2])
            drawn.append(t3)
        value = np.concatenate(drawn).astype(np.int32 if count < 2 ** 31 else np.int64)
        cache[key] = value
        while len(cache) > 3000:            # 約240KB×3000 まで
            cache.popitem(last=False)
        return value

    def _ransac_group(self, group, bc, mode):
        """RANSAC を数十組まとめて計算する。乱数（3対応の選び方）は組ごとに CPU版と同じ順番で引く。

        各試行の計算（相似変換・第3対応の検査）と、検査に通ったモデルの対応数の数え上げを GPU でまとめて行う。
        式は step3_senko_saigen.paper_ransac と同じ（掛け算・足し算を1つずつ。二乗は x*x）。
        戻り値：組ごとの (matrix, mask, details)。
        """
        xp = self.xp
        from step3_senko_saigen import paper_ransac as cpu_ransac
        tol_sq = bc.geometry_tolerance_px ** 2
        trials = bc.ransac_trials
        n = len(group)
        longest = max(len(p["src"]) for p in group)
        pad = np.full((4, n, longest), np.nan)
        triples = np.empty((n, trials, 3), np.int32)
        for j, p in enumerate(group):
            s, d = p["src"], p["dst"]
            pad[0, j, :len(s)], pad[1, j, :len(s)] = s[:, 0], s[:, 1]
            pad[2, j, :len(d)], pad[3, j, :len(d)] = d[:, 0], d[:, 1]
            triples[j] = self._triples(bc.random_seed, len(s), trials)
        sx, sy, dx, dy = xp.asarray(pad)
        tri = xp.asarray(triples)
        row = xp.arange(n)[:, None]
        p0x, p0y, p1x, p1y, p2x, p2y = (sx[row, tri[:, :, 0]], sy[row, tri[:, :, 0]], sx[row, tri[:, :, 1]],
                                         sy[row, tri[:, :, 1]], sx[row, tri[:, :, 2]], sy[row, tri[:, :, 2]])
        q0x, q0y, q1x, q1y, q2x, q2y = (dx[row, tri[:, :, 0]], dy[row, tri[:, :, 0]], dx[row, tri[:, :, 1]],
                                         dy[row, tri[:, :, 1]], dx[row, tri[:, :, 2]], dy[row, tri[:, :, 2]])
        ux, uy, vx, vy = p1x - p0x, p1y - p0y, q1x - q0x, q1y - q0y
        denominator = ux * ux + uy * uy
        safe_denominator = xp.maximum(denominator, 1e-12)
        a = (ux * vx + uy * vy) / safe_denominator
        b = (ux * vy - uy * vx) / safe_denominator
        tx = q0x - a * p0x + b * p0y
        ty = q0y - b * p0x - a * p0y
        ex = a * p2x - b * p2y + tx - q2x
        ey = b * p2x + a * p2y + ty - q2y
        tri_src = ux * (p2y - p0y) - uy * (p2x - p0x)
        tri_dst = vx * (q2y - q0y) - vy * (q2x - q0x)
        passes = (denominator > 1e-12) & (vx * vx + vy * vy > 1e-12)
        passes &= (xp.abs(tri_src) > 1e-9) & (xp.abs(tri_dst) > 1e-9)
        passes &= ex * ex + ey * ey <= tol_sq
        owner, trial = xp.nonzero(passes)
        ca, cb, ctx, cty = a[owner, trial], b[owner, trial], tx[owner, trial], ty[owner, trial]
        del p0x, p0y, p1x, p1y, p2x, p2y, q0x, q0y, q1x, q1y, q2x, q2y, ux, uy, vx, vy, ex, ey
        counts = xp.empty(len(owner), xp.int64)
        chunk = max(1, 8_000_000 // max(longest, 1))
        for lo in range(0, len(owner), chunk):
            w = owner[lo:lo + chunk]
            A, B = ca[lo:lo + chunk, None], cb[lo:lo + chunk, None]
            x = A * sx[w] - B * sy[w] + ctx[lo:lo + chunk, None]
            y = B * sx[w] + A * sy[w] + cty[lo:lo + chunk, None]
            fx, fy = x - dx[w], y - dy[w]
            counts[lo:lo + chunk] = (fx * fx + fy * fy <= tol_sq).sum(axis=1)
        owner, trial, counts = self._to_host(owner), self._to_host(trial), self._to_host(counts)
        ca, cb, ctx, cty = self._to_host(ca), self._to_host(cb), self._to_host(ctx), self._to_host(cty)
        bounds = np.searchsorted(owner, np.arange(n + 1))
        out = []
        for j, p in enumerate(group):
            src, dst = p["src"], p["dst"]
            lo, hi = bounds[j], bounds[j + 1]
            sel = slice(lo, hi)
            details = {"trials": trials, "full_checks": int(hi - lo), "best_consensus": 0}
            empty = np.zeros(len(src), bool)
            if hi == lo:
                out.append((None, empty, details))
                continue
            params = np.column_stack((trial[sel], ca[sel], cb[sel], ctx[sel], cty[sel]))
            if counts[sel].max() < bc.min_consensus - 2:
                # どのモデルも最低対応数に届かない（数値の丸めで変わりうる差2を見込んでも届かない）ので採用なし。
                # CPU版も first・best とも「採用なし」になる（details の best_consensus だけは概算）。
                details["best_consensus"] = int(counts[sel].max())
                out.append((None, empty, details))
                continue
            if mode == "best":
                out.append(self._best_finish(src, dst, bc, params, counts[sel], details))
                continue
            # first：試行順に、GPUの対応数が最低数から2以内以上のモデルだけ CPU版の式で数え直し、最初に満たしたものを採用。
            found = None
            for k in np.flatnonzero(counts[sel] >= bc.min_consensus - 2):
                r = params[k]
                matrix = np.array([[r[1], -r[2], r[3]], [r[2], r[1], r[4]]], dtype=np.float64)
                transformed = src @ matrix[:, :2].T + matrix[:, 2]
                mask = ((transformed - dst) ** 2).sum(axis=1) <= tol_sq
                if int(mask.sum()) >= bc.min_consensus:
                    found = (k, matrix, mask)
                    break
            if found is None:
                details["best_consensus"] = int(counts[sel].max())
                out.append((None, empty, details))
            else:
                k, matrix, mask = found
                details["trials"] = int(params[k, 0]) + 1
                details["full_checks"] = int(k) + 1
                details["best_consensus"] = int(max(counts[sel][:k + 1].max(), mask.sum()))
                out.append((matrix, mask, details))
        return out

    def compare_all(self, registered_list, query_rotations, c):
        """compare_tiles(registered, query, c, backend=self) を全組で呼んだのと同じ結果を返す。

        戻り値：reports[登録タイル番号][回転] = compare_tiles と同じ形の dict（matches は必要な時に作る）。
        対応点の探索・1対1にする処理・RANSAC・一致割合を、組ごとではなくまとめてGPUで行う。
        ホモグラフィの推定（cv2.findHomography）と射影は CPU版と同じ式で組ごとに CPU で行う。
        """
        import step4_teian as T
        xp = self.xp
        bc = T.base_config(c)
        dtypes = {np.asarray(r["points"]).dtype for r in registered_list}
        qdtypes = {np.asarray(q["points"]).dtype for q in query_rotations}
        qdesc = query_rotations[0]["descriptors"]
        if (len(dtypes) != 1 or len(qdtypes) != 1 or any(q["descriptors"] is not qdesc for q in query_rotations)
                or not len(qdesc) or any(not len(r["points"]) for r in registered_list)):
            # 想定外の入力（点が0個の組など）は1組ずつの版で処理する（結果は同じ）。
            return [[T.compare_tiles(r, q, c, backend=self) for q in query_rotations] for r in registered_list]
        db = self._stacked_db(registered_list)
        total, nq, turns = len(db["points"]), len(qdesc), len(query_rotations)
        ntiles = len(registered_list)
        dtype = np.result_type(next(iter(dtypes)), next(iter(qdtypes)))
        qdesc_dev = xp.asarray(np.ascontiguousarray(qdesc, np.uint8))
        qhost = [np.asarray(q["points"]) for q in query_rotations]
        qpoints = [xp.asarray(q, dtype=dtype) for q in qhost]
        radius = c.spatial_radius
        span = 9 * nq
        big = np.iinfo(np.int64).max
        tile_of_row = xp.asarray(np.repeat(np.arange(ntiles), db["counts"]))
        offsets_dev = xp.asarray(db["offsets"])
        tables = [self._cell_table(qp, radius) for qp in qpoints]
        # ---- 1. 対応点の探索（MatchBackend.spatial_matches と同じ式・同じ順位） ----
        # 半径以内の撮影点は必ず「登録点の升目（一辺=半径）の周り3×3」に入るので、その升目の点だけを調べる。
        best_target = xp.empty((turns, total), xp.int64)
        best_distance = xp.empty((turns, total), xp.int64)
        accepted = xp.empty((turns, total), bool)
        for lo in range(0, total, 20000):
            hi = min(total, lo + 20000)
            reg_all = db["points_dev"][lo:hi].astype(dtype, copy=False)
            desc_all = db["desc"][lo:hi]
            cell_all = xp.floor(reg_all / radius).astype(xp.int64)
            for t in range(turns):
                qp, (qcell, info) = qpoints[t], tables[t]
                for rows, cand in self._candidate_groups(cell_all, info):
                    reg, rc = reg_all[rows], cell_all[rows]
                    valid = cand >= 0
                    safe = xp.where(valid, cand, 0)
                    ddx = qp[safe, 0] - reg[:, None, 0]
                    ddy = qp[safe, 1] - reg[:, None, 1]
                    near = valid & (ddx * ddx + ddy * ddy <= radius ** 2)
                    del ddx, ddy
                    hamming = self._popcount(xp.bitwise_xor(qdesc_dev[safe], desc_all[rows][:, None, :]))
                    qc = qcell[safe]
                    cell_order = ((qc[:, :, 1] - rc[:, None, 1] + 1) * 3 + (qc[:, :, 0] - rc[:, None, 0] + 1))
                    key = hamming.astype(xp.int64) * span + (cell_order * nq + safe)
                    key = xp.where(near, key, xp.int64(big))
                    pick = xp.argmin(key, axis=1)
                    bkey = xp.take_along_axis(key, pick[:, None], axis=1)[:, 0]
                    has = bkey != big
                    dist = xp.where(has, bkey // span, 0)
                    g = rows + lo
                    best_target[t, g] = xp.take_along_axis(safe, pick[:, None], axis=1)[:, 0]
                    best_distance[t, g] = dist
                    accepted[t, g] = has & (dist <= c.hamming)
        # ---- 1対1にする処理（組ごとの CPU版：距離・登録点番号の順に並べ、未使用の撮影点だけ採用）を全組まとめて ----
        pairs = []
        for t in range(turns):
            g = xp.flatnonzero(accepted[t])
            tile = tile_of_row[g]
            source = g - offsets_dev[tile]
            target = best_target[t, g]
            dist = best_distance[t, g]
            order = xp.lexsort(xp.stack((source, dist, target, tile)))           # 組・撮影点ごとに (距離, 登録点) 順
            first = xp.ones(len(order), bool)
            if len(order) > 1:
                first[1:] = (tile[order][1:] != tile[order][:-1]) | (target[order][1:] != target[order][:-1])
            kept = order[first]
            final = kept[xp.lexsort(xp.stack((source[kept], dist[kept], tile[kept])))]  # 組ごとに (距離, 登録点) 順
            tile_h, src_h, tgt_h, dist_h, g_h = (self._to_host(a[final]) for a in (tile, source, target, dist, g))
            bounds = np.searchsorted(tile_h, np.arange(ntiles + 1))
            qpts = qhost[t]
            for di in range(ntiles):
                sl = slice(bounds[di], bounds[di + 1])
                pairs.append(dict(di=di, t=t, sources=src_h[sl], targets=tgt_h[sl], distances=dist_h[sl],
                                  src=np.asarray(db["points"][g_h[sl]], np.float64).reshape(-1, 2),
                                  dst=np.asarray(qpts[tgt_h[sl]], np.float64).reshape(-1, 2)))
        # ---- 2. RANSAC（数十組ずつまとめて GPU） ----
        mode = "best" if bc.ransac_mode == "best" else "first"
        work = [p for p in pairs if len(p["src"]) >= bc.min_consensus]
        for p in pairs:
            if len(p["src"]) < bc.min_consensus:
                p["ransac"] = (None, np.zeros(len(p["src"]), bool), {"trials": 0, "full_checks": 0, "best_consensus": 0})
        work.sort(key=lambda p: len(p["src"]))      # 点数の近い組をまとめて、埋め草（NaN）を減らす
        for lo in range(0, len(work), 48):
            group = work[lo:lo + 48]
            for p, result in zip(group, self._ransac_group(group, bc, mode)):
                p["ransac"] = result
        # ---- Homography（CPU、組ごと。compare_tiles と同じ） ----
        for p in pairs:
            mask = p["ransac"][1]
            p["homography"] = T.homography_from_consensus(p["src"][mask], p["dst"][mask])
            p["sane"] = T.homography_is_sane(p["homography"], c)
        # ---- 3. 一致割合（MatchBackend.validate_alignment と同じ式。GPUはまとめて） ----
        size = (c.tile_size, c.tile_size)
        groups = [[] for _ in range(turns)]
        for index, p in enumerate(pairs):
            registered = registered_list[p["di"]]
            points1 = registered["points"]
            homography = p["homography"] if p["sane"] else None
            result = {"denominator": len(points1), "projected_inside": 0,
                      "with_nearby_feature": 0, "hamming_le_100": 0,
                      "fraction": 0.0, "success": False, "homography_available": False}
            p["validation"] = result
            if homography is None or not len(points1):
                continue
            result["homography_available"] = True
            projected_h = np.column_stack((points1, np.ones(len(points1)))) @ homography.T
            finite = np.isfinite(projected_h).all(axis=1) & (np.abs(projected_h[:, 2]) > 1e-12)
            projected = np.full((len(points1), 2), np.nan, dtype=np.float64)
            projected[finite] = projected_h[finite, :2] / projected_h[finite, 2, None]
            height, width = size
            inside = finite & (projected[:, 0] >= 0) & (projected[:, 0] < width)
            inside &= (projected[:, 1] >= 0) & (projected[:, 1] < height)
            result["projected_inside"] = int(inside.sum())
            rows = np.flatnonzero(inside)
            if len(rows):
                groups[p["t"]].append((index, db["offsets"][p["di"]] + rows, projected[rows]))
        near_any = np.zeros(len(pairs), np.int64)
        good_any = np.zeros(len(pairs), np.int64)
        for t, group in enumerate(groups):
            if not group:
                continue
            owner = np.concatenate([np.full(len(r), i, np.int64) for i, r, _ in group])
            global_rows = np.concatenate([r for _, r, _ in group])
            proj = np.concatenate([pr for _, _, pr in group])
            # MatchBackend.validate_alignment と同じ精度：射影座標（float64）と撮影点の型の大きい方。
            pdtype = np.result_type(proj.dtype, next(iter(qdtypes)))
            qp = qpoints[t].astype(pdtype, copy=False)
            _, info = tables[t]
            for lo in range(0, len(proj), 20000):
                a_all = xp.asarray(proj[lo:lo + 20000], dtype=pdtype)
                g_all = xp.asarray(global_rows[lo:lo + 20000])
                who = owner[lo:lo + 20000]
                row_near = np.zeros(len(who), bool)
                row_good = np.zeros(len(who), bool)
                # 5px以内の点も「射影点の升目（一辺=対応探索の半径）の周り3×3」に必ず入る。
                for rows, cand in self._candidate_groups(xp.floor(a_all / radius).astype(xp.int64), info):
                    a = a_all[rows]
                    valid = cand >= 0
                    safe = xp.where(valid, cand, 0)
                    ddx = qp[safe, 0] - a[:, None, 0]
                    ddy = qp[safe, 1] - a[:, None, 1]
                    near = valid & (ddx * ddx + ddy * ddy <= bc.validation_radius_px ** 2)
                    del ddx, ddy
                    hamming = self._popcount(xp.bitwise_xor(qdesc_dev[safe], db["desc"][g_all[rows]][:, None, :]))
                    rows_h = self._to_host(rows)
                    row_near[rows_h] = self._to_host(near.any(axis=1))
                    row_good[rows_h] = self._to_host((near & (hamming <= bc.validation_hamming)).any(axis=1))
                near_any += np.bincount(who, weights=row_near, minlength=len(pairs)).astype(np.int64)
                good_any += np.bincount(who, weights=row_good, minlength=len(pairs)).astype(np.int64)
        reports = [[None] * turns for _ in registered_list]
        for index, p in enumerate(pairs):
            result = p["validation"]
            if result["homography_available"]:
                result["with_nearby_feature"] = int(near_any[index])
                result["hamming_le_100"] = int(good_any[index])
                result["fraction"] = result["hamming_le_100"] / result["denominator"]
                result["success"] = result["fraction"] > bc.validation_threshold
            _, mask, info = p["ransac"]
            count = len(p["sources"])
            reports[p["di"]][p["t"]] = {
                "score": result["fraction"], "success": bool(result["success"]),
                "candidate_matches": count, "inliers": int(mask.sum()),
                "inlier_fraction": int(mask.sum()) / count if count else 0.0,
                "ransac_trials": info["trials"], "ransac_full_checks": info["full_checks"],
                "homography_sane": p["sane"], "validation": result,
                "matches": LazyMatches(p["sources"], p["targets"], p["distances"]),
                "mask": mask, "homography": p["homography"]}
        return reports


class LazyMatches(Sequence):
    """cv2.DMatch のリストと同じように使える（必要になった分だけ DMatch を作る）。"""

    def __init__(self, sources, targets, distances):
        self._s, self._t, self._d = sources, targets, distances

    def __len__(self):
        return len(self._s)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return cv2.DMatch(int(self._s[index]), int(self._t[index]), float(self._d[index]))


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
