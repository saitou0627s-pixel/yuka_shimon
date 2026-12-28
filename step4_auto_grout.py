r"""目地線・交点から1タイルを自動検出する実験用コード。

既存の step4_teian_grout.py は変更しない。
--run-sweep を付けると、自動検出した四隅を同ファイルへ渡して実行する。
したがって既存の透視補正、目地特徴点の使用率比較、RANSACは維持される。
検出単独ではDBや照合結果を参照しない（正解地点による候補選択をしない）。

処理：縮小→暗い帯の強調→Hough/LSD線分→暗さ・連続性評価→消失点2系統
→線の交点→四辺で目地を確認→候補の重複除去→幾何・画像情報で順位付け。
--clahe は縮小後の検出用グレー画像だけに局所コントラスト補正を行う。
既定はオフ。線分・四辺の評価には同じ補正画像を使い、照合へ渡す元画像は変えない。
DB作成側も利用する extract_lines 自体には補正を追加しない。
撮影画像の検出ではHough/LSD各方式の候補枠を確保し、評価本数は合計500本まで。
--line-selection legacy で従来の長さ順500本と比較できる。
--line-selection diverse は方式ごとの枠に加え、線分の向きにも枠を分散する。
既定のbalancedと従来のlegacyは比較のため変更しない。
--candidate-ranking large-clear は既存の採用候補内で、最高目地スコアから
--score-margin以内の候補のうち画像上の面積最大を選ぶ。既定のscoreは従来順。
--candidate-ranking near-clear は同じスコア条件から、四隅の平均y座標が最大の
候補を選ぶ。「手前」は画像の下側という代理指標であり、実距離ではない。
--compare-rankings は検出を1回だけ行い、同じ候補をlarge-clearとnear-clearで
選び直して診断画像・比較CSVを保存する。比較時は照合を自動実行しない。
この順位変更は候補抽出後だけに適用し、目地判定条件やDB・照合結果を使わない。
DB作成側が既定引数で呼ぶ extract_lines の候補選択は従来方式のまま。
--wall-check は、四辺のすぐ外側の帯に床の細かな模様があるかを調べ、模様の少ない面
（壁・幅木）に接する候補を除く。輝度ではなく模様量を見るので、明るいタイルとの境目は残る。
外側が画像外の辺は判定しない。既定はオフで、従来の結果は変わらない。閾値0.45は暫定値。
消失点が無限遠になる、ほぼ平行な線も同次座標で扱う。
これは床の意味的セグメンテーションではない。影・模様も誤検出し得る。
目地が周囲より暗い床を対象とする。設定値は論文由来ではない実験値。

使用例（VS CodeのPowerShell、yuka_shimon内）：
 .\.venv\Scripts\python.exe -u .\step4_auto_grout.py --satsuei "gazou\satsuei\diagonal_angle_1.jpg"
 .\.venv\Scripts\python.exe -u .\step4_auto_grout.py --satsuei "gazou\satsuei\diagonal_angle_1.jpg" --run-sweep --expected-db 1
 .\.venv\Scripts\python.exe .\step4_auto_grout.py --self-test
 .\.venv\Scripts\python.exe -u .\step4_auto_grout.py --satsuei "gazou\satsuei\night_5_1.jpg" --clahe

依存：opencv-python, numpy。検出単独ではstep3/step4のimportは不要。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
# --tile-size-check：正方形とみなす縦横の比の上限。
MAX_SQUARE_RATIO = 1.2


@dataclass(frozen=True)
class Config:
    max_side: int = 1280
    min_length: float = 0.10  # 縮小画像の短辺に対する比
    dark_difference: float = 3.0  # 周囲との差（輝度0～255）
    line_support: float = 0.42
    side_support: float = 0.40
    angle_tolerance: float = 6.0
    min_area: float = 0.008
    max_area: float = 0.65
    max_candidates: int = 6
    seed: int = 0
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid: int = 8  # CLAHEの画像分割数（床のタイル数ではない）
    line_selection: str = "balanced"
    candidate_ranking: str = "score"
    score_margin: float = 0.05  # 検出スコアの差（確率ではない）。暫定値。
    wall_check: bool = False  # 辺の外側が床かを調べ、壁・幅木に接する候補を除く（既定はオフ）
    wall_texture: float = 0.45  # 辺の外側の細かな模様の量（画像全体の中央値に対する比）の下限。暫定値。
    multi_cell_check: bool = False  # 縦か横が格子の何マス分かを推定し、明らかな2枚分以上の候補を除く（既定はオフ）
    max_cell_ratio: float = 1.8  # これ以上のマス数の候補を除く。暫定値（HANDOVER 9.14・9.15の15枚で決めた）
    tile_size_check: bool = False  # 床の上での大きさで1枚のタイルかを調べ、複数枚分は1枚ずつに分ける（既定はオフ、HANDOVER 9.27）
    focal_ratio: float = 0.765  # カメラの焦点距離÷画像の長辺。撮影に使ったスマホの値（写真96枚の消失点から推定した中央値）
    tile_side: float = 0.397  # 床のタイルの1辺÷カメラの高さ（写真90枚の中央値）。この値の1/√2～√2倍を1枚とみなす


def path_of(value: str) -> Path:
    p = Path(value)
    return p.resolve() if p.is_absolute() else (BASE / p).resolve()


def read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"画像がありません：{path}")
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"画像を読み込めません：{path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"画像の保存に失敗：{path}")
    encoded.tofile(str(path))


def sample(gray: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return cv2.remap(gray, xy[:, 0].astype(np.float32).reshape(1, -1),
                     xy[:, 1].astype(np.float32).reshape(1, -1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).ravel()


def band_support(gray: np.ndarray, p: np.ndarray, q: np.ndarray,
                 difference: float, search: bool = False) -> dict:
    """中心帯が左右両側より暗い割合を計測。片側だけ暗い影境界を抑える。

    1本の線につき帯幅・中心ずれは一定とし、点ごとの都合よい選択はしない。
    """
    vector = q - p
    length = float(np.linalg.norm(vector))
    normal = np.array([-vector[1], vector[0]]) / max(length, 1e-9)
    n = max(24, min(240, round(length)))
    t = np.linspace(0.06, 0.94, n)
    xy = p[None] + t[:, None] * vector
    best = None
    for offset in ((-3., -1.5, 0., 1.5, 3.) if search else (0.,)):
        centered = xy + offset * normal
        center = (sample(gray, centered) + sample(gray, centered + normal)
                  + sample(gray, centered - normal)) / 3
        for width in (3., 5., 8., 12.):
            left = sample(gray, centered + width * normal)
            right = sample(gray, centered - width * normal)
            contrast = np.minimum(left, right) - center
            hits = contrast >= difference
            support = float(hits.mean())
            # 長さ方向を6区画に分け、局所的な汚れだけで高得点にしない。
            continuity = float(np.mean([part.mean() >= 0.25
                                       for part in np.array_split(hits, 6)]))
            strength = float(np.mean(np.clip(contrast, 0, 30)))
            score = support * 0.7 + continuity * 0.2 + min(strength / 20, 1) * 0.1
            record = dict(score=score, support=support, continuity=continuity,
                          strength=strength, offset=offset, width=width,
                          p=p + offset * normal, q=q + offset * normal)
            if best is None or score > best["score"]:
                best = record
    return best


def texture_map(gray: np.ndarray) -> np.ndarray:
    """細かな模様の量。元画像とぼかし画像の差の絶対値（床の粒状模様で大きく、壁で小さい）。"""
    g = gray.astype(np.float32)
    return np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5))


def outer_texture_ratios(texture: np.ndarray, quad: np.ndarray, reference: float) -> list:
    """各辺のすぐ外側の帯の模様量 ÷ 画像全体の模様量の中央値。

    本物の目地なら外側も床タイル、壁・幅木との境界なら外側は模様の少ない面になる。
    明るいタイルとの境目でも外側は床なので値は大きく残る（輝度ではなく模様量を見るため）。
    外側の帯が画像外にはみ出す辺は判断せず None とする（画像端のタイルを除外しない）。
    中央値を使うのは、幅木と壁の境目のような細い強いエッジ1本で値が上がらないようにするため。
    """
    center = quad.mean(axis=0)
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    width = float(np.clip(0.25 * lengths.mean(), 12, 40))
    height, image_width = texture.shape
    ratios = []
    for p, q in zip(quad, np.roll(quad, -1, axis=0)):
        direction = (q - p) / max(float(np.linalg.norm(q - p)), 1e-9)
        normal = np.array([-direction[1], direction[0]])
        if np.dot((p + q) / 2 - center, normal) < 0:
            normal = -normal
        a, b = p + (q - p) * 0.15, q - (q - p) * 0.15  # 角の交差目地を避ける
        strip = np.float32([a + normal * 10, b + normal * 10,
                            b + normal * (10 + width), a + normal * (10 + width)])
        mask = np.zeros((height, image_width), np.uint8)
        cv2.fillPoly(mask, [np.rint(strip).astype(np.int32)], 255)
        area = float(cv2.contourArea(strip))
        inside = mask > 0
        if area <= 0 or inside.sum() < 0.8 * area:
            ratios.append(None)
            continue
        ratios.append(float(np.median(texture[inside])) / max(reference, 1e-6))
    return ratios


def line_of(p, q):
    line = np.cross(np.r_[p, 1.], np.r_[q, 1.])
    return line / max(np.linalg.norm(line[:2]), 1e-12)


def select_segment_indices(lengths, source_ids, minimum, mode="balanced", budget=500,
                           angles=None):
    """各方式に半分ずつの枠を確保。未使用枠は残りの長い線分で埋める。

    source_ids: 0=Hough, 1=LSD。採否の明暗・連続性閾値は変えない。
    戻り値の順序は長さ順で、同じ入力なら選択は決定的。
    """
    if mode not in ("legacy", "balanced", "diverse"):
        raise ValueError("line-selectionはlegacy、balanced、diverseのいずれかです。")
    eligible = np.flatnonzero(lengths >= minimum)
    ranked = eligible[np.argsort(-lengths[eligible])]
    if mode == "legacy":
        return ranked[:budget]
    if mode == "diverse":
        if angles is None or len(angles) != len(lengths):
            raise ValueError("diverseには各線分の向きが必要です。")
        # 床が水平・垂直という前提は置かない。全方向を等しく扱う。
        bins = np.floor((np.asarray(angles) % 180.) / 10.).astype(int)

        def take_direction_balanced(ids, count):
            groups = [ids[bins[ids] == b] for b in range(18)]
            chosen = []
            level = 0
            while len(chosen) < count:
                added = False
                for group in groups:
                    if level < len(group):
                        chosen.append(int(group[level]))
                        added = True
                    if len(chosen) == count:
                        break
                if not added:
                    break
                level += 1
            return np.asarray(chosen, dtype=int)

        selected = np.zeros(len(lengths), dtype=bool)
        for source in (0, 1):
            ids = ranked[source_ids[ranked] == source]
            selected[take_direction_balanced(ids, budget // 2)] = True
        remaining = budget - int(selected.sum())
        if remaining > 0:
            selected[take_direction_balanced(ranked[~selected[ranked]], remaining)] = True
        return ranked[selected[ranked]]
    selected = np.zeros(len(lengths), dtype=bool)
    quota = budget // 2
    for source in (0, 1):
        selected[ranked[source_ids[ranked] == source][:quota]] = True
    remaining = budget - int(selected.sum())
    if remaining > 0:
        selected[ranked[~selected[ranked]][:remaining]] = True
    return ranked[selected[ranked]]


def extract_lines(gray: np.ndarray, c: Config, selection="legacy", diagnostics=None):
    """複数幅のblack-hatで暗い帯を強調し、Hough線分を得る。"""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.6)
    byte = np.uint8(np.clip(smooth, 0, 255))
    blackhat = np.maximum.reduce([
        cv2.morphologyEx(byte, cv2.MORPH_BLACKHAT,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for k in (9, 17, 27)])
    mask = np.uint8(blackhat >= max(4, c.dark_difference)) * 255
    extent = min(gray.shape)
    minimum = max(30, round(extent * c.min_length))
    # black-hatの二値画像にはタイル面の細かな模様も多い。
    # HoughはCannyエッジに適用し、LSDの長い線分も併用する。
    edges = cv2.Canny(byte, 25, 70, L2gradient=True)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 720, max(25, minimum // 2),
                          minLineLength=minimum, maxLineGap=max(4, extent // 80))
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(byte)[0]
    parts = []
    source_parts = []
    for source, detected in enumerate((raw, lsd)):
        if detected is not None:
            segments_part = detected.reshape(-1, 4)
            parts.append(segments_part)
            source_parts.append(np.full(len(segments_part), source, dtype=np.int8))
    raw = np.concatenate(parts) if parts else None
    source_ids = np.concatenate(source_parts) if source_parts else np.empty(0, np.int8)
    records = []
    raw_count = 0 if raw is None else len(raw)
    lengths = np.empty(0)
    chosen = np.empty(0, dtype=int)
    if raw is not None:
        segments = raw.reshape(-1, 4).astype(float)
        lengths = np.linalg.norm(segments[:, :2] - segments[:, 2:], axis=1)
        vectors = segments[:, 2:] - segments[:, :2]
        angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 180.
        chosen = select_segment_indices(lengths, source_ids, minimum, selection,
                                        angles=angles)
        for index in chosen:
            p, q = segments[index, :2], segments[index, 2:]
            r = band_support(smooth, p, q, c.dark_difference, search=True)
            if r["support"] < c.line_support or r["continuity"] < 0.66:
                continue
            r["line"] = line_of(r["p"], r["q"])
            r["length"] = float(lengths[index])
            records.append(r)
    if diagnostics is not None:
        diagnostics.update(mode=selection, evaluation_budget=500,
                           minimum_length_px=minimum, evaluated_segments=len(chosen),
                           passed_band_filter=len(records), sources={
            name: dict(raw=int(np.sum(source_ids == source)),
                       eligible=int(np.sum((source_ids == source) & (lengths >= minimum))),
                       evaluated=int(np.sum(source_ids[chosen] == source)))
            for source, name in enumerate(("hough", "lsd"))})
        if selection == "diverse":
            diagnostics["angle_bin_width_degrees"] = 10
            diagnostics["evaluated_angle_histogram"] = np.bincount(
                np.floor(angles[chosen] / 10.).astype(int) if len(chosen) else np.empty(0, int),
                minlength=18).tolist()
    records.sort(key=lambda r: r["score"] * math.sqrt(r["length"]), reverse=True)
    # 同一目地に沿う線分を統合。離れた共線線分は端点の範囲を拡張する。
    merged = []
    for r in records:
        duplicate = None
        for other in merged:
            aligned = abs(float(np.dot(r["line"][:2], other["line"][:2])))
            mid = (r["p"] + r["q"]) / 2
            distance = abs(float(np.dot(other["line"], np.r_[mid, 1.])))
            if aligned > math.cos(math.radians(2.5)) and distance < 5:
                duplicate = other
                break
        if duplicate is None:
            merged.append(r)
        else:
            # 順位上位の中心線は維持し、実際の線分範囲だけ統合する。
            direction = duplicate["q"] - duplicate["p"]
            direction /= np.linalg.norm(direction)
            origin = duplicate["p"].copy()
            positions = (np.array([duplicate["p"], duplicate["q"], r["p"], r["q"]])
                         - origin) @ direction
            duplicate["p"] = origin + positions.min() * direction
            duplicate["q"] = origin + positions.max() * direction
            duplicate["length"] = float(positions.max() - positions.min())
    return merged[:100], blackhat, mask, raw_count


def vp_errors(vp, mids, directions):
    rays = vp[:2][None] - mids * vp[2]
    norms = np.linalg.norm(rays, axis=1)
    return np.abs(rays[:, 0] * directions[:, 1] - rays[:, 1] * directions[:, 0]) / np.maximum(norms, 1e-12)


def vp_families(records: list[dict], shape, c: Config):
    """線分の向きだけでなく消失点への整合性を用いる2モデルRANSAC。

    有限の消失点と無限遠（平行線）の両方を同次座標で処理。
    ここでのRANSACは線分類用。既存の特徴点照合RANSACとは別。
    """
    if len(records) < 6:
        return [], []
    center = np.array([shape[1] / 2, shape[0] / 2])
    scale = float(max(shape))
    ends = np.array([[r["p"], r["q"]] for r in records])
    normalized = (ends - center) / scale
    lines = np.array([line_of(p, q) for p, q in normalized])
    mids = normalized.mean(axis=1)
    directions = normalized[:, 1] - normalized[:, 0]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    weights = np.array([r["score"] * math.sqrt(r["length"]) for r in records])
    active = np.arange(len(records))
    families, vps = [], []
    rng = np.random.default_rng(c.seed)
    threshold = math.sin(math.radians(c.angle_tolerance))
    for _ in range(2):
        if len(active) < 3:
            break
        pairs = list(combinations(active.tolist(), 2))
        if len(pairs) > 2500:
            pairs = [pairs[i] for i in rng.choice(len(pairs), 2500, replace=False)]
        best = None
        for a, b in pairs:
            vp = np.cross(lines[a], lines[b])
            if np.linalg.norm(vp) < 1e-10:
                continue
            vp /= np.linalg.norm(vp)
            errors = vp_errors(vp, mids[active], directions[active])
            ids = active[errors < threshold]
            if len(ids) < 3:
                continue
            merit = float((weights[active] * np.maximum(0, 1 - errors / threshold)).sum())
            if best is None or merit > best[0]:
                best = merit, ids, vp
        if best is None:
            break
        _, ids, vp = best
        _, _, vt = np.linalg.svd(lines[ids] * np.sqrt(weights[ids, None]), full_matrices=True)
        refined = vt[-1]
        refined /= np.linalg.norm(refined)
        if np.sum(vp_errors(refined, mids[ids], directions[ids]) < threshold) >= len(ids) * 0.8:
            vp = refined
        ids = active[vp_errors(vp, mids[active], directions[active]) < threshold]
        if len(ids) < 3:
            break
        families.append(ids.tolist())
        # 正規化座標→縮小画像座標。無限遠もそのまま保存可能。
        vp_work = np.r_[vp[:2] * scale + center * vp[2], vp[2]]
        vps.append((vp_work / np.linalg.norm(vp_work)).tolist())
        active = active[~np.isin(active, ids)]
    return families, vps


def intersection(a, b):
    point = np.cross(a, b)
    if abs(point[2]) < 1e-9:
        return None
    return point[:2] / point[2]


def order_quad(points):
    p = np.asarray(points, np.float32)
    center = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def floor_coordinates(quad, vps, shape, c):
    """四隅を床の平面上の3次元の点に直す（カメラの高さ＝1）。戻り値は点とカメラ行列。"""
    height, width = shape
    f = c.focal_ratio * max(height, width)
    camera = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    normal = camera.T @ np.cross(np.asarray(vps[0], float), np.asarray(vps[1], float))
    length = np.linalg.norm(normal)
    if length < 1e-12:
        return None, camera
    rays = np.c_[np.asarray(quad, float), np.ones(4)] @ np.linalg.inv(camera).T
    depth = rays @ (normal / length)
    if np.abs(depth).min() < 1e-9:
        return None, camera
    return rays / depth[:, None], camera


def split_into_tiles(quad, vps, shape, c):
    """候補の四隅が床の上で縦・横それぞれ何枚分かを求め、1枚ずつの四隅に分ける（--tile-size-check 用）。

    床のタイルは正方形で大きさがそろっているので、1枚分に直した辺の長さが tile_side の1/√2～√2倍で、
    縦横の比が MAX_SQUARE_RATIO 以内のものだけを認める。戻り値は（1枚ずつの四隅、1枚分の縦横の長さ）。
    タイルの大きさに合わない候補は（[], 長さ）。
    """
    points, camera = floor_coordinates(quad, vps, shape, c)
    if points is None:
        return [], None
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    sides = np.array([lengths[0] + lengths[2], lengths[1] + lengths[3]]) / 2
    counts = np.maximum(1, np.rint(sides / c.tile_side)).astype(int)
    unit = sides / counts
    if (unit.min() < c.tile_side / math.sqrt(2) or unit.max() > c.tile_side * math.sqrt(2)
            or unit.max() / unit.min() > MAX_SQUARE_RATIO):
        return [], unit.tolist()
    if counts.prod() == 1:
        return [quad], unit.tolist()

    def image_point(s, t):
        p = camera @ ((1 - s) * (1 - t) * points[0] + s * (1 - t) * points[1]
                      + s * t * points[2] + (1 - s) * t * points[3])
        return p[:2] / p[2]

    m, n = counts
    return [order_quad([image_point(i / m, j / n), image_point((i + 1) / m, j / n),
                        image_point((i + 1) / m, (j + 1) / n), image_point(i / m, (j + 1) / n)])
            for i in range(m) for j in range(n)], unit.tolist()


def keep_single_tiles(candidates, vps, shape, c):
    """1枚のタイルの候補だけを残す。1枚もなければ、複数枚分の候補を1枚ずつに分けたものを使う。"""
    single, divided = [], []
    for r in candidates:
        quads, unit = split_into_tiles(r["quad"], vps, shape, c)
        for quad in quads:
            row = dict(r, quad=quad, tile_sides=unit, split_from=len(quads))
            if len(quads) > 1:
                row["area"] = abs(float(cv2.contourArea(quad)))
            (single if len(quads) == 1 else divided).append(row)
    details = dict(before=len(candidates), single=len(single), divided=len(divided),
                   used_divided=not single and bool(divided))
    return single or divided, details


def enumerate_quads(gray, records, families, c, vps=None, diagnostics=None):
    if len(families) != 2:
        return []
    groups = [sorted(f, key=lambda i: records[i]["score"] * math.sqrt(records[i]["length"]),
                     reverse=True)[:16] for f in families]
    extent = min(gray.shape)
    area_total = gray.shape[0] * gray.shape[1]
    candidates = []
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.6)
    if c.wall_check:
        texture = texture_map(gray)
        texture_reference = float(np.median(texture))
    for pair_a in combinations(groups[0], 2):
        for pair_b in combinations(groups[1], 2):
            a, b, d, e = [records[i]["line"] for i in (*pair_a, *pair_b)]
            corners = [intersection(x, y) for x, y in ((a, d), (b, d), (b, e), (a, e))]
            if any(p is None for p in corners):
                continue
            quad = order_quad(corners)
            if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
                continue
            if (quad.min() < 2 or quad[:, 0].max() >= gray.shape[1] - 2
                    or quad[:, 1].max() >= gray.shape[0] - 2):
                continue
            area = abs(float(cv2.contourArea(quad)))
            if not c.min_area * area_total <= area <= c.max_area * area_total:
                continue
            vectors = np.roll(quad, -1, axis=0) - quad
            lengths = np.linalg.norm(vectors, axis=1)
            if lengths.min() < extent * 0.06 or lengths.max() / lengths.min() > 7:
                continue
            # ほぼ一直線の四角形を除外。投影後の縦横比だけでは真偽は判別できない。
            angle_sines = np.abs(vectors[:, 0] * np.roll(vectors, 1, axis=0)[:, 1]
                                 - vectors[:, 1] * np.roll(vectors, 1, axis=0)[:, 0])
            angle_sines /= lengths * np.roll(lengths, 1)
            if angle_sines.min() < 0.18:
                continue
            # 候補内部を別の目地線が横断していたら複数タイルとみなし除外。
            used = set((*pair_a, *pair_b))
            crossed = False
            for i in set(groups[0] + groups[1]) - used:
                signed = np.c_[quad, np.ones(4)] @ records[i]["line"]
                if signed.min() < -8 and signed.max() > 8:
                    # 無限に延長した壁の線などでは除外しない。
                    # 四角形内を横断する区間にも暗い目地が存在するか調べる。
                    crossings = []
                    for j in range(4):
                        k = (j + 1) % 4
                        if signed[j] * signed[k] < 0:
                            fraction = signed[j] / (signed[j] - signed[k])
                            crossings.append(quad[j] + fraction * (quad[k] - quad[j]))
                    if len(crossings) == 2:
                        internal = band_support(smooth, crossings[0], crossings[1],
                                                c.dark_difference)
                        if internal["support"] >= c.line_support and internal["continuity"] >= 0.66:
                            crossed = True
                            break
            if crossed:
                continue
            sides = [band_support(smooth, p, q, c.dark_difference)
                     for p, q in zip(quad, np.roll(quad, -1, axis=0))]
            supports = [r["support"] for r in sides]
            if min(supports) < c.side_support:
                continue
            if min(r["continuity"] for r in sides) < 0.66:
                continue
            outer = None
            if c.wall_check:
                outer = outer_texture_ratios(texture, quad, texture_reference)
                if min((x for x in outer if x is not None), default=np.inf) < c.wall_texture:
                    continue
            score = (0.55 * min(supports) + 0.30 * np.mean(supports)
                     + 0.15 * np.mean([min(r["strength"] / 20, 1) for r in sides]))
            candidates.append(dict(quad=quad, score=float(score), area=area,
                                   side_support=supports,
                                   side_width=[r["width"] for r in sides],
                                   outer_texture=outer))
    if c.tile_size_check:
        # 重複の除去・件数の上限より前に調べ、正しい1枚が誤った候補に押し出されないようにする。
        candidates, size_details = keep_single_tiles(candidates, vps, gray.shape, c)
        if diagnostics is not None:
            diagnostics.update(size_details)
    candidates.sort(key=lambda r: r["score"], reverse=True)
    accepted = []
    for r in candidates:
        duplicate = False
        for other in accepted:
            overlap, _ = cv2.intersectConvexConvex(r["quad"], other["quad"])
            union = r["area"] + other["area"] - overlap
            if overlap / max(union, 1) > 0.65:
                duplicate = True
                break
        if not duplicate:
            accepted.append(r)
        if len(accepted) >= c.max_candidates:
            break
    return accepted


def prepare_detection_gray(work: np.ndarray, c: Config):
    """検出用だけを補正。入力画像を変更せず、既定は従来と同じグレー化。"""
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    seconds = 0.0
    if c.clahe:
        if (not math.isfinite(c.clahe_clip_limit) or c.clahe_clip_limit <= 0
                or not 1 <= c.clahe_grid <= 64):
            raise ValueError("CLAHE設定が不正です。clip-limitは正の有限値、gridは1～64です。")
        started = time.perf_counter()
        operator = cv2.createCLAHE(clipLimit=c.clahe_clip_limit,
                                   tileGridSize=(c.clahe_grid, c.clahe_grid))
        gray = operator.apply(gray)
        seconds = time.perf_counter() - started
    details = dict(mode="clahe" if c.clahe else "none",
                   clip_limit=c.clahe_clip_limit if c.clahe else None,
                   grid_size=[c.clahe_grid, c.clahe_grid] if c.clahe else None,
                   scope="detection_only", matching_uses_original_image=True)
    return gray, details, seconds


def cell_ratios(records, families, vps, quads):
    """各候補の縦・横が格子の何マス分かを推定する（--multi-cell-check 用。HANDOVER 9.14）。

    2つの消失点でアフィン補正すると同じ方向の目地は平行・等間隔になる。各方向の目地線を1次元の位置に並べ、
    最大間隔の10%以内の線を1本にまとめ、隣り合う間隔のうち他の間隔と最も多く一致する（±12%）ものを1マスとする。
    候補の辺の間隔をその1マスで割った値を返す。推定できない候補は None。
    """
    if len(families) != 2 or len(vps) != 2:
        return [None] * len(quads)
    linf = np.cross(np.asarray(vps[0], float), np.asarray(vps[1], float))
    try:
        to_rectified = np.linalg.inv(np.array([[1, 0, 0], [0, 1, 0], linf])).T
    except np.linalg.LinAlgError:
        return [None] * len(quads)

    def rectified(line):
        l = to_rectified @ np.asarray(line, float)
        n = np.linalg.norm(l[:2])
        return l[:2] / n, l[2] / n

    directions, clusters = [], []
    for family in families:
        d0, _ = rectified(records[family[0]]["line"])
        directions.append(d0)
        offsets = []
        for i in family:
            d, o = rectified(records[i]["line"])
            offsets.append(float(np.sign(d @ d0) * o))
        offsets.sort()
        largest = max(np.diff(offsets)) if len(offsets) > 1 else 0.
        groups = [[offsets[0]]]
        for v in offsets[1:]:
            if v - groups[-1][-1] <= 0.1 * largest:
                groups[-1].append(v)
            else:
                groups.append([v])
        clusters.append([float(np.mean(g)) for g in groups])
    result = []
    for quad in quads:
        sides = {0: [], 1: []}
        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            d, o = rectified(line_of(a, b))
            k = int(np.argmax([abs(d @ x) for x in directions]))
            sides[k].append(float(np.sign(d @ directions[k]) * o))
        ratios = []
        for k in (0, 1):
            gaps = list(np.diff(clusters[k]))
            if len(sides[k]) != 2 or not gaps:
                ratios = None
                break
            unit = min(gaps, key=lambda g: (-sum(abs(h - g) <= 0.12 * g for h in gaps), g))
            ratios.append(abs(sides[k][0] - sides[k][1]) / unit if unit > 0 else float("inf"))
        result.append(ratios)
    return result


def rank_candidates(candidates, c, image_area):
    """抽出済み（重複除去・件数上限適用済み）の候補の選択だけを変える。"""
    if c.candidate_ranking not in ("score", "large-clear", "near-clear"):
        raise ValueError("candidate-rankingはscore、large-clear、near-clearです。")
    if not math.isfinite(c.score_margin) or not 0 <= c.score_margin <= 1:
        raise ValueError("score-marginは0～1の有限値です。")
    # 元の検出順を記録する。入力の候補・配列を変更しない。
    rows = [dict(r, score_rank=i) for i, r in enumerate(candidates, 1)]
    top_score = max((r["score"] for r in rows), default=None)
    cutoff = top_score - c.score_margin if top_score is not None else None
    eligible = ([r for r in rows if r["score"] + 1e-12 >= cutoff]
                if rows else [])
    if rows and c.candidate_ranking == "large-clear":
        winner = max(eligible, key=lambda r: (r["area"], r["score"], -r["score_rank"]))
        rows = [winner] + [r for r in rows if r is not winner]
    elif rows and c.candidate_ranking == "near-clear":
        winner = max(eligible, key=lambda r: (
            float(np.mean(np.asarray(r["quad"])[:, 1])),
            r["area"], r["score"], -r["score_rank"]))
        rows = [winner] + [r for r in rows if r is not winner]
    selected = rows[0] if rows else None
    quality_mode = c.candidate_ranking in ("large-clear", "near-clear")
    details = dict(mode=c.candidate_ranking,
                   scope="existing_detected_candidates_only",
                   score_margin=c.score_margin if quality_mode else None,
                   top_detection_score=top_score,
                   quality_cutoff=cutoff if quality_mode else None,
                   quality_eligible_count=len(eligible) if quality_mode else None,
                   selected_score_rank=selected["score_rank"] if selected else None,
                   selected_area_fraction=(selected["area"] / image_area if selected else None))
    return rows, details


def detect(image, c):
    started = time.perf_counter()
    factor = min(1., c.max_side / max(image.shape[:2]))
    size = (round(image.shape[1] * factor), round(image.shape[0] * factor))
    work = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray, preprocessing, clahe_seconds = prepare_detection_gray(work, c)
    prepared = time.perf_counter()
    line_selection = {}
    records, blackhat, mask, raw_count = extract_lines(
        gray, c, selection=c.line_selection, diagnostics=line_selection)
    extracted = time.perf_counter()
    families, vps = vp_families(records, gray.shape, c)
    classified = time.perf_counter()
    tile_size = {}
    candidates = enumerate_quads(gray, records, families, c, vps, tile_size)
    multi_cell = None
    if c.multi_cell_check:
        for r, ratio in zip(candidates, cell_ratios(records, families, vps, [r["quad"] for r in candidates])):
            r["cell_ratio"] = ratio
        kept = [r for r in candidates if r["cell_ratio"] is None or max(r["cell_ratio"]) < c.max_cell_ratio]
        # 全候補が除かれる場合は除外しない（HANDOVER 9.15 の分析と同じ扱い）。
        multi_cell = dict(max_cell_ratio=c.max_cell_ratio, before=len(candidates), excluded=len(candidates) - len(kept),
                          fallback_all_excluded=not kept and bool(candidates))
        candidates = kept or candidates
    candidates, candidate_ranking = rank_candidates(candidates, c, gray.size)
    if multi_cell is not None:
        candidate_ranking["multi_cell_check"] = multi_cell
    if c.tile_size_check:
        candidate_ranking["tile_size_check"] = tile_size
    # 実際のresize寸法に合わせてx,yを別々に復元する。
    xy_scale = np.array([work.shape[1] / image.shape[1], work.shape[0] / image.shape[0]])
    for r in candidates:
        r["quad_original"] = r["quad"] / xy_scale
    finished = time.perf_counter()
    timings = dict(resize_gray_and_preprocessing=prepared - started,
                   clahe=clahe_seconds,
                   line_extraction=extracted - prepared,
                   vanishing_point_classification=classified - extracted,
                   candidate_evaluation=finished - classified,
                   detection_total=finished - started)
    # claheはresize_gray_and_preprocessingの内数。合計時に二重加算しない。
    return dict(work=work, records=records, families=families, vps=vps,
                candidates=candidates, blackhat=blackhat, mask=mask,
                raw_segments=raw_count, xy_scale=xy_scale, detection_gray=gray,
                preprocessing=preprocessing, timings_seconds=timings,
                line_selection=line_selection, candidate_ranking=candidate_ranking)


def save_results(image, result, output, c):
    output.mkdir(parents=True, exist_ok=False)
    save_image(output / "00_detection_gray.png", result["detection_gray"])
    save_image(output / "01_grout_emphasis.png", result["blackhat"])
    save_image(output / "02_dark_band_mask.png", result["mask"])
    lines_picture = result["work"].copy()
    colors = ((0, 180, 255), (255, 180, 0))
    labels = {i: f for f, ids in enumerate(result["families"]) for i in ids}
    for i, r in enumerate(result["records"]):
        color = colors[labels[i]] if i in labels else (130, 130, 130)
        cv2.line(lines_picture, tuple(np.rint(r["p"]).astype(int)),
                 tuple(np.rint(r["q"]).astype(int)), color, 2)
    save_image(output / "03_line_families.jpg", lines_picture)
    overlay = result["work"].copy()
    rows = []
    for number, r in enumerate(result["candidates"], 1):
        quad = r["quad"]
        color = (0, 255, 0) if number == 1 else (0, 180, 255)
        cv2.polylines(overlay, [np.rint(quad).astype(np.int32)], True, color, 3)
        center = tuple(np.rint(quad.mean(axis=0)).astype(int))
        cv2.putText(overlay, f"#{number} score={r['score']:.2f}", center,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        for corner in quad:
            cv2.circle(overlay, tuple(np.rint(corner).astype(int)), 5, (0, 0, 255), -1)
        # 診断画像は目地を含めるため、正方形512pxの外に64pxの余白を残す。
        destination = np.float32([[64, 64], [575, 64], [575, 575], [64, 575]])
        transform = cv2.getPerspectiveTransform(r["quad_original"].astype(np.float32), destination)
        warped = cv2.warpPerspective(image, transform, (640, 640), borderValue=(0, 0, 0))
        save_image(output / f"tile_{number:02d}_rectified_preview.png", warped)
        # 黒い画像外領域と実写部分を区別する診断用マスク。
        valid = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8),
                                    transform, (640, 640), flags=cv2.INTER_NEAREST)
        save_image(output / f"tile_{number:02d}_valid_mask.png", valid)
        points = r["quad_original"]
        text = ";".join(f"{x:.2f},{y:.2f}" for x, y in points)
        rows.append(dict(candidate=number, detection_score=r["score"],
                         score_rank=r["score_rank"], area_work_px=r["area"],
                         area_fraction=r["area"] / result["detection_gray"].size,
                         quad_original_xy=points.tolist(), points_argument=text,
                         side_support=r["side_support"],
                         estimated_band_offset_px=r["side_width"],
                         outer_texture_ratio=r.get("outer_texture"),
                         cell_ratio=r.get("cell_ratio"),
                         tile_sides=r.get("tile_sides"), split_from=r.get("split_from")))
    save_image(output / "04_detected_tiles.jpg", overlay)
    report = dict(config=asdict(c), source_shape_hw=list(image.shape[:2]),
                  work_shape_hw=list(result["work"].shape[:2]),
                  raw_segments=result["raw_segments"], accepted_lines=len(result["records"]),
                  family_counts=[len(x) for x in result["families"]],
                  vanishing_points_homogeneous_work=result["vps"], candidates=rows,
                  preprocessing=result["preprocessing"],
                  line_selection=result["line_selection"],
                  candidate_ranking=result["candidate_ranking"],
                  timings_seconds=result["timings_seconds"],
                  selected_candidate=1 if rows else None,
                  warning="検出スコアは照合の一致割合・確率ではありません。目視確認が必要です。")
    (output / "detection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    correction = (f"CLAHEあり（clip-limit={c.clahe_clip_limit:g}、画像分割={c.clahe_grid}×{c.clahe_grid}）"
                  if c.clahe else "CLAHEなし（従来方式）")
    selection = result["line_selection"]
    sources = selection["sources"]
    wall = (f"あり（辺の外側の模様量が画像全体の{c.wall_texture:g}倍未満の候補を除外）"
            if c.wall_check else "なし（従来方式）")
    lines = ["目地交点の自動検出（実験実装）", f"検出用前処理：{correction}",
             f"壁・幅木の判定：{wall}",
             "2枚分以上の候補の除外：" + (f"あり（縦か横が{c.max_cell_ratio:g}マス以上の候補を除外、"
                                       f"{result['candidate_ranking'].get('multi_cell_check', {}).get('excluded', 0)}件除外）"
                                       if c.multi_cell_check else "なし（従来方式）"),
             "床の上での大きさの確認：" + (("あり（1枚分の大きさの候補がないため、複数枚分の候補を1枚ずつに分けた）"
                                       if result["candidate_ranking"]["tile_size_check"].get("used_divided")
                                       else "あり（1枚分の大きさの候補だけを使用）")
                                      if c.tile_size_check else "なし（従来方式）"),
             f"線分候補の選択：{selection['mode']}（評価上限500本）",
             f"評価線分：Hough {sources['hough']['evaluated']}本 / LSD {sources['lsd']['evaluated']}本",
             f"目地条件を通過：{selection['passed_band_filter']}本 / 統合後：{len(result['records'])}本",
             "補正対象は検出用画像のみ。切り出し・照合には元画像を使用します。",
             f"CLAHE処理時間：{result['timings_seconds']['clahe'] * 1000:.2f}ミリ秒",
             f"検出計算時間：{result['timings_seconds']['detection_total']:.3f}秒（画像読込・診断保存を除く）",
             f"タイル候補数：{len(rows)}",
             "候補があれば04_detected_tiles.jpgの緑枠が採用候補、赤丸が四隅です。",
             "tile_*_rectified_preview.png は検出確認用。既存照合の補正画像とは別です。",
             "診断用画像の黒い領域は画像外。valid_maskで確認してください。",
             "未検出時に画像中心や任意の四角形へフォールバックはしません。"]
    if rows:
        ranking = result["candidate_ranking"]
        lines += [f"候補の選択：{c.candidate_ranking} / 採用候補の元スコア順位：{ranking['selected_score_rank']}位"]
        if c.candidate_ranking == "large-clear":
            lines += [f"最高目地スコアとの差{c.score_margin:g}以内から面積最大を選択（暫定条件）"]
        elif c.candidate_ranking == "near-clear":
            lines += [f"最高目地スコアとの差{c.score_margin:g}以内から四隅の平均y座標が最大の候補を選択",
                      "手前＝画像の下側という代理指標です。実距離・床の正しさは保証しません。"]
        lines += [f"検出スコア：{rows[0]['detection_score']:.3f}（一致率ではない）",
                  f"元画像座標の四隅：{rows[0]['points_argument']}"]
    (output / "detection_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"保存先：{output}", flush=True)
    return rows


def compare_rankings(image, result, output, c, image_path):
    """同一検出・同一候補・同一スコア条件で、最後の選択だけ比較する。

    候補は既存の件数上限・重複除去を通ったものに限る。候補を増減しない。
    正解地点・タイル番号は参照しない。CSVの正解欄は目視確認後に記入する。
    """
    output.mkdir(parents=True, exist_ok=False)
    # detect()で採用順に並べ替えた場合も、元スコア順へ戻して同一の母集団を使う。
    pool = sorted(result["candidates"], key=lambda row: row["score_rank"])
    top_score = max((r["score"] for r in pool), default=None)
    cutoff = top_score - c.score_margin if top_score is not None else None
    work_h, work_w = result["work"].shape[:2]
    selections = []
    pictures = []
    for mode in ("large-clear", "near-clear"):
        config = replace(c, candidate_ranking=mode)
        started = time.perf_counter()
        ranked, details = rank_candidates(pool, config, work_h * work_w)
        ranking_seconds = time.perf_counter() - started
        method_result = dict(result, candidates=ranked, candidate_ranking=details)
        folder_name = mode.replace("-", "_")
        rows = save_results(image, method_result, output / folder_name, config)
        winner = ranked[0] if ranked else None
        selections.append(dict(
            method=mode, status="selected" if winner else "no_candidate",
            candidate_count=len(pool), quality_eligible_count=details["quality_eligible_count"],
            selected_score_rank=details["selected_score_rank"],
            detection_score=winner["score"] if winner else None,
            area_fraction=details["selected_area_fraction"],
            center_y_fraction=(float(np.mean(winner["quad"][:, 1])) / work_h
                               if winner else None),
            points_argument=rows[0]["points_argument"] if rows else None,
            output_directory=folder_name, ranking_only_seconds=ranking_seconds,
            is_complete_tile="", expected_floor="", expected_location="", expected_tile=""))
        picture = read_image(output / folder_name / "04_detected_tiles.jpg")
        picture = cv2.copyMakeBorder(picture, 48, 0, 0, 0, cv2.BORDER_CONSTANT,
                                     value=(255, 255, 255))
        label = mode + ("  (no candidate)" if winner is None else
                        f"  score-rank={winner['score_rank']}  score={winner['score']:.3f}")
        cv2.putText(picture, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    .60, (20, 20, 20), 1, cv2.LINE_AA)
        pictures.append(picture)
    same = (selections[0]["selected_score_rank"] == selections[1]["selected_score_rank"]
            if pool else None)
    candidates = [dict(
        score_rank=r["score_rank"], detection_score=r["score"],
        quality_eligible=r["score"] + 1e-12 >= cutoff,
        area_fraction=r["area"] / (work_h * work_w),
        center_y_fraction=float(np.mean(r["quad"][:, 1])) / work_h,
        quad_original_xy=r["quad_original"].tolist()) for r in pool]
    report = dict(
        source_image=str(image_path), source_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        config=asdict(c), source_shape_hw=list(image.shape[:2]),
        comparison_methods=["large-clear", "near-clear"],
        shared_detection_count=1, top_detection_score=top_score, quality_cutoff=cutoff,
        candidate_pool_scope="existing_candidates_after_deduplication_and_limit",
        near_definition="maximum mean y of four corners in the decoded image; not metric distance",
        same_selected_candidate=same, shared_detection_timings_seconds=result["timings_seconds"],
        candidates=candidates, selections=selections,
        notes=["Detection, candidate pool, score margin and image orientation are shared.",
               "Detection time is shared; do not add the same time twice.",
               "No matching or accuracy judgment is performed. Review each selected tile.",
               "is_complete_tile and expected_* are blank for manual review."])
    (output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selections[0]))
        writer.writeheader()
        writer.writerows(selections)
    save_image(output / "05_ranking_comparison.jpg", np.hstack(pictures))
    lines = [
        "面積優先・手前優先の比較（検出1回、同一候補）",
        f"撮影画像：{image_path}",
        f"最高検出スコアとの差{c.score_margin:g}以内を両方式で共通使用",
        f"候補数：{len(pool)} / 品質条件内：{selections[0]['quality_eligible_count']}",
        "large-clear：面積最大。near-clear：四隅の平均y座標最大（画像の下側）。",
        "左右比較：05_ranking_comparison.jpg（左=面積、右=手前、緑=採用）",
        "手前は画像内の位置による代理指標です。写真の上下をそろえて比較してください。",
        "候補上限やスコア条件の外にあるタイルは、どちらの方式でも選べません。",
        "同じ候補を選択：" + ("候補なし" if same is None else ("はい" if same else "いいえ")),
        "照合は未実行。CSVのis_complete_tileとexpected_*を目視確認後に記入してください。"]
    (output / "comparison_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return bool(pool)


def run_sweep(args, row, image_path, shape, output):
    script = path_of(args.proposal_script)
    if not script.is_file():
        raise FileNotFoundError(f"既存の照合コードがありません：{script}")
    # 引数リストで実行。shellを使わず、日本語・空白・セミコロンを安全に渡す。
    command = [sys.executable, "-u", str(script), "--sweep", "--satsuei", str(image_path),
               "--satsuei-points", row["points_argument"],
               "--points-size", f"{shape[1]},{shape[0]}", "--output", str(output / "matching")]
    # 正解地点・タイルは評価表示専用。検出関数には一切渡さない。
    if args.expected_floor is not None:
        command += ["--expected-floor", str(args.expected_floor)]
    if args.expected_db is not None:
        command += ["--expected-db", str(args.expected_db)]
    if args.expected_tile is not None:
        command += ["--expected-tile", str(args.expected_tile)]
    command += ["--device", args.device, "--ransac-mode", args.ransac_mode]
    if args.neighbour_check:
        command += ["--neighbour-check", "--neighbour-detection", str(output / "detection.json")]
    (output / "sweep_command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2), encoding="utf-8")
    print("自動検出した第1候補を、既存の目地使用率比較へ渡します。", flush=True)
    completed = subprocess.run(command, cwd=str(BASE), check=False)
    if completed.returncode:
        raise RuntimeError("自動検出結果は保存済みですが、既存の照合処理でエラーになりました。上の表示を確認してください。")


def self_test():
    c = Config(max_side=1000)
    rng = np.random.default_rng(12)
    base = np.clip(rng.normal(180, 1, (800, 800)), 0, 255).astype(np.uint8)
    for position in (100, 300, 500, 700):
        cv2.line(base, (position, 0), (position, 799), 35, 6)
        cv2.line(base, (0, position), (799, position), 35, 6)
    image = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    destination = np.float32([[120, 70], [720, 170], [850, 770], [40, 690]])
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [799, 0], [799, 799], [0, 799]]), destination)
    tilted = cv2.warpPerspective(image, matrix, (900, 850), borderValue=(180, 180, 180))
    for label, photo, transform in (("parallel", image, np.eye(3)), ("perspective", tilted, matrix)):
        result = detect(photo, c)
        assert result["candidates"], f"合成{label}画像を検出できません。"
        truth = []
        for x in (100, 300, 500):
            for y in (100, 300, 500):
                quad = np.float32([[x, y], [x + 200, y], [x + 200, y + 200], [x, y + 200]])
                truth.append(cv2.perspectiveTransform(quad[None], transform)[0])
        predicted = result["candidates"][0]["quad_original"].astype(np.float32)
        overlaps = []
        for quad in truth:
            overlap, _ = cv2.intersectConvexConvex(predicted, quad)
            overlaps.append(overlap / max(cv2.contourArea(predicted) + cv2.contourArea(quad) - overlap, 1))
        assert max(overlaps) > 0.85, f"合成{label}の四隅誤差が大きい：{max(overlaps)}"
        print(f"自己テスト {label}: 第1候補IoU={max(overlaps):.3f}")
    assert not detect(np.full((500, 500, 3), 180, np.uint8), c)["candidates"]
    enabled = Config(max_side=1000, clahe=True)
    preserved = image.copy()
    plain, plain_details, plain_seconds = prepare_detection_gray(image, c)
    assert np.array_equal(plain, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    assert plain_details["mode"] == "none" and plain_seconds == 0
    corrected, details, elapsed = prepare_detection_gray(image, enabled)
    assert corrected.shape == plain.shape and corrected.dtype == np.uint8
    assert details["mode"] == "clahe" and elapsed >= 0
    assert np.array_equal(image, preserved), "検出前処理が元画像を変更しました。"
    assert detect(image, enabled)["candidates"], "CLAHEありの合成画像を検出できません。"
    assert not detect(np.full((500, 500, 3), 180, np.uint8), enabled)["candidates"]
    print("自己テスト CLAHE: オフの同一性・入力保持・オンの検出・無地の未検出を確認")
    # 壁・幅木：上部に模様のない白い壁と暗い幅木、その下に粒状模様の床と目地。
    floor = np.clip(rng.normal(150, 8, (800, 800)), 0, 255).astype(np.uint8)
    floor = cv2.GaussianBlur(floor, (3, 3), 0.7)
    for position in (300, 500, 700):
        cv2.line(floor, (0, position), (799, position), 70, 6)
    for position in (100, 300, 500, 700):
        cv2.line(floor, (position, 0), (position, 799), 70, 6)
    floor[:180] = 225  # 壁（模様なし）
    floor[165:180] = 60  # 幅木（暗い帯）
    walled = cv2.cvtColor(floor, cv2.COLOR_GRAY2BGR)
    plain_walled = detect(walled, c)["candidates"]
    checked_walled = detect(walled, replace(c, wall_check=True))["candidates"]
    assert checked_walled, "壁判定ありで床のタイルを検出できません。"
    assert all(r["quad_original"][:, 1].min() > 250 for r in checked_walled), \
        "壁判定ありでも幅木に接する候補が残っています。"
    assert all(min(x for x in r["outer_texture"] if x is not None) >= 0.45 for r in checked_walled)
    assert detect(image, replace(c, wall_check=True))["candidates"], "壁判定ありで合成の床を検出できません。"
    wall_adjacent = sum(r["quad_original"][:, 1].min() < 250 for r in plain_walled)
    print(f"自己テスト 壁判定: 判定なしで幅木に接する候補{wall_adjacent}件 → 判定ありで0件")
    # 床の上での大きさ：既知のカメラで床を写し、目地を1本おきに消して1枚分の候補が出ないようにする。
    sized = replace(c, tile_size_check=True, candidate_ranking="near-clear", score_margin=1)
    scale = 200 / c.tile_side  # 床の図の1マス＝200画素、カメラの高さ＝1
    tilt = math.radians(35)
    camera = np.array([[c.focal_ratio * 1000, 0, 375], [0, c.focal_ratio * 1000, 500], [0, 0, 1]])
    rotation = np.array([[1, 0, 0], [0, math.cos(tilt), math.sin(tilt)], [0, -math.sin(tilt), math.cos(tilt)]])
    plane = np.array([[1 / scale, 0, -800 / scale], [0, 1 / scale, -1150 / scale], [0, 0, 1]])
    to_photo = camera @ rotation @ plane
    for label, rows in (("1枚分の候補あり", range(100, 1600, 200)), ("2枚分の候補だけ", range(100, 1600, 400))):
        drawing = np.full((1600, 1600), 180, np.uint8)
        for y in rows:
            cv2.line(drawing, (0, y), (1599, y), 35, 6)
        for x in range(100, 1600, 200):
            cv2.line(drawing, (x, 0), (x, 1599), 35, 6)
        photo = cv2.cvtColor(cv2.warpPerspective(drawing, to_photo, (750, 1000), borderValue=180), cv2.COLOR_GRAY2BGR)
        found = detect(photo, sized)["candidates"]
        assert found, f"大きさの確認（{label}）でタイルを検出できません。"
        squares = [np.float32([[x, y], [x + 200, y], [x + 200, y + 200], [x, y + 200]])
                   for x in range(100, 1400, 200) for y in range(100, 1400, 200)]
        overlaps = []
        for square in squares:
            truth = cv2.perspectiveTransform(square[None], to_photo)[0]
            overlap, _ = cv2.intersectConvexConvex(found[0]["quad_original"].astype(np.float32), truth)
            overlaps.append(overlap / max(cv2.contourArea(truth) + found[0]["area"] - overlap, 1))
        assert max(overlaps) > 0.85, f"大きさの確認（{label}）の四隅誤差が大きい：{max(overlaps)}"
        assert (found[0]["split_from"] > 1) == (label == "2枚分の候補だけ")
        print(f"自己テスト 大きさの確認（{label}）: 第1候補IoU={max(overlaps):.3f}、分割前{found[0]['split_from']}枚分")
    print("自己テスト成功。合成画像の検証であり、実際の床での成功を保証しません。")


def main():
    parser = argparse.ArgumentParser(description="暗い目地線・消失点・交点によるタイル自動検出")
    parser.add_argument("--satsuei", help="撮影画像1枚")
    parser.add_argument("--output", help="新規の結果フォルダ。省略時は日時付き")
    parser.add_argument("--run-sweep", action="store_true", help="第1候補を既存step4_teian_grout.pyの--sweepに渡す")
    parser.add_argument("--proposal-script", default="step4_teian_grout.py")
    parser.add_argument("--expected-floor", type=int, help="評価表示専用（複数階DBの採点に必要）。検出・候補選択には使わない")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="--run-sweepの照合をGPUで計算する（step4_teian_grout.pyへ渡す。結果はCPUと同じ）")
    parser.add_argument("--ransac-mode", choices=("first", "best"), default="first",
                        help="--run-sweepのRANSAC（step4_teian_grout.pyへ渡す）。best：最後まで回して対応数最大のモデル")
    parser.add_argument("--neighbour-check", action="store_true",
                        help="--run-sweepで、1位の答えを隣のタイルで確かめる（step4_teian_grout.pyへ渡す。HANDOVER 9.25）")
    parser.add_argument("--expected-db", type=int, help="評価表示専用。検出・候補選択には使わない")
    parser.add_argument("--expected-tile", type=int, help="評価表示専用")
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--min-length", type=float, default=0.10)
    parser.add_argument("--dark-difference", type=float, default=3.0)
    parser.add_argument("--line-support", type=float, default=0.42)
    parser.add_argument("--side-support", type=float, default=0.40)
    parser.add_argument("--angle-tolerance", type=float, default=6.0)
    parser.add_argument("--min-area", type=float, default=0.008)
    parser.add_argument("--max-area", type=float, default=0.65)
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--line-selection", choices=("balanced", "legacy", "diverse"), default="balanced",
                        help="balanced: 方式別の枠。diverse: 方式と向きに分散（計500本）。legacy: 従来の長さ順500本")
    parser.add_argument("--candidate-ranking", choices=("score", "large-clear", "near-clear"), default="score",
                        help="score: 従来順。large-clear: 面積最大。near-clear: 四隅の平均y最大（後2方式は同じスコア条件）")
    parser.add_argument("--compare-rankings", action="store_true",
                        help="検出1回・同じ候補でlarge-clearとnear-clearを比較保存。照合は行わない")
    parser.add_argument("--score-margin", type=float, default=0.05,
                        help="large-clear/near-clearで許容する最高目地スコアとの差。0～1（暫定値0.05）")
    parser.add_argument("--clahe", action="store_true", help="検出用の縮小グレー画像だけをCLAHE補正（既定はオフ）")
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0, help="CLAHEのコントラスト制限。正の有限値（暫定値2.0）")
    parser.add_argument("--clahe-grid", type=int, default=8, help="CLAHEの各軸の画像分割数1～64。床タイル数ではない（既定8）")
    parser.add_argument("--wall-check", action="store_true",
                        help="辺の外側が床（細かな模様がある面）かを調べ、壁・幅木に接する候補を除く（既定はオフ）")
    parser.add_argument("--wall-texture", type=float, default=0.45,
                        help="辺の外側の模様量（画像全体の中央値に対する比）の下限。0～1（暫定値0.45）")
    parser.add_argument("--multi-cell-check", action="store_true",
                        help="候補の縦・横が格子の何マス分かを推定し、明らかな2枚分以上の候補を除く（既定はオフ）")
    parser.add_argument("--max-cell-ratio", type=float, default=1.8,
                        help="--multi-cell-check で除くマス数の下限。1より大きい値（暫定値1.8）")
    parser.add_argument("--tile-size-check", action="store_true",
                        help="床の上での大きさで1枚のタイルかを調べ、複数枚分の候補は1枚ずつに分ける（既定はオフ。HANDOVER 9.27）")
    parser.add_argument("--focal-ratio", type=float, default=Config.focal_ratio,
                        help="--tile-size-check で使う焦点距離÷画像の長辺。スマホやレンズを変えたら測り直す（既定0.765）")
    parser.add_argument("--tile-side", type=float, default=Config.tile_side,
                        help="--tile-size-check で使うタイルの1辺÷カメラの高さ（既定0.397）")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.satsuei:
        parser.error("--satsueiを指定してください。")
    if args.neighbour_check and not args.run_sweep:
        parser.error("--neighbour-check は --run-sweep と一緒に指定してください。")
    if args.compare_rankings and args.run_sweep:
        parser.error("--compare-rankingsは検出選択の比較専用です。--run-sweepとは同時指定できません。")
    c = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
    if not math.isfinite(c.score_margin) or not 0 <= c.score_margin <= 1:
        raise ValueError("score-marginは0～1の有限値です。")
    if (c.max_side < 200 or not 0 < c.min_length < 1 or c.dark_difference <= 0
            or not 0 < c.line_support <= 1 or not 0 < c.side_support <= 1
            or not 0 < c.angle_tolerance < 30 or not 0 < c.min_area < c.max_area < 1
            or c.max_candidates < 1 or c.seed < 0):
        raise ValueError("検出設定の範囲が不正です。")
    if (not math.isfinite(c.clahe_clip_limit) or c.clahe_clip_limit <= 0
            or not 1 <= c.clahe_grid <= 64):
        raise ValueError("CLAHE設定が不正です。clip-limitは正の有限値、gridは1～64です。")
    if not math.isfinite(c.wall_texture) or not 0 < c.wall_texture < 1:
        raise ValueError("wall-textureは0～1の値です。")
    if not math.isfinite(c.max_cell_ratio) or c.max_cell_ratio <= 1:
        raise ValueError("max-cell-ratioは1より大きい値です。")
    if c.tile_size_check and c.multi_cell_check:
        raise ValueError("--tile-size-check と --multi-cell-check は、どちらか一つだけ指定してください。")
    if not all(math.isfinite(v) and 0.05 < v < 5 for v in (c.focal_ratio, c.tile_side)):
        raise ValueError("focal-ratio・tile-sideは0.05～5の値です。")
    image_path = path_of(args.satsuei)
    image = read_image(image_path)
    output = path_of(args.output) if args.output else BASE / "kekka" / ("auto_grout_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if output.exists():
        raise FileExistsError(f"結果フォルダが既にあります：{output}")
    started = time.perf_counter()
    # 比較時の共通候補生成は従来スコア順で行い、両方式の選択はその後だけに適用。
    detection_config = replace(c, candidate_ranking="score") if args.compare_rankings else c
    result = detect(image, detection_config)
    if args.compare_rankings:
        found = compare_rankings(image, result, output, detection_config, image_path)
        print(f"比較・診断保存時間：{time.perf_counter() - started:.2f}秒", flush=True)
        print(f"保存先：{output}", flush=True)
        if not found:
            print("候補がありません。比較結果を保存しました。照合は実行しません。", file=sys.stderr)
            raise SystemExit(2)
        return
    rows = save_results(image, result, output, c)
    print(f"検出・診断保存時間：{time.perf_counter() - started:.2f}秒", flush=True)
    if not rows:
        print("タイルを検出できませんでした。診断画像を確認してください。照合は実行しません。", file=sys.stderr)
        raise SystemExit(2)
    if args.run_sweep:
        run_sweep(args, rows[0], image_path, image.shape, output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"実行できませんでした：{exc}", file=sys.stderr)
        raise SystemExit(1)

