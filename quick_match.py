r"""写真1枚・目地使用率1条件を素早く照合する常駐プログラム（学校のWindows・GPU用）。

起動時に1回だけ：登録DB（3〜9階、step4_teian_grout.DEFAULT_FLOOR_DATABASES）の読み込み、GPUの準備、
登録特徴点の選択（指定した使用率）とGPUへの転送、計算プログラムの準備（ダミーの照合1回）を行う。
その後は写真ごとに：自動タイル検出 → 1タイルの特徴点抽出 → 280タイル×4回転の照合（GPU一括）だけを行う。

照合の計算・結果の選び方は step4_teian_grout.py --sweep（run_condition）と同じ。検出は step4_auto_grout.py と同じ。
既定の検出設定は HANDOVER 9.15 の選び方（--wall-check --min-length 0.05 --candidate-ranking near-clear
--score-margin 1）に、床の上での大きさの確認（--tile-size-check、9.27）を加えたもの。結果のファイルは書き出さない（速さ優先。詳しく見るときは --sweep を使う）。

使い方（yuka_shimon フォルダで）：
  & $env:USERPROFILE\.venvs\yuka_shimon\Scripts\python.exe -u quick_match.py --keep 0 --ransac-mode best --neighbour-check
  → 「写真>」に画像のパス（例 gazou\satsuei\satsuei3_1.jpg）を入れて Enter。空行または q で終了。
  --images a.jpg b.jpg を付けると、その写真を順に照合して終了する（時間の計測用）。
  --neighbour-check：1位の答えを写真に写っている隣のタイルで確かめ、1枚でも一致すれば受理する（HANDOVER 9.25）。
  1枚一致した時点でやめるので、受理になる写真ほど速い（受理・棄却は --sweep と同じ）。
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import step4_auto_grout as ag
import step4_teian_grout as tg
from gpu_match import make_backend
from step4_teian import parse_quad, rotate_features


def location_rank(reports, selected_db):
    """run_condition と同じ選び方：タイルごとに4回転で (一致割合, インライア数) 最大、地点ごとに最大。"""
    rows, by_location = [], {}
    for di, registered in enumerate(selected_db):
        selected = None
        for turns, report in enumerate(reports[di]):
            rank = (report["score"], report["inliers"])
            if selected is None or rank > selected["rank"]:
                selected = {"rank": rank, "report": report, "turns": turns}
        location = tg.location_key(registered)
        row = {"floor": registered.get("floor"), "location": registered["location"],
               "tile": registered["tile_index"], "score": selected["rank"][0], "inliers": selected["rank"][1]}
        rows.append(row)
        if location not in by_location or selected["rank"] > by_location[location]["rank"]:
            by_location[location] = {**selected, "row": row}
    ranked = sorted(by_location.items(), key=lambda v: (-v[1]["rank"][0], -v[1]["rank"][1],
                    v[0][0] is not None, v[0][0] or 0, v[0][1]))
    return ranked, rows


def main():
    parser = argparse.ArgumentParser(description="写真1枚・1条件の素早い照合（常駐）")
    parser.add_argument("--keep", type=float, default=0.0, help="目地上の特徴点の使用率（%%）。既定0")
    parser.add_argument("--ransac-mode", choices=("first", "best"), default="first")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin", type=float, default=4.0,
                        help="参考表示：1位と別地点の最良との一致割合の差がこれ以上なら受理（HANDOVER 9.13・9.16）")
    parser.add_argument("--neighbour-check", action="store_true",
                        help="1位の答えを隣のタイルで確かめて受理・棄却を決める（HANDOVER 9.25）")
    parser.add_argument("--default-detection", action="store_true",
                        help="検出を step4_auto_grout.py の既定設定にする（9.15の選び方を使わない）")
    parser.add_argument("--images", nargs="*", help="指定した写真を順に照合して終了（計測用）")
    args = parser.parse_args()
    if not 0 <= args.keep <= 100:
        parser.error("--keep は0〜100です。")

    started = time.perf_counter()
    runtime = replace(tg.Config(), seed=args.seed, ransac_mode=args.ransac_mode)
    db_args = SimpleNamespace(floor_db=None, grout_cache=None, expected_db=None, expected_floor=None)
    db_pools, c, _ = tg.load_registered_databases(db_args, runtime)
    backend = make_backend("gpu")
    selected_db = [tg.choose_features(p, args.keep, c) for p in db_pools]
    mc = tg.matching_config(c)
    # 計算プログラムの準備：登録タイル1枚を撮影側として1回照合する（GPUのコンパイル・DBの転送をここで済ませる）。
    warm = {**tg.choose_features(db_pools[0], args.keep, c),
            "image": np.zeros((c.canvas_size, c.canvas_size), np.uint8)}  # DBには画像が無いので形だけ
    backend.compare_all(selected_db, [rotate_features(warm, t, c.canvas_size) for t in range(4)], mc)
    det = ag.Config() if args.default_detection else replace(
        ag.Config(), min_length=0.05, wall_check=True, candidate_ranking="near-clear",
        score_margin=1.0, tile_size_check=True)
    print(f"準備完了：{len(db_pools)}タイル / 使用率{args.keep:g}% / RANSAC {args.ransac_mode} / "
          f"{backend.name} / 準備{time.perf_counter() - started:.1f}秒", flush=True)

    def run(path_text):
        t0 = time.perf_counter()
        image = ag.read_image(ag.path_of(path_text))
        t1 = time.perf_counter()
        found = ag.detect(image, det)["candidates"]
        t2 = time.perf_counter()
        if not found:
            print(f"{path_text}：タイルを検出できませんでした（検出{t2 - t1:.2f}秒）", flush=True)
            return
        # step4_auto_grout.py --run-sweep と同じく、四隅を小数2桁の文字列にしてから読む。
        quads = [parse_quad(";".join(f"{x:.2f},{y:.2f}" for x, y in r["quad_original"])) for r in found]
        quad = quads[0]
        pool = tg.extract_pool(image, quad, c)
        query = tg.choose_features(pool, args.keep, c)
        rotations = [rotate_features(query, t, c.canvas_size) for t in range(4)]
        t3 = time.perf_counter()
        reports = backend.compare_all(selected_db, rotations, mc)
        t4 = time.perf_counter()
        ranked, _ = location_rank(reports, selected_db)
        (floor, location), top = ranked[0]
        score = top["rank"][0] * 100
        second = ranked[1][1]["rank"][0] * 100 if len(ranked) > 1 else 0.0
        accepted6 = top["rank"][0] > c.threshold
        accepted_margin = score - second >= args.margin
        label = tg.location_text(floor, location, top["row"]["tile"])
        print(f"{path_text}：1位 {label}（一致割合{score:.1f}%、別地点の最良{second:.1f}%、差{score - second:.1f}pt）"
              f" / 6%基準：{'受理' if accepted6 else '該当なし'} / 差{args.margin:g}pt基準：{'受理' if accepted_margin else '該当なし'}",
              flush=True)
        extra = ""
        if args.neighbour_check:
            hypothesis = {"floor": floor, "location": location, "tile": top["row"]["tile"], "turns": top["turns"]}
            checked = tg.check_neighbours(image, quad, quads, hypothesis, args.keep, selected_db, c, backend,
                                          stop_at_first=True)
            sides = "・".join(f"{tg.nc.SIDE_TEXT[r['side']]}{'○' if r['agrees'] else '×'}"
                             for r in checked["rows"] if r["agrees"] is not None) or "確かめられる隣が写っていない"
            print(f"  隣のタイルでの確認：{'受理 → ' + label if checked['accepted'] else '棄却（該当なし）'}（{sides}）", flush=True)
            extra = f"隣の確認{checked['seconds']:.2f}秒・"
        print(f"  時間：読込{t1 - t0:.2f}秒・検出{t2 - t1:.2f}秒・特徴点{t3 - t2:.2f}秒・照合{t4 - t3:.2f}秒・{extra}"
              f"合計{time.perf_counter() - t0:.2f}秒", flush=True)

    if args.images:
        for path_text in args.images:
            run(path_text)
        return
    while True:
        try:
            line = input("写真> ").strip().strip('"')
        except EOFError:
            break
        if not line or line.lower() == "q":
            break
        try:
            run(line)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"実行できませんでした：{exc}", flush=True)


if __name__ == "__main__":
    main()
