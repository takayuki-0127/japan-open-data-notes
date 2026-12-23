"""3219 の確かめ：始めの16マスに目立つ色が入った割合が、4つの広さとも式より小さいのは偶然か

置き方のコードは a3219_rare_bright_color.py と同じ乱数の番号を使う。場所だけを引くので軽い。
始めの色を増やした390通りと、種を変えた200通り（10通りずつ）で数え、最後に、始めの色を別の10通りにしたときに近い色が残る割合を数える。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import numpy as np
from common import make_field, start_order, regroup, FIELD_SEED, COLORS, IMAGES, SIDE, RES
from a3219_rare_bright_color import SHARES, LINE, mark_plan, nearest, kept, share_band, tidy_num

CELLS = [c for _, c in SHARES]
SEEDS = range(500001, 500201)


def hits(seed, turns):
    """始めの16マスに、目立つ色のマスが1つでも入ったか［広さ×枚×回］"""
    y, x = np.mgrid[0:SIDE, 0:SIDE] + .5; h = np.zeros((4, IMAGES, len(turns)), bool)
    for i in range(IMAGES):
        g = np.random.default_rng([seed, 7, i]); g.random((1000, 3)); y0, x0 = g.random(2) * SIDE
        rank = np.empty(SIDE * SIDE, int); rank[np.argsort(((y - y0) ** 2 + (x - x0) ** 2).ravel(), kind="stable")] = np.arange(SIDE * SIDE)
        for t, u in enumerate(turns):
            first = rank[start_order(SIDE * SIDE, i, seed, u)[:COLORS]].min()
            h[:, i, t] = [first < c for c in CELLS]
    return h


def main():
    a = hits(FIELD_SEED, range(400)); m = a[:, :, :10].sum((1, 2)); b = np.array([hits(s, range(10)).sum((1, 2)) for s in SEEDS])
    out = {"main_runs_hit": m, "shares": [s for s, _ in SHARES], "formula_pct": [100 * (1 - (1 - c / SIDE ** 2) ** COLORS) for c in CELLS],
           "same_images_turns": 390, "same_images_hit_pct": 100 * a[:, :, 10:].mean((1, 2)),
           "new_seeds": len(b), "new_seeds_hit_pct": 100 * b.mean(0) / (10 * IMAGES), "new_seeds_runs_min": b.min(0), "new_seeds_runs_max": b.max(0), "new_seeds_as_small_as_main": (b <= m).sum(0)}
    F = make_field(); d = np.empty((2, IMAGES, 10))
    for i in range(IMAGES):
        col, at, _ = mark_plan(F[i], i, FIELD_SEED)
        for j, c in enumerate(CELLS[1:3]):
            px = F[i].reshape(-1, 3).copy(); px[at[:c]] = col
            d[j, i] = [nearest(regroup(px, px[start_order(SIDE * SIDE, i, FIELD_SEED, t)[:COLORS]]), col) for t in range(10, 20)]
    out["other_10_turns"] = [{"share": SHARES[j + 1][0], "runs_hit": int(a[j + 1, :, 10:20].sum()), "kept_pct": share_band(kept(d[j])), "kept_images_by_turn": (d[j] <= LINE).sum(0)} for j in range(2)]
    with open(RES / "a3219_start_hit_check.json", "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)
    print(json.dumps(tidy_num(out), ensure_ascii=False))


if __name__ == "__main__":
    main()
