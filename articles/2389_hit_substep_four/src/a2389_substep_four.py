"""2389 1刻みを4つに分けて確かめると、見逃しは何%まで下がり、確かめる回数は何倍になるのか？（当たり判定）

企画133の共通の場（場の種2385）。1秒に60回の1刻みを k 個に分け、分けた刻みの終わりの位置ごとに
end と同じ確かめをする（＝1秒に 60k 回の end と同じ並び）。主な比べは k＝1・2・4。
確かめる回数＝1秒あたりの重なりの確かめの回数（60k 回、作りどおり k 倍）。
比べる式：1個ずつの見逃しの確率 max(0, 1−(w＋s)/(vx×刻みの長さ)) の200万個の平均。
確かめ：分ける数1〜8、速さの上限6,000（場を作り直す）、場を作り直す（種 238901〜238905）、line と並べる。
場面の種2389の乱数は使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED,
                    SIZE_MIN, SIZE_MAX, WALLS, ANGLE_MAX, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2389）。企画133の共通の場（乱数 seed 2385）"
HZ0 = 60
BANDS = [50, 500, 1000, 1500, 2000, 2500, 3000]


def make_field_vmax(seed, vmax, rounds=1000, n=2000):
    """make_field と同じ順番で引き、速さの上限だけを変える（場を作り直す確かめ）"""
    rng = np.random.default_rng(seed)
    s = rng.uniform(SIZE_MIN, SIZE_MAX, (rounds, n))
    v = rng.uniform(50.0, vmax, (rounds, n))
    w = WALLS[rng.integers(0, len(WALLS), (rounds, n))]
    theta = rng.uniform(-ANGLE_MAX, ANGLE_MAX, (rounds, n))
    ph = rng.random((rounds, n))
    return dict(s=s, v=v, w=w, theta=theta, ph=ph)


def count(F, k, mode="end", bands=False):
    hz = HZ0 * k
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per)
    found, _ = detect(t_in, t_out, ticks, mode)
    miss = ~found
    L = F["w"] + F["s"]
    p = np.maximum(0.0, 1.0 - L / (vx / hz))
    r = {"split": k, "mode": mode, "checks_per_sec": hz, "checks_ratio": k,
         "miss_pct": float(100 * miss.mean()), "miss_n": int(miss.sum()),
         "formula_miss_pct": float(100 * p.mean()),
         "can_miss_pct": float(100 * (p > 0).mean())}
    out_b = None
    if bands:
        out_b = []
        for lo, hi in zip(BANDS[:-1], BANDS[1:]):
            sel = (F["v"] >= lo) & (F["v"] < hi)
            out_b.append({"split": k, "v_lo": lo, "v_hi": hi, "n": int(sel.sum()),
                          "miss_pct": float(100 * miss[sel].mean()),
                          "formula_miss_pct": float(100 * p[sel].mean())})
    del t_in, t_out, vx, found, miss, p, L
    return r, out_b


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 分ける数 1〜8 と、line（1刻み1回の線の確かめ） ----
    by_split, band_rows = [], []
    for k in range(1, 9):
        r, b = count(F, k, bands=k in (1, 2, 4))
        by_split.append(r)
        if b:
            band_rows += b
    line60, _ = count(F, 1, mode="line")
    d = {r["split"]: r for r in by_split}
    out["main"] = {"split1": d[1], "split2": d[2], "split4": d[4], "line_60": line60,
                   "ratio_miss_split1_over_split4": d[1]["miss_pct"] / d[4]["miss_pct"],
                   "ratio_miss_split1_over_split2": d[1]["miss_pct"] / d[2]["miss_pct"],
                   "ratio_miss_split2_over_split4": d[2]["miss_pct"] / d[4]["miss_pct"],
                   "checks_ratio_split4": 4,
                   "split4_miss_share_v_ge_2500": None}
    # 4つに分けたあとに残る見逃しの、速さ2,500以上の分
    ticks, per = tick_times(240)
    t_in, t_out, vx = slab_interval(F, per)
    found, _ = detect(t_in, t_out, ticks, "end")
    m4 = ~found
    out["main"]["split4_miss_share_v_ge_2500"] = float(100 * m4[F["v"] >= 2500].sum() / m4.sum())
    out["main"]["split4_min_v_missed"] = float(F["v"][m4].min())
    del t_in, t_out, vx, found, m4
    out["by_split"] = by_split
    out["by_speed_band"] = band_rows

    # ---- 場を作り直す確かめ ----
    rob = []
    variants = [("共通の場（速さ50〜3,000、種2385）", None)]
    variants += [("速さの上限6,000（種2385で引き直す）", ("vmax", 2385, 6000.0))]
    variants += [(f"場を作り直す（種{238900 + k}）", ("seed", 238900 + k, None)) for k in range(1, 6)]
    for name, how in variants:
        if how is None:
            G = F
        elif how[0] == "vmax":
            G = make_field_vmax(how[1], how[2])
        else:
            G = make_field(seed=how[1])
        row = {"variant": name}
        for k in (1, 2, 4):
            r, _ = count(G, k)
            row[f"miss_pct_split{k}"] = r["miss_pct"]
            row[f"formula_miss_pct_split{k}"] = r["formula_miss_pct"]
        l1, _ = count(G, 1, mode="line")
        row["miss_pct_line_60"] = l1["miss_pct"]
        row["ratio_split1_over_split4"] = row["miss_pct_split1"] / row["miss_pct_split4"]
        rob.append(row)
        if G is not F:
            del G
    out["robust"] = rob

    with open(RES / "a2389_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_split.csv", by_split)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "miss_by_speed_band.csv", band_rows)

    # ---- 図1：分ける数と見逃し・確かめる回数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ks = [r["split"] for r in by_split]
    ms = [r["miss_pct"] for r in by_split]
    cols = [BLUE if k in (1, 2, 4) else LIGHT for k in ks]
    ax.bar(ks, ms, color=cols, width=0.6, label="見逃しの割合（end）")
    for k, m in zip(ks, ms):
        ax.text(k, m + 0.25, f"{m:.3f}%" if m < 1 else f"{m:.2f}%", ha="center", fontsize=8.5)
    ax.plot(ks, [r["formula_miss_pct"] for r in by_split], "o", color=INK, ms=4, label="式の平均")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k}つ\n（{60 * k}回）" for k in ks], fontsize=9)
    ax.set_xlabel("60回の1刻みを分ける数（1秒あたりの確かめる回数）")
    ax.set_ylabel("見逃しの割合（200万個のうち、%）")
    ax.set_ylim(0, max(ms) * 1.15)
    ax.set_title("分ける数を倍にするごとに、見逃しは半分よりずっと大きく減る")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2389_miss_by_split.png", SRC)

    # ---- 図2：速さの帯ごとの見逃し（分けない・2つ・4つ） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    nb = len(BANDS) - 1
    xs = np.arange(nb)
    for j, (k, c) in enumerate(((1, GRAY), (2, ORANGE), (4, BLUE))):
        vals = [r["miss_pct"] for r in band_rows if r["split"] == k]
        ax.bar(xs + (j - 1) * 0.27, vals, width=0.26, color=c, label=f"{k}つ（{60 * k}回）" if k > 1 else "分けない（60回）")
        if k == 4:
            for x, vv in zip(xs, vals):
                ax.text(x + 0.27, vv + 0.5, f"{vv:.2f}", ha="center", fontsize=7.5, color=BLUE)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lo:,}〜{hi:,}" for lo, hi in zip(BANDS[:-1], BANDS[1:])], fontsize=9)
    ax.set_xlabel("弾の速さ（1秒あたりの長さ）")
    ax.set_ylabel("見逃しの割合（その帯の弾のうち、%）")
    ax.set_title("4つに分けても、残る見逃しは速い弾に集まる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2389_miss_by_speed.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    labs = ["共通の場\n（種2385）", "速さの上限\n6,000"] + [f"作り直し\n（種{238900 + k}）" for k in range(1, 6)]
    xs = np.arange(len(rob))
    for j, (k, c) in enumerate(((1, GRAY), (2, ORANGE), (4, BLUE))):
        vals = [r[f"miss_pct_split{k}"] for r in rob]
        ax.bar(xs + (j - 1) * 0.27, vals, width=0.26, color=c, label=f"{k}つ" if k > 1 else "分けない")
        if k == 4:
            for x, vv in zip(xs, vals):
                ax.text(x + 0.27, vv + 0.6, f"{vv:.2f}", ha="center", fontsize=7.5, color=BLUE)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("見逃しの割合（%）")
    ax.set_title("場を作り直しても値はほぼ同じ。速さの上限6,000では見逃しが増える")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2389_robust.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
