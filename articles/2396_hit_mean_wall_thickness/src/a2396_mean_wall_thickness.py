"""2396 厚さ5〜40の壁が並ぶ面で、壁の厚さの平均で見逃しを見込むと、薄い壁の分で見逃しを何%少なく見るのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う。1秒に60回、刻みの終わりの位置だけで確かめる（end）。
本当の見逃し＝場のままの割合。見込み＝全部の弾の厚さを8種類の平均22.5に置きかえた割合（大きさ・速さ・向き・位相は場のまま）。
数える量＝（本当−見込み）÷本当×100（%）。厚さごとの見逃しの割合も並べる。
比べる式：1個ずつの見逃しの確率 max(0, 1−(w＋s)/(v·cosθ·刻みの長さ)) の200万個の平均。
確かめ：1秒に30・120回、厚さ5〜20の弾だけ（見込みは12.5）・20〜40の弾だけ（見込みは30）、大きさを全部10。
この場面は場面の乱数を使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED, WALLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2396
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"


def miss_and_formula(F, hz, **kw):
    ticks, per = tick_times(hz)
    t_in, t_out, vx = slab_interval(F, per, **kw)
    found, _ = detect(t_in, t_out, ticks, "end")
    del t_in, t_out
    s = kw.get("s", F["s"]); w = kw.get("w", F["w"])
    p = np.maximum(0.0, 1.0 - (w + s) / (vx / hz))
    return ~found, p


def compare(F, hz, sel=None, s=None, label=""):
    """sel：数える弾（厚さで選ぶ）。見込みは選んだ弾の厚さを、選んだ種類の平均に置きかえる"""
    kw = {} if s is None else {"s": s}
    w_used = WALLS if sel is None else np.array(sel, dtype=float)
    mask = np.ones(F["w"].shape, bool) if sel is None else np.isin(F["w"], w_used)
    w_mean = float(w_used.mean())
    miss, p = miss_and_formula(F, hz, **kw)
    miss_e, p_e = miss_and_formula(F, hz, w=w_mean, **kw)
    act = float(100 * miss[mask].mean()); est = float(100 * miss_e[mask].mean())
    fa = float(100 * p[mask].mean()); fe = float(100 * p_e[mask].mean())
    r = {"variant": label, "hz": hz, "walls": [int(x) for x in w_used], "w_mean": w_mean, "n": int(mask.sum()),
         "actual_pct": act, "est_pct_mean_w": est, "under_pct": 100 * (act - est) / act,
         "formula_actual_pct": fa, "formula_est_pct": fe, "formula_under_pct": 100 * (fa - fe) / fa,
         "by_wall_pct": {str(int(x)): float(100 * miss[F["w"] == x].mean()) for x in w_used},
         "by_wall_formula_pct": {str(int(x)): float(100 * p[F["w"] == x].mean()) for x in w_used}}
    del miss, p, miss_e, p_e
    return r


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    out["main"] = compare(F, 60, label="1秒に60回・厚さ5〜40（共通の場）")
    print("main", round(time.time() - t0, 1))
    out["robust"] = [
        out["main"],
        compare(F, 30, label="1秒に30回"),
        compare(F, 120, label="1秒に120回"),
        compare(F, 60, sel=(5, 10, 15, 20), label="厚さ5〜20の弾だけ"),
        compare(F, 60, sel=(20, 25, 30, 35, 40), label="厚さ20〜40の弾だけ"),
        compare(F, 60, s=10.0, label="大きさを全部10"),
    ]
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    keys = ["variant", "hz", "w_mean", "n", "actual_pct", "est_pct_mean_w", "under_pct",
            "formula_actual_pct", "formula_est_pct", "formula_under_pct"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in out["robust"]:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    by = {r["hz"]: r for r in out["robust"][:3]}
    with open(DATA / "miss_by_wall.csv", "w", encoding="utf-8") as f:
        f.write("wall,miss_pct_30,miss_pct_60,miss_pct_120,formula_pct_60\n")
        for x in WALLS:
            k = str(int(x))
            f.write(f"{int(x)},{by[30]['by_wall_pct'][k]:.6f},{by[60]['by_wall_pct'][k]:.6f},{by[120]['by_wall_pct'][k]:.6f},"
                    f"{by[60]['by_wall_formula_pct'][k]:.6f}\n")

    m = out["main"]
    # ---- 図1：厚さごとの見逃しと、平均の厚さでの見込み ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = WALLS
    vals = [m["by_wall_pct"][str(int(w))] for w in WALLS]
    ax.bar(x, vals, 3.6, color=BLUE, label="厚さごとの見逃しの割合")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(m["actual_pct"], color=INK, lw=1.2, label=f"本当（8種類の平均）{m['actual_pct']:.2f}%")
    ax.axhline(m["est_pct_mean_w"], color=ORANGE, lw=1.2, ls="--", label=f"平均の厚さ22.5で見込む {m['est_pct_mean_w']:.2f}%")
    ax.axvline(22.5, color=ORANGE, lw=0.8, ls=":")
    ax.set_xticks(WALLS); ax.set_xlabel("壁の厚さ"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, 37)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"平均の厚さで見込むと、見逃しを{m['under_pct']:.1f}%少なく見る（1秒に60回）")
    save(fig, f"a{NO}_by_wall.png", SRC + "。厚さごとに約25万個")

    # ---- 図2：置き方を変えた確かめ ----
    rb = out["robust"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    xx = np.arange(len(rb)); bw = 0.38
    ax.bar(xx - bw / 2, [r["actual_pct"] for r in rb], bw, color=BLUE, label="本当（厚さは場のまま）")
    ax.bar(xx + bw / 2, [r["est_pct_mean_w"] for r in rb], bw, color=ORANGE, label="平均の厚さで見込む")
    for xi, r in zip(xx, rb):
        top = max(r["actual_pct"], r["est_pct_mean_w"])
        ax.text(xi, top + 0.8, (f"{r['under_pct']:.3f}%少ない" if r["under_pct"] > 99.9 else f"{r['under_pct']:.1f}%少ない"), ha="center", va="bottom", fontsize=8.5)
    labels = ["60回\n5〜40", "30回", "120回", "60回\n5〜20だけ", "60回\n20〜40だけ", "60回\n大きさ10"]
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("見逃しの割合（%）"); ax.set_ylim(0, max(r["actual_pct"] for r in rb) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("どの置き方でも、平均の厚さの見込みは本当より少ない")
    save(fig, f"a{NO}_robust.png", SRC + "。「5〜20だけ」「20〜40だけ」は場の弾のうちその厚さの弾だけを数え、見込みは12.5・30")

    # ---- 図3：厚さに対する見逃しの形（30・60・120回） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for hz, c in ((30, GREEN), (60, BLUE), (120, ORANGE)):
        r = by[hz]
        ys = [r["by_wall_pct"][str(int(w))] for w in WALLS]
        ax.plot(WALLS, ys, "o-", color=c, label=f"1秒に{hz}回（厚さごと）")
        ax.plot([22.5], [r["est_pct_mean_w"]], "D", color=c, ms=7, mfc="white")
        ax.plot([22.5], [r["actual_pct"]], "s", color=c, ms=6)
    ax.plot([], [], "s", color=GRAY, label="本当（8種類の平均）")
    ax.plot([], [], "D", color=GRAY, mfc="white", label="厚さ22.5で見込む")
    ax.set_xticks(WALLS); ax.set_xlabel("壁の厚さ"); ax.set_ylabel("見逃しの割合（%）")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=1)
    ax.set_title("厚さに対して下に膨らむ形なので、平均の厚さでは少なく出る")
    save(fig, f"a{NO}_curve_by_hz.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
