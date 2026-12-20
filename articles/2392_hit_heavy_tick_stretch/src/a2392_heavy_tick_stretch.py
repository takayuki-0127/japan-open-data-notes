"""2392 重いコマで刻みが3回に1回だけ2倍に延びると、速さ800の弾の見逃しは何%から何%に増えるのか？（当たり判定）

企画133の共通の場（場の種2385）。v＝800 に置きかえ、大きさ・厚さ・向き・位相は場のまま。確かめ方 end。
刻みの並びを tick_times(60, (1, 1, 2))（1/60・1/60・2/60 のくり返し、1周4/60秒、1秒あたり45回）にする。
位相は1周に対して一様（撃つ時刻＝ph×1周の長さ）。比べに一定の60回と一定の45回（1秒あたりの回数をそろえた場合）。
比べる式：重なっている長さ D＝(w＋s)/vx。t_in は1周の中で一様なので、長さ d_j の刻みに入った弾は (d_j−D)/d_j の確率で見逃す。
見逃しの確率（式）＝Σ_j max(0, d_j−D) ÷ 1周の長さ。
確かめ：延びる割合を2回に1回・4回に1回、延びる長さ1.5倍・3倍、速さ600・1,000、場を作り直す（種 239201〜239203）。
場面の種2392の乱数は使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2392）。企画133の共通の場（乱数 seed 2385）"
V0 = 800.0
HEAVY = (1, 1, 2)


def per_sec(pattern, hz=60):
    return hz * len(pattern) / sum(pattern)


def count(F, pattern=(1,), hz=60, v=V0, detail=False):
    ticks, per = tick_times(hz, pattern)
    t_in, t_out, vx = slab_interval(F, per, v=v)
    found, _ = detect(t_in, t_out, ticks, "end")
    miss = ~found
    D = t_out - t_in
    d = np.asarray(pattern, float) / hz
    formula = sum(np.maximum(0.0, dj - D) for dj in d) / per
    r = {"pattern": "-".join(f"{p:g}" for p in pattern), "hz_base": hz, "ticks_per_sec": per_sec(pattern, hz),
         "v": v, "miss_pct": float(100 * miss.mean()), "miss_n": int(miss.sum()),
         "formula_miss_pct": float(100 * formula.mean())}
    if detail:
        i = np.searchsorted(ticks, t_in, side="left")
        seg = ticks[i] - ticks[i - 1]                # t_in が入った刻みの長さ
        long_ = seg > d.min() * 1.01
        r["long_time_share_pct"] = float(100 * d[d > d.min() * 1.01].sum() / per)
        r["miss_pct_in_long"] = float(100 * miss[long_].mean())
        r["miss_pct_in_short"] = float(100 * miss[~long_].mean())
        r["miss_share_in_long_pct"] = float(100 * miss[long_].sum() / miss.sum())
        r["bullets_in_long_pct"] = float(100 * long_.mean())
        del i, seg, long_
    del t_in, t_out, vx, found, miss, D, formula
    return r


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

    u60 = count(F, (1,), detail=False)
    hv = count(F, HEAVY, detail=True)
    u45 = count(F, (1,), hz=45)
    out["main"] = {"uniform60": u60, "heavy_1_1_2": hv, "uniform45": u45,
                   "ratio_heavy_over_uniform60": hv["miss_pct"] / u60["miss_pct"],
                   "ratio_heavy_over_uniform45": hv["miss_pct"] / u45["miss_pct"],
                   "diff_heavy_minus_uniform60_pt": hv["miss_pct"] - u60["miss_pct"]}

    # ---- 延び方を変える（それぞれ、1秒あたりの回数をそろえた一定の刻みと並べる） ----
    rob = []
    for name, pat in (("3回に1回2倍（主な置き方）", HEAVY), ("2回に1回2倍", (1, 2)), ("4回に1回2倍", (1, 1, 1, 2)),
                      ("3回に1回1.5倍", (1, 1, 1.5)), ("3回に1回3倍", (1, 1, 3))):
        a = count(F, pat, detail=True)
        b = count(F, (1,), hz=per_sec(pat))
        rob.append({"variant": name, "v": V0, "pattern": a["pattern"], "ticks_per_sec": a["ticks_per_sec"],
                    "miss_pct_uniform60": u60["miss_pct"], "miss_pct_stretch": a["miss_pct"],
                    "formula_miss_pct_stretch": a["formula_miss_pct"],
                    "miss_pct_uniform_same_rate": b["miss_pct"],
                    "miss_share_in_long_pct": a["miss_share_in_long_pct"], "long_time_share_pct": a["long_time_share_pct"]})
    for v in (600.0, 1000.0):
        a = count(F, HEAVY, v=v, detail=True); b = count(F, (1,), hz=45, v=v); c = count(F, (1,), v=v)
        rob.append({"variant": f"速さ{int(v):,}", "v": v, "pattern": a["pattern"], "ticks_per_sec": a["ticks_per_sec"],
                    "miss_pct_uniform60": c["miss_pct"], "miss_pct_stretch": a["miss_pct"],
                    "formula_miss_pct_stretch": a["formula_miss_pct"],
                    "miss_pct_uniform_same_rate": b["miss_pct"],
                    "miss_share_in_long_pct": a["miss_share_in_long_pct"], "long_time_share_pct": a["long_time_share_pct"]})
    for k in (1, 2, 3):
        G = make_field(seed=239200 + k)
        a = count(G, HEAVY, detail=True); b = count(G, (1,), hz=45); c = count(G, (1,))
        rob.append({"variant": f"場を作り直す（種{239200 + k}）", "v": V0, "pattern": a["pattern"],
                    "ticks_per_sec": a["ticks_per_sec"], "miss_pct_uniform60": c["miss_pct"],
                    "miss_pct_stretch": a["miss_pct"], "formula_miss_pct_stretch": a["formula_miss_pct"],
                    "miss_pct_uniform_same_rate": b["miss_pct"],
                    "miss_share_in_long_pct": a["miss_share_in_long_pct"], "long_time_share_pct": a["long_time_share_pct"]})
        del G
    out["robust"] = rob

    # ---- 速さを変える（図3） ----
    sweep = []
    for v in range(400, 2001, 200):
        a = count(F, (1,), v=float(v)); b = count(F, HEAVY, v=float(v)); c = count(F, (1,), hz=45, v=float(v))
        sweep.append({"v": v, "miss_pct_uniform60": a["miss_pct"], "miss_pct_heavy": b["miss_pct"],
                      "miss_pct_uniform45": c["miss_pct"], "formula_miss_pct_heavy": b["formula_miss_pct"]})
    out["speed_sweep"] = sweep

    with open(RES / "a2392_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "miss_by_speed.csv", sweep)

    # ---- 図1：主な比べ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    rows = [("一定の60回", u60, GRAY), ("3回に1回2倍\n（1秒に45回）", hv, ORANGE), ("一定の45回", u45, LIGHT)]
    for k, (lab, r, c) in enumerate(rows):
        ax.bar(k, r["miss_pct"], color=c, width=0.55)
        ax.text(k, r["miss_pct"] + 0.1, f"{r['miss_pct']:.3f}%", ha="center", fontsize=10)
        ax.plot(k, r["formula_miss_pct"], "o", color=INK, ms=5)
    ax.plot([], [], "o", color=INK, ms=5, label="式の値")
    ax.set_xticks(range(3)); ax.set_xticklabels([x[0] for x in rows])
    ax.set_ylabel("見逃しの割合（200万個のうち、%）")
    ax.set_ylim(0, hv["miss_pct"] * 1.18)
    ax.set_title("速さ800：延びる刻みで見逃しが増え、同じ回数の一定の刻みより多い")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2392_main_bars.png", SRC)

    # ---- 図2：延び方を変える ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    sub = rob[:5]
    xs = np.arange(len(sub))
    a = [r["miss_pct_stretch"] for r in sub]; b = [r["miss_pct_uniform_same_rate"] for r in sub]
    ax.bar(xs - 0.19, a, width=0.36, color=ORANGE, label="延びる刻み")
    ax.bar(xs + 0.19, b, width=0.36, color=LIGHT, label="同じ1秒あたりの回数の一定の刻み")
    for x, va, vb in zip(xs, a, b):
        ax.text(x - 0.19, va + 0.15, f"{va:.2f}", ha="center", fontsize=8.5)
        ax.text(x + 0.19, vb + 0.15, f"{vb:.2f}", ha="center", fontsize=8.5)
    ax.axhline(u60["miss_pct"], color=GRAY, ls=":", lw=1, label=f"一定の60回（{u60['miss_pct']:.2f}%）")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['variant'].replace('（主な置き方）', '')}\n（1秒に{r['ticks_per_sec']:.1f}回）" for r in sub], fontsize=8.5)
    ax.set_ylabel("見逃しの割合（速さ800、%）")
    ax.set_ylim(0, max(a + b) * 1.15)
    ax.set_title("延び方を変えても、延びる刻みのほうが見逃しが多い")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2392_stretch_variants.png", SRC)

    # ---- 図3：速さと見逃し ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    vs = [r["v"] for r in sweep]
    ax.plot(vs, [r["miss_pct_uniform60"] for r in sweep], "o-", color=GRAY, ms=4, label="一定の60回")
    ax.plot(vs, [r["miss_pct_heavy"] for r in sweep], "o-", color=ORANGE, ms=4, label="3回に1回2倍（1秒に45回）")
    ax.plot(vs, [r["miss_pct_uniform45"] for r in sweep], "o-", color=BLUE, ms=4, label="一定の45回")
    ax.axvline(V0, color=GRAY, lw=0.8)
    ax.text(V0 + 20, 20, "速さ800", fontsize=8.5, color=GRAY)
    ax.set_xlabel("弾の速さ（全部の弾で同じ値）")
    ax.set_ylabel("見逃しの割合（%）")
    ax.set_title("速さ400〜2,000のどこでも、延びる刻みは一定の45回より見逃しが多い")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_ylim(0, None)
    save(fig, "a2392_miss_by_speed.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
