"""3250 1個ごとに0.2ずつでたらめに動く機械で、散らばりがいちばん小さくなるのは外れの何割を直すときで、直さないときの何分の1になるのか？（設定の直しすぎ）

共通の場（場の種3249）の500個・10,000回を使う。直す割合を変えて散らばりを数え、式の値と並べる。
機械の動きの大きさ・作る個数・ばらつきの形を変えると答えがどう動くかも見る。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, wander, make, square, spread_band, spread_ratio, settled_spread, spread_by_rule, best_share, q_inv,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, RES, DATA, save, plt, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3250。乱数の種 3249）"
SHARES = (.05, .1, .12, .14, .16, .18, .2, .22, .25, .27, .3, .4, .5, .7, 1)
MOVES = (.02, .05, .1, .2, .5, 1, 2)
GRID = np.arange(1, 101) / 100


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def put(o, name, band):
    o[name], o[name + "_low"], o[name + "_high"] = band


def lab(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z, w = make_noise(), wander(); run = lambda g, y=z, m=w: square(make(y, m, g)["out"])
    x0 = make(z, w, 0)["out"]; x18 = make(z, w, .18)["out"]; base, a18 = square(x0), square(x18)
    out["none"] = {"spread": list(spread_band(base)), "rule_500": spread_by_rule(0, .2)}
    out["by_items_counted"] = [{"items": n, "none_over_18": list(spread_ratio(square(x0[:n]), square(x18[:n])))} for n in (50, 100, 200, 500)]
    r = np.sqrt(base); out["none_per_run_p10_50_90"] = [float(q_inv(r, q)) for q in (.1, .5, .9)]
    r = np.sqrt(a18); out["share18_per_run_p10_50_90"] = [float(q_inv(r, q)) for q in (.1, .5, .9)]
    del x0, x18
    # ---- 直す割合 ----
    rows = []
    for g in SHARES:
        a = a18 if g == .18 else run(g); o = {"share": g}; put(o, "spread", spread_band(a)); put(o, "none_over", spread_ratio(base, a)); put(o, "over_18", spread_ratio(a, a18))
        o["rule_500"], o["rule_long"] = spread_by_rule(g, .2), settled_spread(g, .2); rows.append(o)
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows); out["best_counted"] = min(rows, key=lambda o: o["spread"])["share"]
    v = np.array([spread_by_rule(g, .2) for g in GRID]); near = GRID[v <= 1.01 * v.min()]
    out["rule"] = {"best_long": best_share(), "best_500_grid": float(GRID[v.argmin()]), "spread_500": float(v.min()), "none_over_500": spread_by_rule(0, .2) / float(v.min()),
                   "within_1pct": [float(near[0]), float(near[-1])]}
    # ---- 作る個数（式） ----
    out["by_items_rule"] = []
    for n in (50, 100, 200, 500, 1000, 2000):
        v = [spread_by_rule(g, .2, n) for g in GRID]; i = int(np.argmin(v))
        out["by_items_rule"].append({"items": n, "best_share": float(GRID[i]), "none": spread_by_rule(0, .2, n), "none_over": spread_by_rule(0, .2, n) / v[i]})
    # ---- 動きの大きさ：式と、数えた値 ----
    rows = []
    for d in MOVES:
        v = [spread_by_rule(g, d) for g in GRID]; i = int(np.argmin(v)); m = wander(d); b = run(0, m=m); fifth = run(.2, m=m); best = run(float(GRID[i]), m=m)
        o = {"move": d, "best_long_rule": best_share(d), "best_500_rule": float(GRID[i]), "none_rule": spread_by_rule(0, d), "best_rule": v[i], "none_over_rule": spread_by_rule(0, d) / v[i],
             "fifth_rule": spread_by_rule(.2, d), "full_rule": spread_by_rule(1, d)}
        put(o, "none", spread_band(b)); put(o, "fifth", spread_band(fifth)); put(o, "best", spread_band(best)); put(o, "none_over_best", spread_ratio(b, best)); put(o, "fifth_over_none", spread_ratio(fifth, b)); put(o, "fifth_over_best", spread_ratio(fifth, best))
        rows.append(o)
    out["by_move"] = rows; wcsv(RES / "by_move.csv", rows); del m
    lo, hi = .001, .1                    # 2割直すのと直さないのが同じ散らばりになる動き（500個、式）
    for _ in range(60):
        c = (lo + hi) / 2; lo, hi = (c, hi) if spread_by_rule(.2, c) > spread_by_rule(0, c) else (lo, c)
    out["fifth_equals_none_move_rule"] = lo
    # ---- ばらつきの形 ----
    out["shapes"] = []
    for sh in ("flat", "tails", "alike"):
        y = make_noise(shape=sh); a = {g: run(g, y) for g in (0, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, 1)}; k = min((g for g in a if g), key=lambda g: a[g].mean())
        out["shapes"].append({"shape": sh, "spread": {str(g): spread_band(q)[0] for g, q in a.items()}, "best": k, "best_spread": list(spread_band(a[k])), "fifth_over_best": list(spread_ratio(a[.2], a[k]))})
    del y
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in range(324901, 324906):
        y, m = make_noise(s), wander(seed=s); b = run(0, y, m); a = {g: run(g, y, m) for g in (.1, .14, .16, .18, .2, .22, .25, .3)}
        out["remake"].append({"seed": s, "none": spread_band(b)[0], "share18": spread_band(a[.18])[0], "none_over_18": spread_ratio(b, a[.18])[0], "best_counted": min(a, key=lambda g: a[g].mean())})
    with open(RES / "a3250_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(DATA / "rule_by_share.csv", [{"share": float(g), **{f"move_{d:g}": spread_by_rule(g, d) for d in MOVES}} for g in GRID])

    # ---- 図1：直す割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); bs = out["by_share"]
    ax.plot(100 * GRID[2:], [spread_by_rule(g, .2) for g in GRID[2:]], color=GRAY, lw=2, label="式（500個）", zorder=1)
    p = [o for o in bs if o["share"] < 1]; ax.plot([100 * o["share"] for o in p], [o["spread"] for o in p], "o", color=BLUE, ms=8, label="毎回、一部を直す（数えた値）")
    ax.plot([100], [bs[-1]["spread"]], "o", color=ORANGE, ms=9, label="毎回、全部を直す（数えた値）")
    for g, dx, dy, ha in ((.05, 2, .01, "left"), (.18, 0, -.045, "center"), (.5, 0, -.04, "center"), (1, 0, -.045, "center")):
        o = next(o for o in bs if o["share"] == g); ax.text(100 * g + dx, o["spread"] + dy, lab(o["spread"]), ha=ha, fontsize=9.5)
    ax.text(50, 1.47, f"直さないと {lab(out['none']['spread'][0])}（図の外の上）", color=BROWN, ha="center", fontsize=10)
    ax.set_xlim(0, 105); ax.set_ylim(1, 1.52); ax.set_xlabel("毎回直す割合（測った外れの何%か）"); ax.set_ylabel("散らばり（1個ごとのばらつきの何倍か）", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(.2, .86)); ax.set_title("1個ごとに0.2ずつ動く機械：18%あたりが底で、その前後は平ら", fontsize=12.5)
    save(fig, "a3250_by_share.png", SRC + "。500個×10,000回。縦軸は1から")

    # ---- 図2：動きの大きさ ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.6)); d = np.geomspace(.015, 2.3, 120); bm = out["by_move"]
    ax[0].plot(d, [100 * best_share(q) for q in d], color=GRAY, lw=2, label="式（長く続けたとき）")
    ax[0].plot(MOVES, [100 * o["best_long_rule"] for o in bm], "o", color=GRAY, ms=6)
    for o in bm:
        ax[0].text(o["move"] * .93, 100 * o["best_long_rule"] + 2.5, f"{round_half_up(100 * o['best_long_rule'], 2):g}%", ha="right", fontsize=9)
    ax[0].set_ylim(0, 95); ax[0].set_ylabel("散らばりがいちばん小さい割合（%）"); ax[0].set_title("いちばん良い割合は、動きで変わる", fontsize=12); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[1].plot(d, [spread_by_rule(.2, q) / spread_by_rule(0, q) for q in d], color=GRAY, lw=2, zorder=1, label="式（500個）")
    ax[1].plot(MOVES, [o["fifth_over_none"] for o in bm], "o", color=BLUE, ms=8, label="毎回、2割を直す（数えた値）")
    for o in bm:
        ax[1].text(o["move"] * 1.08, o["fifth_over_none"] + .025, lab(o["fifth_over_none"], 3), fontsize=9)
    ax[1].axhline(1, color=INK, ls=":", lw=1); ax[1].text(2.4, 1.01, "直さないときと同じ", fontsize=9, ha="right", va="bottom")
    ax[1].set_ylim(0, 1.3); ax[1].set_ylabel("散らばり（直さないときの何倍か）"); ax[1].set_title("2割直すとき：動きが0.02なら逆に増える", fontsize=12); ax[1].legend(frameon=False, fontsize=9.5, loc="lower left")
    for a in ax:
        a.set_xscale("log"); a.set_xticks(MOVES); a.set_xticklabels([f"{q:g}" for q in MOVES]); a.minorticks_off(); a.set_xlabel("機械が1個ごとに動く大きさ")
    ax[0].set_xlim(.009, 2.6); fig.tight_layout(); save(fig, "a3250_by_move.png", SRC + "。500個×10,000回。横軸は等しい倍ごと")

    # ---- 図3：作る個数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); n = [30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000]
    ax.plot(n, [spread_by_rule(0, .2, k) / spread_by_rule(.18, .2, k) for k in n], color=GRAY, lw=2, label="式", zorder=1)
    ax.errorbar([o["items"] for o in out["by_items_counted"]], [o["none_over_18"][0] for o in out["by_items_counted"]],
                np.array([[o["none_over_18"][0] - o["none_over_18"][1], o["none_over_18"][2] - o["none_over_18"][0]] for o in out["by_items_counted"]]).T, fmt="o", mfc="white", color=INK, ms=7, lw=1, capsize=3, label="数えた値")
    for o in out["by_items_counted"]:
        ax.text(o["items"] + 30, o["none_over_18"][0] - .22, f"{o['items']}個で {lab(o['none_over_18'][0])}", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_ylim(0, 6.2); ax.set_xlim(0, 2080); ax.set_xlabel("作った個数"); ax.set_ylabel("直さない散らばり÷18%直す散らばり", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("「何分の1か」は、作る個数で変わる", fontsize=12.5)
    save(fig, "a3250_by_items.png", SRC + "。1個ごとの動き0.2、10,000回")


if __name__ == "__main__":
    main()
