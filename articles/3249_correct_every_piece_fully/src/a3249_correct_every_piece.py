"""3249 ずれのない機械で、1個ごとに外れを全部直すと、出来上がりの散らばりは何倍になるのか？（設定の直しすぎ）

共通の場（場の種3249）の500個・10,000回を使う。直す割合を変えて散らばりを数え、式の値と並べる。
隣どうしの品のばらつきが似ているとき・機械が動くときに、答えの向きがどう変わるかも数える。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, still, wander, make, square, spread_band, spread_ratio, mean_band, settled_spread, spread_by_rule,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED, RES, DATA, save, plt, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3249。乱数の種 3249）"
SHARES = (.05, .1, .2, .5, .8, 1, 1.5)
LIKES = (-.3, 0, .2, .3, .4, .5, .6, .8)


def similar(r, seed=FIELD_SEED):
    """隣の個との相関が r のばらつき［個×回］。標準偏差は1のまま。もとの乱数は主な場と同じ"""
    z = make_noise(seed)
    if r:
        for t in range(1, len(z)):
            z[t] = r * z[t - 1] + np.sqrt(1 - r * r) * z[t]
    return z


def similar_rule(g, r):
    """隣の個との相関が r のとき、毎回 g だけ直して長く続けた散らばり（直さないときの何倍か）"""
    a = 1 - g
    return float(np.sqrt(1 + g / (2 - g) * (1 + a * r) / (1 - a * r) - 2 * g * r / (1 - a * r)))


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
    z, m = make_noise(), still(); R = make(z, m, 0); first_none = R["out"][:60, 0].copy(); base = square(R["out"])
    out["none_spread"] = list(spread_band(base)); rows = []
    # ---- 直す割合 ----
    for g in SHARES:
        R = make(z, m, g); a = square(R["out"]); o = {"share": g}; put(o, "spread", spread_band(a)); put(o, "times", spread_ratio(a, base))
        o["rule_500"], o["rule_long"] = spread_by_rule(g), settled_spread(g); o["runs_wider_pct"] = float(100 * (a > base).mean())
        if g == 1:
            first_all = R["out"][:60, 0].copy(); full = a
            out["dial_is_minus_last_noise"] = {"largest_gap": float(np.abs(R["dial"][1:] + z[:-1]).max())}
            t = np.sqrt(full / base); out["full_per_run_times"] = {"p10_50_90": [float(q) for q in np.quantile(t, (.1, .5, .9), method="inverted_cdf")]}
            out["by_items"] = [{"items": n, "rule": spread_by_rule(1, 0, n), "counted": list(spread_ratio(square(R["out"][:n]), square(z[:n])))} for n in (10, 50, 100, 500)]
        rows.append(o)
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows); del R
    # ---- 隣どうしが似る度合い ----
    rows = []
    for r in LIKES:
        y = similar(r); b = square(y); o = {"alike": r}
        for nm, g in (("full", 1), ("fifth", .2), ("half", .5)):
            put(o, nm + "_times", spread_ratio(square(make(y, m, g)["out"]), b)); o[nm + "_rule"] = similar_rule(g, r)
        rows.append(o)
    out["by_alike"] = rows; wcsv(DATA / "by_alike.csv", rows)
    out["alike_border_rule"] = [{"share": g, "border": 1 / (3 - g)} for g in SHARES if g <= 1]
    # ---- ばらつきの形、動く機械 ----
    out["shapes"] = []
    for sh in ("flat", "tails"):
        y = make_noise(shape=sh); b = square(y)
        out["shapes"].append({"shape": sh, "full": list(spread_ratio(square(make(y, m, 1)["out"]), b)), "fifth": list(spread_ratio(square(make(y, m, .2)["out"]), b))})
    out["moving"] = []
    for d in (.01, .05, .1, .2, .5, 1):
        w = wander(d); b = square(make(z, w, 0)["out"])
        out["moving"].append({"move": d, "full": list(spread_ratio(square(make(z, w, 1)["out"]), b)), "fifth": list(spread_ratio(square(make(z, w, .2)["out"]), b)),
                              "full_rule_500": spread_by_rule(1, d) / spread_by_rule(0, d)})
    del w, y
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in range(324901, 324906):
        y = make_noise(s); b = square(y); x = similar(.6, s)
        out["remake"].append({"seed": s, "full": spread_ratio(square(make(y, m, 1)["out"]), b)[0], "fifth": spread_ratio(square(make(y, m, .2)["out"]), b)[0],
                              "full_alike06": spread_ratio(square(make(x, m, 1)["out"]), square(x))[0]})
    with open(RES / "a3249_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(DATA / "first_60_pieces.csv", [{"piece": i + 1, "none": float(a), "full": float(b)} for i, (a, b) in enumerate(zip(first_none, first_all))])

    # ---- 図1：直す割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(1, 151) / 100
    ax.plot(100 * x, [settled_spread(g) for g in x], color=GRAY, lw=2, label="式（長く続けたとき）", zorder=1)
    ax.plot([0], [1], "o", color=BROWN, ms=9, label="直さない")
    for i, o in enumerate(out["by_share"]):
        c = ORANGE if o["share"] == 1 else BLUE
        ax.plot([100 * o["share"]], [o["times"]], "o", color=c, ms=9, label="毎回、全部を直す（数えた値）" if o["share"] == 1 else "毎回、一部かそれ以上を直す（数えた値）" if i == 0 else None)
        dx, dy, ha = (-1, .045, "center") if o["share"] < .2 else (3, -.05, "left")
        if o["share"] == .05: dy = -.075; dx = 1
        if o["share"] == .2: dx, dy = 1, .045
        ax.text(100 * o["share"] + dx, o["times"] + dy, lab(o["times"]), ha=ha, fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xlim(-4, 163); ax.set_ylim(.85, 2.12); ax.set_xlabel("毎回直す割合（測った外れの何%か）"); ax.set_ylabel("散らばり（直さないときの何倍か）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("ずれのない機械では、直す割合が大きいほど散らばる", fontsize=12.5)
    save(fig, "a3249_by_share.png", SRC + "。1個ごとのばらつきは互いに無関係、500個×10,000回")

    # ---- 図2：隣どうしが似る度合い ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.linspace(-.35, .85, 121); rr = out["by_alike"]
    for nm, g, c, mk, ls, lb in (("full", 1, ORANGE, "o", "-", "毎回、全部を直す"), ("fifth", .2, BLUE, "s", "--", "毎回、2割を直す")):
        ax.plot(x, [similar_rule(g, r) for r in x], color=GRAY, ls=ls, lw=1.8, zorder=1, label=f"式（{lb[3:]}）")
        ax.plot([o["alike"] for o in rr], [o[nm + "_times"] for o in rr], mk, color=c, ms=8, label=lb + "（数えた値）")
    for o in rr:
        if o["alike"] in (0, .5, .6):
            ax.text(o["alike"] + (-.015 if o["alike"] == .6 else .015), o["full_times"] + (-.035 if o["alike"] == .6 else .03), lab(o["full_times"]), fontsize=9.5, ha="right" if o["alike"] == .6 else "left")
    ax.axhline(1, color=INK, ls=":", lw=1); ax.text(-.36, .975, "直さないときと同じ", fontsize=9, va="top")
    ax.set_ylim(.55, 1.75); ax.set_xlabel("隣の個とのばらつきの相関（0なら無関係）"); ax.set_ylabel("散らばり（直さないときの何倍か）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("隣との相関が0.5を超えると、全部直しても直さないより散らばらない", fontsize=12.5)
    save(fig, "a3249_neighbors_alike.png", SRC + "。どれもずれのない機械、500個×10,000回")

    # ---- 図3：1回目の始めの60個 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, sharey=True)
    for ax, y, c, t in ((axes[0], first_none, BROWN, "直さない"), (axes[1], first_all, ORANGE, "毎回、全部を直す")):
        ax.plot(range(1, 61), y, "-o", color=c, ms=4, lw=1.1, label=t); ax.axhline(0, color=INK, ls=":", lw=1); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_ylabel("品の外れ")
    axes[0].set_ylim(-4.6, 4.9); axes[1].set_xlabel("何個目の品か"); axes[0].set_title("同じばらつきで作った、1回目の始めの60個", fontsize=12.5); fig.tight_layout()
    save(fig, "a3249_first_60.png", SRC + "。外れの単位は1個ごとのばらつきの標準偏差")


if __name__ == "__main__":
    main()
