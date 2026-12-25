"""3653 広い芝生を同じ時間で探すとき、4mおきの列をゆっくり歩くのと、2mおきの列を2倍の速さで歩くのとで、見つかる割合はどちらが何ポイント高いのか？（なくし物の探し方）

40m角の芝生のどこかに物が1つある。列から d m 離れた物に、ゆっくり歩くと 0.9×exp(−d²÷2) で気づく。
2倍の速さでは、見落とす割合がゆっくりのときの平方根になる（見る時間が半分になる分どおり）。
見落とす割合の決まりを変えると、どちらが高いかが入れかわる所を探す。共通の場の部屋は使わない。
"""
import json
from common import *

ART = 3653
SRC = "出典：作成者が置いた架空の芝生（乱数の種 3653）"
FIELD_M, TOP, WIDE = 40., .9, 1.                # 芝生の一辺（m）、真下で気づく割合、離れて見えにくくなる幅（m）
REMAKE = [101, 102, 103, 104, 105]
GRID = (np.arange(40000) + .5) / 1000          # 計算の値を出すときの、1mmごとの位置


def m(x):
    """秒の列を分にして、平均と幅"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(x):
    x = np.asarray(x) / 60
    return {"median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def show(ax, x, band, color, **kw):
    """値の点と幅の線"""
    b = np.array(band); ax.errorbar(x, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], color=color, ecolor=INK, elinewidth=1, capsize=3, **kw)


def miss(y, gap, power, wide=WIDE, top=TOP):
    """列に直角の向きの位置 y（m）にある物を、gap m おきの全部の列で見落とす割合。power はゆっくりのときの見落とす割合に付ける指数"""
    x = np.arange(gap / 2, FIELD_M, gap); q = top * np.exp(-(y[:, None] - x) ** 2 / (2 * wide ** 2))
    return ((1 - q) ** power).prod(1)


def compare(y, u, power=.5, **kw):
    a, b = u >= miss(y, 4, 1, **kw), u >= miss(y, 2, power, **kw)
    ea, eb = (float(100 * (1 - miss(GRID, g, w, **kw).mean())) for g, w in ((4, 1), (2, power)))
    mid = GRID[16000:24000]                    # 端の影響がほとんどない、まん中の8m分
    return {"slow4": pc(a), "fast2": pc(b), "fast_minus_slow": pc(b.astype(int) - a), "calc_slow4": ea, "calc_fast2": eb, "calc_diff": eb - ea,
            "calc_diff_middle_8m": float(100 * (miss(mid, 4, 1, **kw).mean() - miss(mid, 2, power, **kw).mean()))}


def turning(**kw):
    """2つが同じになる指数と、そのとき速く歩いて真下の物に気づく割合（計算の値）"""
    base = miss(GRID, 4, 1, **kw).mean(); lo, hi = .001, .6
    if miss(GRID, 2, hi, **kw).mean() > base:
        return None
    for _ in range(50):
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if miss(GRID, 2, mid, **kw).mean() < base else (mid, hi)
    top = kw.get("top", TOP); return {"power": hi, "under_foot_fast_pct": 100 * (1 - (1 - top) ** hi), "under_foot_slow_pct": 100 * top, "under_foot_fast_half_time_pct": 100 * (1 - (1 - top) ** .5)}


def by_line(rng, y, gap, power):
    """別の作り：列を1本ずつ歩き、列ごとに気づくかどうかを引く"""
    found = np.zeros(len(y), bool)
    for x in np.arange(gap / 2, FIELD_M, gap):
        found |= rng.random(len(y)) >= (1 - TOP * np.exp(-(y - x) ** 2 / (2 * WIDE ** 2))) ** power
    return found


def main():
    r = np.random.default_rng([ART, 0]); y = r.random(RUNS) * FIELD_M; u = r.random(RUNS)
    out = {"field_check": field_result(), "main": compare(y, u)}
    out["power"] = {str(e): compare(y, u, e) for e in (.6, .5, .45, .4, .35, .3, .25, .2, .1)}
    for e in out["power"]:
        out["power"][e]["under_foot_fast_pct"] = float(100 * (1 - (1 - TOP) ** float(e)))
    out["wide"] = {str(w): compare(y, u, wide=w) for w in (.5, .75, 1., 1.5, 2., 3.)}
    out["top"] = {str(t): compare(y, u, top=t) for t in (.5, .7, .9, .99)}
    out["turning"] = {"main": turning(), **{f"wide{w}": turning(wide=w) for w in (.5, .75, 1.5, 2.)}, **{f"top{t}": turning(top=t) for t in (.5, .7, .99)}}
    off = np.abs(y - 2 - 4 * np.floor(y / 4)); a, b = u >= miss(y, 4, 1), u >= miss(y, 2, .5)
    out["distance"] = [{"from": lo, "to": hi, "items": int(s.sum()), "slow4": pc(a[s]), "fast2": pc(b[s])}
                       for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2)) for s in [(off >= lo) & (off < hi + (hi == 2))]]
    out["same_time"] = {str(g): {"found": pc(u >= miss(y, g, w)), "calc": float(100 * (1 - miss(GRID, g, w).mean())), "lines": int(FIELD_M / g)} for g, w in ((8, 2), (4, 1), (2, .5), (1, .25))}
    out["remake"] = {}
    for i in REMAKE:
        q = np.random.default_rng([ART, i, 0]); y2 = q.random(RUNS) * FIELD_M; out["remake"][str(i)] = compare(y2, q.random(RUNS))
    q = np.random.default_rng([ART, 1]); out["by_line"] = {"slow4": pc(by_line(q, y, 4, 1)), "fast2": pc(by_line(q, y, 2, .5))}
    write_json(out)

    flat = lambda d: [*d["slow4"], *d["fast2"], *d["fast_minus_slow"], d["calc_slow4"], d["calc_fast2"], d["calc_diff"]]
    H = ["slow4", "slow4_low", "slow4_high", "fast2", "fast2_low", "fast2_high", "diff", "diff_low", "diff_high", "calc_slow4", "calc_fast2", "calc_diff"]
    write_csv(RES / "settings.csv", ["changed", "value"] + H, [[n, k] + flat(d) for n in ("power", "wide", "top", "remake") for k, d in out[n].items()])
    place = np.arange(0, 8.0001, .05); c4, c2 = 100 * (1 - miss(place + 16, 4, 1)), 100 * (1 - miss(place + 16, 2, .5))
    write_csv(DATA / "by_place.csv", ["place_m", "slow4_pct", "fast2_pct"], [[float(p), float(s), float(f)] for p, s, f in zip(place, c4, c2)])
    pw = np.arange(.1, .6001, .01); cal = [float(100 * (miss(GRID, 4, 1).mean() - miss(GRID, 2, e).mean())) for e in pw]
    write_csv(DATA / "by_extra_miss.csv", ["power", "under_foot_fast_pct", "calc_diff"], [[float(e), float(100 * (1 - .1 ** e)), c] for e, c in zip(pw, cal)])

    # ---- 図1：場所ごとの見つかる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(place, c4, color=BLUE, lw=2, label="ゆっくり・4mおき"); ax.plot(place, c2, color=ORANGE, lw=2, label="2倍の速さ・2mおき")
    ax.plot([2, 6], [3, 3], "^", color=BLUE, ms=9, label="4mおきの列の場所"); ax.plot([1, 3, 5, 7], [3] * 4, "^", color=ORANGE, ms=9, label="2mおきの列の場所")
    ax.set_xlim(0, 8); ax.set_ylim(0, 100); ax.set_xlabel("芝生のまん中の8m分の場所（列と直角の向き、m）"); ax.set_ylabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16)); ax.set_title("4mおきでは、列の間に見つかりにくい所が残る")
    save(fig, "a3653_by_place.png", SRC + "。線は計算の値", y=-.14)

    # ---- 図2：速く歩いて余計に見落とすとき ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); T = out["turning"]["main"]
    ax.axhline(0, color=GRAY, lw=1); ax.plot(100 * (1 - .1 ** pw), cal, ":", color=INK, lw=1.6, label="計算の値")
    P = [out["power"][k] for k in ("0.6", "0.45", "0.4", "0.35", "0.3", "0.25", "0.2", "0.1")]
    show(ax, [p["under_foot_fast_pct"] for p in P], [p["fast_minus_slow"] for p in P], GRAY, fmt="o", ms=6, label="速さで落ちる分を変えた場（20,000回）")
    show(ax, [out["power"]["0.5"]["under_foot_fast_pct"]], [out["main"]["fast_minus_slow"]], ORANGE, fmt="o", ms=9, label="主な場（見る時間が半分になる分どおり）")
    ax.axvline(T["under_foot_fast_pct"], color=INK, lw=.8, ls="--"); ax.text(T["under_foot_fast_pct"] - .8, 13, f"入れかわる所\n約{T['under_foot_fast_pct']:.0f}%", ha="right", va="center", fontsize=9.5)
    ax.set_xlabel("2倍の速さで歩くとき、真下の物に気づく割合（%。ゆっくりなら90%）"); ax.set_ylabel("見つかる割合の差（ポイント）\n速い2mおき − ゆっくり4mおき", linespacing=1.6)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.46, -.15)); ax.set_title("速く歩いて見落としが増えすぎると、ゆっくり4mおきが勝つ")
    save(fig, "a3653_turning_point.png", SRC + "。黒い縦の短い線は幅", y=-.08)

    # ---- 図3：同じ時間で列の間隔を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); S = out["same_time"]
    b = np.array([S[g]["found"] for g in ("8", "4", "2", "1")]); axes[0].bar(range(4), b[:, 0], color=[GRAY, BLUE, ORANGE, GRAY], width=.6, yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], ecolor=INK, capsize=3)
    for i, v in enumerate(b): axes[0].text(i, v[2] + 1, f"{round_half_up(v[0], 1)}%", ha="center", fontsize=10)
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(["8mおき\n半分の速さ", "4mおき\nゆっくり", "2mおき\n2倍の速さ", "1mおき\n4倍の速さ"], fontsize=9.5); axes[0].set_ylim(0, 80); axes[0].set_ylabel("見つかる割合（%）"); axes[0].set_title("同じ時間で、列の間隔を変える", fontsize=12)
    W = out["wide"]; ws = [float(k) for k in W]; show(axes[1], ws, [d["fast_minus_slow"] for d in W.values()], GRAY, fmt="o", ms=6, label="見える広さを変えた場")
    show(axes[1], [1.], [out["main"]["fast_minus_slow"]], ORANGE, fmt="o", ms=9, label="主な場"); axes[1].plot(ws, [d["calc_diff"] for d in W.values()], ":", color=INK, lw=1.6, label="計算の値"); axes[1].axhline(0, color=GRAY, lw=1)
    axes[1].set_xlabel("離れても見える広さ（主な場を1とした倍）"); axes[1].set_ylabel("差（ポイント）速い2mおき − ゆっくり4mおき", fontsize=9.5); axes[1].set_ylim(-1, 13); axes[1].legend(frameon=False, fontsize=9); axes[1].set_title("遠くまで見えると、差は消える", fontsize=12)
    fig.tight_layout(w_pad=3); save(fig, "a3653_gap_and_sight.png", SRC + "。黒い縦の線は幅")


if __name__ == "__main__":
    main()
