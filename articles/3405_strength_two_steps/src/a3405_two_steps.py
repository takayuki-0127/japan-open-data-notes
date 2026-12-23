"""3405 全部の灯りが見える100個で、合わせる強さを0.2から0.6、1.0へ同じ幅で上げると、そろい具合の増え方は1回目と2回目で何倍違うのか？（点滅のそろい）

3つの強さのそろい具合と2回の増え方の比を数え、上げ始める強さ・速さのばらつき・灯りの数・速さの形を変えて確かめる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3405）"
REMAKE = tuple(340501 + i for i in range(5))
SHAPES = (("均しい", "flat"), ("散らばりの大きい灯りがまざる", "tails"), ("速い組と遅い組が半分ずつ", "camps"))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def err(rows, mid, low, high):
    return [[r[mid] - r[low] for r in rows], [r[high] - r[mid] for r in rows]]


MAIN = (.2, .6, 1.)
CURVE = (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.4, 1.6, 1.8, 2., 3.)


def level(strength, field, spread=SPREAD, **kw):
    """回ごとのそろい具合"""
    return settled(shine(spread * field[0], field[1], strength, **kw)["level"])


def rises(v):
    """3つの強さのそろい具合 v から、2回の増え方と、2回目÷1回目（回を選び直した幅つき）"""
    a, b = mean_band(v[1] - v[0]), mean_band(v[2] - v[1])
    q = boot_band(lambda x, y, z: (z.mean() - y.mean()) / (y.mean() - x.mean()), *v)
    return {"level1": float(v[0].mean()), "level2": float(v[1].mean()), "level3": float(v[2].mean()), "rise1": a[0], "rise1_low": a[1], "rise1_high": a[2],
            "rise2": b[0], "rise2_low": b[1], "rise2_high": b[2], "ratio": q[0], "ratio_low": q[1], "ratio_high": q[2]}


def main():
    out = {"field_check": checked()}; field = make_field()
    v = {k: level(k, field) for k in CURVE}
    out["main"] = rises([v[k] for k in MAIN])
    out["main_levels"] = {str(k): mean_band(v[k]) for k in MAIN}
    out["one_show"] = {str(k): {"sd": float(v[k].std(ddof=1)), "p5": float(q_inv(v[k], .05)), "p95": float(q_inv(v[k], .95))} for k in MAIN}
    out["second_rise_larger_runs_pct"] = float(100 * ((v[1.] - v[.6]) > (v[.6] - v[.2])).mean())
    out["turning_point"] = {str(s): turning_point(s) for s in (.3, .5, .7)}
    curve = []
    for k in CURVE:
        m = mean_band(v[k]); curve.append({"strength": k, "level": m[0], "low": m[1], "high": m[2], "sd": float(v[k].std(ddof=1)), "rule": level_by_rule(k)})
    out["curve"] = curve
    # ---- 上げ始める強さをずらす（幅はどれも0.4） ----
    start = []
    for s in (0., .2, .4, .6, .8, 1.):
        ks = [round(s + .4 * i, 1) for i in range(3)]; start.append({"from": ks[0], "to1": ks[1], "to2": ks[2]} | rises([v[k] for k in ks]))
    out["start"] = start
    # ---- 0.2→0.6→1.0 のまま、置き方を変える ----
    big = make_field(FIELD_SEED, 400); sets = [{"setting": "主な場"} | out["main"]]
    for nm, f, kw in ([("ばらつき0.3", field, dict(spread=.3)), ("ばらつき0.7", field, dict(spread=.7))] + [(f"{n}個", tuple(x[:n] for x in (big if n == 400 else field)), {}) for n in (20, 50, 400)]
                      + [(nm, make_field(shape=s), {}) for nm, s in SHAPES] + [("120秒", field, dict(seconds=120))]):
        sets.append({"setting": nm} | rises([level(k, f, **kw) for k in MAIN]))
    out["settings"] = sets
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        f = make_field(s); remake.append({"seed": s} | rises([level(k, f) for k in MAIN]))
    out["remake"] = remake
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in ("level1", "level2", "level3", "rise1", "rise2", "ratio")}
    json.dump(out, open(RES / "a3405_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_strength.csv", curve); write_csv(RES / "by_start.csv", start); write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1} | {f"level_{k}": float(v[k][i]) for k in MAIN} for i in range(RUNS)])

    # ---- 図1：強さとそろい具合 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); g = np.linspace(0, 2, 401)
    ax.plot(g, [level_by_rule(k) for k in g], color=GRAY, ls="--", lw=2, label="式（灯りがとても多く、長くたったとき）")
    c = [r for r in curve if r["strength"] <= 2]; x = [r["strength"] for r in c]
    ax.plot(x, [r["level"] for r in c], color=BLUE, marker="o", ms=4, lw=1.6, label="数えた値（100個、全部が見える）")
    ax.errorbar(x, [r["level"] for r in c], yerr=err(c, "level", "low", "high"), fmt="none", ecolor=INK, lw=1, capsize=2)
    m = [out["main_levels"][str(k)][0] for k in MAIN]
    for k, y in zip(MAIN, m):
        ax.plot(k, y, "o", color=BLUE, ms=10)
    for k, y, dx, ha in ((.2, m[0], 0, "center"), (.6, m[1], -.03, "right"), (1., m[2], -.05, "right")):
        ax.text(k + dx, y + .035, two(y, 4), ha=ha, fontsize=10)
    for k0, k1, y0, y1, tx in ((.2, .6, m[0], m[1], "1回目"), (.6, 1., m[1], m[2], "2回目")):
        ax.plot([k0, k1 + .0], [y0, y0], color=INK, lw=.8, ls=":"); ax.annotate("", (k1, y1), (k1, y0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
        ax.text(*((k1 - .03, y0 - .06) if k1 == .6 else (k1 + .04, y0 + (y1 - y0) * .35 - .035)), f"{tx} +{two(y1 - y0, 4)}", fontsize=10, ha="right" if k1 == .6 else "left")
    ax.set_xlim(-.03, 2.05); ax.set_ylim(0, 1.05); ax.set_xticks(np.arange(0, 2.1, .2)); ax.set_xlabel("合わせる強さ"); ax.set_ylabel("そろい具合"); ax.legend(fontsize=9.5, frameon=False, loc="lower right")
    ax.set_title("同じ0.4ずつでも、0.6→1.0の方が大きく増える（0.2から上げ始めたとき）", fontsize=12)
    save(fig, "a3405_by_strength.png", SRC + "。1,000回の平均、30〜60秒。縦の細い線は95%の幅")

    # ---- 図2：上げ始める強さと、2回の増え方 ----
    fig, axes = plt.subplots(1, 6, figsize=(11.5, 4.1), sharey=True)
    for ax, r in zip(axes, start):
        y = [r["rise1"], r["rise2"]]; ax.bar([0, 1], y, .62, color="white", edgecolor=INK, lw=1.2, label="そろい具合の増え方")
        ax.errorbar([0, 1], y, yerr=[[y[0] - r["rise1_low"], y[1] - r["rise2_low"]], [r["rise1_high"] - y[0], r["rise2_high"] - y[1]]], fmt="none", ecolor=INK, lw=1, capsize=3)
        for i in (0, 1):
            ax.text(i, y[i] + .018, two(y[i], 3), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"{r['from']:.1f}→{r['to1']:.1f}", f"{r['to1']:.1f}→{r['to2']:.1f}"], fontsize=8.8); ax.set_ylim(0, .62)
        ax.set_title(f"2回目は1回目の\n{two(r['ratio'])}倍", fontsize=10.5, fontweight="bold" if r["from"] == .2 else None)
    axes[0].set_ylabel("そろい具合の増え方"); fig.supxlabel("合わせる強さの上げ方（どれも0.4ずつ。太字が主な上げ方）", fontsize=10.5)
    fig.suptitle("上げ始めるのが0.6以上だと、2回目の方が小さくなる", fontsize=12.5); fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9, frameon=False, loc="lower right", bbox_to_anchor=(1, 0))
    save(fig, "a3405_by_start.png", SRC + "。100個、全部が見える。1,000回の平均。縦の細い線は95%の幅。縦の軸は0.62まで")

    # ---- 図3：置き方ごとの倍 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); y = np.arange(len(sets))[::-1]; r = [s["ratio"] for s in sets]
    ax.barh(y, r, .62, color="white", edgecolor=INK, lw=1.2, label="2回目の増え方÷1回目の増え方"); ax.errorbar(r, y, xerr=err(sets, "ratio", "ratio_low", "ratio_high"), fmt="none", ecolor=INK, lw=1, capsize=3)
    for a, s in zip(y, sets):
        ax.text(max(s["ratio_high"] + .15, 1.15), a, two(s["ratio"]) + "倍", va="center", fontsize=10, fontweight="bold" if s["setting"] == "主な場" else None)
    ax.axvline(1, color=INK, ls=":", lw=1.3, label="1倍（1回目と2回目が同じ）"); ax.set_yticks(y); ax.set_yticklabels([("速さの形：" if s["setting"] in dict(SHAPES) else "") + s["setting"] for s in sets]); ax.set_xlim(0, 14); ax.set_xlabel("2回目の増え方は1回目の何倍か")
    ax.legend(fontsize=9.5, frameon=False, loc="lower right", bbox_to_anchor=(1, .03)); ax.set_title("同じ0.2→0.6→1.0でも、倍はばらつきと個数で動く", fontsize=12)
    save(fig, "a3405_by_setting.png", SRC + "。主な場は100個・速さのばらつき0.5・60秒。横の細い線は95%の幅")


if __name__ == "__main__":
    main()
