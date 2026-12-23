"""3408 合わせる強さを1から2に倍にすると、そろい具合が落ち着く値の9割に届くまでの時間は半分になるのか、何分の1になるのか？（点滅のそろい）

強さ1と2でそろうまでの時間を同じ回で比べ、倍にする前の強さ・見える相手・ばらつき・個数・割合の線を変えて確かめる。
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


CURVE = (.2, .4, .6, .8, .9, 1., 1.2, 1.5, 1.6, 2., 3., 4., 8.)
PAIRS = ((.2, .4), (.4, .8), (.6, 1.2), (.8, 1.6), (1., 2.), (1.5, 3.), (2., 4.), (4., 8.))


def times(level, share=.9):
    """そろうまでの時間：落ち着いた値（後ろ30秒の平均）の share 倍に初めて届いた時刻［回］"""
    t = reach(level, share); assert not np.isnan(t).any(); return t


def both(t, u):
    """強さを倍にする前の時間 t と、した後の時間 u から、平均と「前は後の何倍か」・「後は前の何倍か」"""
    a, b, r, q = mean_band(t), mean_band(u), ratio_band(t, u), ratio_band(u, t)
    return {"sec_before": a[0], "before_low": a[1], "before_high": a[2], "sec_after": b[0], "after_low": b[1], "after_high": b[2], "before_over_after": r[0], "ratio_low": r[1], "ratio_high": r[2],
            "after_over_before": q[0], "after_over_low": q[1], "after_over_high": q[2]}


def main():
    out = {"field_check": checked()}; z, a = make_field(); f = lambda k, zz=z, aa=a, s=SPREAD, **kw: shine(s * zz, aa, k, **kw)["level"]
    x1, x2 = f(1.), f(2.); t = {1.: times(x1), 2.: times(x2)}; lv = {1.: settled(x1), 2.: settled(x2)}
    out["main"] = both(t[1.], t[2.]); out["settled"] = {str(k): mean_band(lv[k]) for k in (1., 2.)}; out["line_90"] = {str(k): float(.9 * lv[k].mean()) for k in (1., 2.)}
    out["one_show"] = {str(k): {"median": float(q_inv(t[k], .5)), "p10": float(q_inv(t[k], .1)), "p90": float(q_inv(t[k], .9)), "after_30sec_pct": float(100 * (t[k] > 30).mean()), "sd": float(t[k].std(ddof=1))} for k in (1., 2.)}
    out["median_ratio"] = boot_band(lambda p, q: q_inv(p, .5) / q_inv(q, .5), t[1.], t[2.]); out["runs_shorter_than_half_pct"] = float(100 * (t[2.] < t[1.] / 2).mean()); out["runs_longer_pct"] = float(100 * (t[2.] > t[1.]).mean())
    # ---- 強さを替える ----
    for k in CURVE:
        if k not in t:
            x = f(k); t[k], lv[k] = times(x), settled(x)
    rows = []
    for k in CURVE:
        m, v = mean_band(t[k]), mean_band(lv[k]); rows.append({"strength": k, "sec": m[0], "low": m[1], "high": m[2], "median": float(q_inv(t[k], .5)), "level": v[0], "level_low": v[1], "level_high": v[2]})
    out["by_strength"] = rows; pairs = [{"from": p, "to": q} | both(t[p], t[q]) for p, q in PAIRS]; out["pairs"] = pairs
    # ---- 置き方を替える（どれも強さ1→2） ----
    big = make_field(FIELD_SEED, 400); sets = [{"setting": "主な場"} | out["main"]]
    for share, s in ((.8, "8割"), (.5, "5割")):
        sets.append({"setting": f"落ち着いた値の{s}に届くまで"} | both(times(x1, share), times(x2, share)))
    del x1, x2
    todo = [("ばらつき0.3", z, a, dict(s=.3))] + [(f"{n}個", *(v[:n] for v in (big if n == 400 else (z, a))), {}) for n in (50, 400)] + [(nm, *make_field(shape=s), {}) for nm, s in SHAPES] + [("120秒", z, a, dict(seconds=120)), ("格子（縦横の4つ）", z, a, dict(see="grid")), ("速さが全部同じ", 0 * z, a, {})]
    for nm, zz, aa, kw in todo:
        sets.append({"setting": nm} | both(*(times(f(k, zz, aa, **kw)) for k in (1., 2.))))
    out["settings"] = sets
    out["grid_level"] = {str(k): mean_band(settled(f(k, see="grid"))) for k in (1., 2.)}
    # ---- どちらも同じ0.6に届く時刻 ----
    p, q = (first_cross(f(k), np.full(RUNS, .6)) for k in (1., 2.)); ok = ~np.isnan(p) & ~np.isnan(q)
    out["same_line_0.6"] = both(p[ok], q[ok]) | {"not_reached_1_pct": float(100 * np.isnan(p).mean()), "not_reached_2_pct": float(100 * np.isnan(q).mean())}
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        zz, aa = make_field(s); remake.append({"seed": s} | both(*(times(f(k, zz, aa)) for k in (1., 2.))))
    out["remake"] = remake; out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in ("sec_before", "sec_after", "before_over_after", "after_over_before")}
    json.dump(out, open(RES / "a3408_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_strength.csv", rows); write_csv(RES / "pairs.csv", pairs); write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "sec_1": float(t[1.][i]), "sec_2": float(t[2.][i]), "level_1": float(lv[1.][i]), "level_2": float(lv[2.][i])} for i in range(RUNS)])

    # ---- 図1：回ごとの時間 ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, sharey=True); b = np.arange(0, 61, 1)
    for ax, k in zip(axes, (1., 2.)):
        ax.hist(t[k], b, color=BLUE, label=f"強さ{k:g}（落ち着いた値の平均 {two(lv[k].mean(), 4)}）"); ax.axvline(t[k].mean(), color=INK, ls=":", lw=1.5); ax.text(t[k].mean() + .6, 395, f"平均 {two(t[k].mean())}秒", fontsize=10.5); ax.set_ylabel("回の数（1,000回のうち）", fontsize=9.5); ax.legend(fontsize=10, frameon=False, loc="upper right"); ax.set_ylim(0, 480)
    axes[1].set_xlim(0, 60); axes[1].set_xlabel("そろうまでの時間（秒、1秒きざみ）"); axes[0].set_title("強さを1から2に倍にすると、そろうまでの時間は半分より短くなる", fontsize=12); fig.tight_layout()
    save(fig, "a3408_by_run.png", SRC + "。100個、全部が見える。その回の落ち着いた値の9割に初めて届いた時刻")

    # ---- 図2：倍にする前の強さごと ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(len(pairs)); y = [r["before_over_after"] for r in pairs]
    ax.bar(x, y, .6, color="white", edgecolor=INK, lw=1.2, label="倍にする前の時間÷倍にした後の時間"); ax.errorbar(x, y, yerr=err(pairs, "before_over_after", "ratio_low", "ratio_high"), fmt="none", ecolor=INK, lw=1, capsize=3)
    for i, r in enumerate(pairs):
        ax.text(i, r["ratio_high"] + .07, two(y[i]) + "倍", ha="center", fontsize=10, fontweight="bold" if r["from"] == 1 else None)
    ax.axhline(2, color=GRAY, ls="--", lw=2, label="式（速さが全部同じ灯り。時間はちょうど半分）"); ax.axhline(1, color=INK, ls=":", lw=1.3, label="1倍（これより下は、倍にすると長くなる）")
    ax.set_xticks(x); ax.set_xticklabels([f"{r['from']:g}→{r['to']:g}" for r in pairs]); ax.set_ylim(0, 4.9); ax.set_xlabel("合わせる強さの上げ方（どれも倍。太字が主な上げ方）"); ax.set_ylabel("前の時間は後の時間の何倍か"); ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax.set_title("弱い所から倍にすると長くなり、強い所からなら半分に近い", fontsize=12)
    save(fig, "a3408_pairs.png", SRC + "。100個、全部が見える。1,000回の平均どうしの比。縦の細い線は95%の幅")

    # ---- 図3：全部が見える場と格子 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = next(s for s in sets if s["setting"].startswith("格子")); m = out["main"]
    for i, (r, c, lb) in enumerate(((m, BLUE, "全部が見える"), (g, GREEN, "縦横の4つが見える格子"))):
        v = [r["sec_before"], r["sec_after"]]; ax.bar([3 * i, 3 * i + 1], v, .7, color=c, label=lb); ax.errorbar([3 * i, 3 * i + 1], v, yerr=[[v[0] - r["before_low"], v[1] - r["after_low"]], [r["before_high"] - v[0], r["after_high"] - v[1]]], fmt="none", ecolor=INK, lw=1, capsize=3)
        for j, h in enumerate((r["before_high"], r["after_high"])):
            ax.text(3 * i + j, h + .3, two(v[j]) + "秒", ha="center", fontsize=10.5)
    ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(["強さ1", "強さ2"] * 2); ax.set_ylim(0, 19.5); ax.set_ylabel("そろうまでの時間（秒）"); ax.legend(fontsize=10, frameon=False, loc="upper left"); ax.set_title("格子では、同じ1→2で逆に長くなる", fontsize=12)
    save(fig, "a3408_grid.png", SRC + "。100個。1,000回の平均。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
