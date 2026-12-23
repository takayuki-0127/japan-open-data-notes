"""3391 1人の出番の割合を20%から70%に上げると、入れかえで減らせる待つ回の割合は何%から何%に下がるのか？（撮影の順番）

共通の場（場の種3381）の作り方のまま、置く出番の割合だけを変える。どの割合でも同じ乱数で表を作る。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の出番の表（乱数の種 3381）"
REMAKES = (338101, 338102, 338103, 338104, 338105)


def g(*s): return np.random.default_rng(list(s))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def band(v): return list(mean_band(v))


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".")


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


WHISK = Line2D([], [], color=INK, lw=1.3, label="95%の幅")

RATES = (.2, .3, .35, .4, .5, .6, .7)


def cut(f, u): return list(boot_band(lambda a, b: 100 * (1 - b / a), f, u))


def one(X, u, people=PEOPLE):
    k = counts(X, people); f = random_wait(k).sum(0)
    return {"real_rate_pct": float(100 * k.mean() / SCENES), "random_formula": band(f), "swap": band(u), "cut_pct": cut(f, u), "cut_times": band(f - u)}, f


def main():
    out = checked(); out["by_rate"] = []; keep = {}
    for r in RATES:
        X = make_field(rate=r); u = base_orders(X)[1] if r == RATE else swap_search(X, g(3391, FIELD_SEED, int(r * 100)))[1]
        d, f = one(X, u); keep[r] = (f, u); out["by_rate"].append({"rate_pct": int(round(100 * r)), **d})
    a, b = keep[.2], keep[.7]; pa, pb = (100 * (1 - u / f) for f, u in (a, b)); i = g(1, 3391).integers(0, TABLES, (1000, TABLES))
    pct = lambda z, j: 100 * (1 - z[1][j].mean(-1) / z[0][j].mean(-1)); d = pct(a, i) - pct(b, i)
    out["main"] = {"rate20": cut(*a), "rate70": cut(*b), "drop_points": [float(100 * (1 - a[1].mean() / a[0].mean()) - 100 * (1 - b[1].mean() / b[0].mean())), float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                   "tables_not_down_pct": float(100 * (pb >= pa).mean()), "per_table_10_50_90": {"rate20": [float(q_inv(pa, q)) for q in (.1, .5, .9)], "rate70": [float(q_inv(pb, q)) for q in (.1, .5, .9)]}}
    out["left_differences"] = {"rate40_minus_35": band(keep[.4][1] - keep[.35][1]), "rate50_minus_40": band(keep[.5][1] - keep[.4][1]), "rate60_minus_50": band(keep[.6][1] - keep[.5][1]), "rate70_minus_35": band(keep[.7][1] - keep[.35][1]), "rate70_minus_20": band(keep[.7][1] - keep[.2][1])}
    out["settings"] = []
    for nm, kw in (("引きつぎ0", dict(carry=0)), ("4人", dict(people=4)), ("12人", dict(people=12))):
        for r in (.2, .35, .5, .7):
            p = kw.get("people", PEOPLE); X = make_field(rate=r, **kw); u = swap_search(X, g(3391, 5), starts=10)[1]; out["settings"].append({"setting": nm, "rate_pct": int(round(100 * r)), **one(X, u, p)[0]})
    re = []
    for sd in REMAKES:
        row = {"seed": sd}
        for r in (.2, .7):
            X = make_field(sd, rate=r); d, _ = one(X, swap_search(X, g(3391, sd, int(r * 100)))[1]); n = f"rate{int(round(100 * r))}"; row |= {n: d["cut_pct"][0], n + "_real": d["real_rate_pct"], n + "_left": d["swap"][0]}
        re.append(row)
    out["remake"] = {"rows": re, "range": {z: span([x[z] for x in re]) for z in re[0] if z != "seed"}}
    dump(out, "a3391_main.json")
    write(RES / "by_rate.csv", [{"rate_pct": x["rate_pct"], "real_rate_pct": x["real_rate_pct"], "random_formula": x["random_formula"][0], "swap": x["swap"][0], "cut_pct": x["cut_pct"][0], "low": x["cut_pct"][1], "high": x["cut_pct"][2], "cut_times": x["cut_times"][0]} for x in out["by_rate"]])
    write(RES / "settings.csv", [{"setting": x["setting"], "rate_pct": x["rate_pct"], "random_formula": x["random_formula"][0], "swap": x["swap"][0], "cut_pct": x["cut_pct"][0], "low": x["cut_pct"][1], "high": x["cut_pct"][2]} for x in out["settings"]])
    write(DATA / "waits_per_table.csv", [{"table": j + 1, "random_formula_20": float(a[0][j]), "swap_20": int(a[1][j]), "random_formula_70": float(b[0][j]), "swap_70": int(b[1][j])} for j in range(TABLES)])

    # 図1：減る割合と、残る待つ回
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6)); x = [r["rate_pct"] for r in out["by_rate"]]; ax = axes[0]
    for r in out["by_rate"]: ax.bar(r["rate_pct"], r["cut_pct"][0], color=BLUE, width=4); whisk(ax, r["rate_pct"], r["cut_pct"])
    for r in out["by_rate"]: ax.text(r["rate_pct"], r["cut_pct"][2] + 1.5, t(r["cut_pct"][0], 1), ha="center", fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("でたらめな順から減る割合（%）"); ax.set_title("減る割合は下がり続ける"); ax.legend(handles=[Patch(facecolor=BLUE, label="入れかえで決めた順"), WHISK], frameon=False, ncol=2, fontsize=9.5)
    ax = axes[1]; ax.plot(x, [r["random_formula"][0] for r in out["by_rate"]], ":^", color=ORANGE, label="でたらめな順（式）"); ax.plot(x, [r["swap"][0] for r in out["by_rate"]], "-o", color=BLUE, label="入れかえで決めた順")
    for r in out["by_rate"]: ax.text(r["rate_pct"], r["swap"][0] + 3, t(r["swap"][0], 1), ha="center", fontsize=9)
    ax.set_ylim(0, 90); ax.set_ylabel("待つ回の合計（回）"); ax.set_title("残る待つ回は、40〜50%あたりで山になる"); ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper center")
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x]); ax.set_xlabel("置いた出番の割合（%）")
    fig.tight_layout(); save(fig, "a3391_cut_and_left.png", SRC)

    # 図2：表ごと
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.4), sharex=True, sharey=True); bins = np.arange(0, 101, 2.5)
    for ax, v, r, mean in ((axes[0], pa, 20, out["main"]["rate20"][0]), (axes[1], pb, 70, out["main"]["rate70"][0])):
        ax.hist(v, bins=bins, color=BLUE, edgecolor="white", lw=.6); ax.axvline(mean, color=INK, lw=1.4, label=f"平均どうしで出した割合 {t(mean)}%"); ax.set_ylabel("表の数（1,000のうち）"); ax.set_title(f"置いた出番の割合{r}%", loc="left", fontsize=11.5); ax.legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("入れかえで減る待つ回の割合（表ごと、%）"); fig.suptitle("表ごとに見ても、70%の方が減る割合は低い方に寄る", fontsize=13); fig.tight_layout(); save(fig, "a3391_per_table.png", SRC); assert pa.min() >= 0 and pb.min() >= 0

    # 図3：人の数・引きつぎ
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); main8 = [(r["rate_pct"], r["cut_pct"]) for r in out["by_rate"] if r["rate_pct"] in (20, 35, 50, 70)]
    pick = lambda nm: [(r["rate_pct"], r["cut_pct"]) for r in out["settings"] if r["setting"] == nm]
    for nm, z, st, fc in (("4人", pick("4人"), "--s", BLUE), ("8人（主な場）", main8, "-o", BLUE), ("8人・引きつぎ0", pick("引きつぎ0"), "-.D", "white"), ("12人", pick("12人"), ":^", BLUE)):
        ax.plot([v[0] for v in z], [v[1][0] for v in z], st, color=BLUE, mfc=fc, ms=7, label=nm); ax.text(71.2, z[-1][1][0], f"{nm} {t(z[-1][1][0], 1)}%", va="center", fontsize=9.5)
        for v in z: whisk(ax, v[0], v[1])
    ax.set_xticks((20, 35, 50, 70)); ax.set_xlim(17, 86); ax.set_ylim(0, 105); ax.set_xlabel("置いた出番の割合（%）"); ax.set_ylabel("でたらめな順から減る割合（%）"); ax.set_title("試した4つでは下がる向きが同じで、割合は人の数で大きく変わる"); ax.legend(frameon=False, loc="lower left", fontsize=9.5); save(fig, "a3391_settings.png", SRC)


if __name__ == "__main__":
    main()
