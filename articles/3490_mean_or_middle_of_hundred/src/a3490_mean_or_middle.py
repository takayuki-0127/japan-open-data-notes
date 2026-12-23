"""3490 右に長くばらつく見当100人分を、平均でまとめるのと真ん中の値でまとめるのとで、外れは何%と何%なのか？（みんなの見当）

共通の場（場の種3489）を使う。場面の乱数は使わない。人がとても多いときに集まる所は式で決まり、100人の外れは数えて出す。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の見当（乱数の種 3489）"
REMAKES = (348901, 348902, 348903, 348904, 348905)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def mid(g): return miss(middle(g))


def avg(g): return miss(average(g))


def pct(m): return list(mean_band(100. * m))


def band3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}

PLACES = (.7, .75, .8, .85, .9, .95, 1., 1.05, 1.1, 1.15, 1.2)     # 全員に共通のかたより（倍）


def two(g):
    """平均と真ん中の値の外れと、その倍"""
    a, b = avg(g), mid(g); return {"average": mean_band(a), "middle": mean_band(b), "times": ratio_band(a, b)}


def main():
    out = checked(); own, _ = make_noise(); g = guesses(own); m, d = average(g), middle(g)
    out["rule"] = {"average_gathers_at_pct_high": float(100 * (np.exp(SPREAD ** 2 / 2) - 1)), "one_person_miss": float(miss_by_rule(SPREAD)), "middle_miss": {str(n): middle_miss_by_rule(n) for n in (1, 5, 10, 20, 50, 100)}}
    out["by_people"] = {}
    for n in (1, 5, 10, 20, 50, 100):
        h = guesses(own[:n]); a, b = avg(h), mid(h)
        out["by_people"][str(n)] = {**two(h), "average_nearer_pct": pct(a < b), "average_over_true_pct": pct(average(h) > 1), "average_high_pct": pct(average(h) - 1), "middle_high_pct": pct(middle(h) - 1)}
    out["main"] = out["by_people"]["100"]
    out["by_lean"] = {str(c): two(guesses(own, lean=c)) for c in PLACES}
    out["even_width"] = two(even_guesses(own))
    out["by_spread"] = {str(s): two(guesses(own, spread=s)) for s in (.1, .25, 1.)}
    out["shapes"] = {s: two(guesses(make_noise(shape=s)[0])) for s in ("flat", "tails")}
    out["other_ways"] = {"trimmed": mean_band(miss(trimmed(g))), "multiplied_average": mean_band(miss(np.exp(np.log(g).mean(0))))}
    out["remake"] = {}
    for s in REMAKES:
        o = make_noise(s)[0]; h = guesses(o); out["remake"][str(s)] = {**two(h), "average_miss_lean09": float(avg(.9 * h).mean()), "middle_miss_lean09": float(mid(.9 * h).mean()), "average_miss_even": float(avg(even_guesses(o)).mean()), "middle_miss_even": float(mid(even_guesses(o)).mean())}
    dump(out, "a3490_main.json")
    flat = lambda r: {**band3("average", r["average"]), **band3("middle", r["middle"]), **band3("times", r["times"])}
    write(RES / "by_people.csv", [{"people": int(n), **flat(r), "average_nearer_pct": r["average_nearer_pct"][0]} for n, r in out["by_people"].items()])
    write(RES / "by_place.csv", [{"place": k, **flat(r)} for k, r in [(f"lean_{c}", out["by_lean"][str(c)]) for c in PLACES] + [("even_width", out["even_width"])] + [(f"spread_{s}", r) for s, r in out["by_spread"].items()] + [(f"shape_{s}", r) for s, r in out["shapes"].items()]])
    edge = np.round(np.arange(.75, 1.5001, .01), 2); ha, hd = np.histogram(m, edge)[0], np.histogram(d, edge)[0]
    write(DATA / "gathered_100_people.csv", [{"from": float(edge[i]), "to": float(edge[i + 1]), "average_runs": int(ha[i]), "middle_runs": int(hd[i])} for i in range(len(ha))])

    # 図1：人数と外れ
    fig, ax = plt.subplots(figsize=(9, 5)); ns = [int(n) for n in out["by_people"]]; far = out["rule"]["average_gathers_at_pct_high"]
    for k, c, nm, mk in (("average", ORANGE, "平均でまとめる", "o"), ("middle", BLUE, "真ん中の値でまとめる", "s")): ax.plot(ns, [out["by_people"][str(n)][k][0] for n in ns], "-", marker=mk, color=c, lw=2, ms=7, label=nm)
    ax.axhline(far, color=GRAY, lw=1.6, ls="--", label=f"式の値：平均が集まる所は本当の数より{t(far)}%高い")
    r = out["main"]; ax.text(102, r["average"][0] + 1.6, t(r["average"][0]) + "%", fontsize=11, ha="center"); ax.text(102, r["middle"][0] + 1.6, t(r["middle"][0]) + "%", fontsize=11, ha="center")
    ax.set(xlim=(0, 107), ylim=(0, 48), xlabel="人数", ylabel="平均の外れ（%）"); ax.set_xticks([1, 10, 20, 50, 100]); ax.legend(frameon=False, loc="upper right"); ax.set_title("右に長い見当では、人を増やすと平均の外れだけが途中で止まる")
    save(fig, "a3490_by_people.png", SRC + "。20,000回の平均。共通のかたよりなし")

    # 図2：100人をまとめた数の散らばり
    fig, ax = plt.subplots(figsize=(9, 4.6)); c = (edge[1:] + edge[:-1]) / 2
    ax.stairs(100 * hd / RUNS, edge, fill=True, color=BLUE, alpha=.45, label="真ん中の値"); ax.stairs(100 * hd / RUNS, edge, color=BLUE, lw=1.2); ax.stairs(100 * ha / RUNS, edge, fill=True, color=ORANGE, alpha=.45, label="平均"); ax.stairs(100 * ha / RUNS, edge, color=ORANGE, lw=1.2)
    ax.axvline(1, color=INK, lw=1.4, ls=":", label="本当の数"); ax.set(xlim=(.78, 1.42), ylim=(0, None), xlabel="100人をまとめた数（本当の数の何倍か）", ylabel="回の割合（%。0.01倍ごと）"); ax.legend(frameon=False); ax.set_title("平均は本当の数より高い所に、真ん中の値は本当の数の前後に集まる")
    save(fig, "a3490_where_they_gather.png", SRC + "。100人・20,000回")

    # 図3：全員に共通のかたより
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, col, nm, mk in (("average", ORANGE, "平均でまとめる", "o"), ("middle", BLUE, "真ん中の値でまとめる", "s")): ax.plot(PLACES, [out["by_lean"][str(c)][k][0] for c in PLACES], "-", marker=mk, color=col, lw=2, ms=7, label=nm)
    ax.axvline(1, color=INK, lw=1.2, ls=":"); ax.text(1.005, 42, "かたよりなし", fontsize=10); ax.set(ylim=(0, 46), xlabel="全員に共通のかたより（倍。1より小さいと全員が少なめ）", ylabel="100人の平均の外れ（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("全員が1割ほど少なめに言う場では、平均の方が近くなる")
    save(fig, "a3490_by_lean.png", SRC + "。100人・20,000回の平均")


if __name__ == "__main__":
    main()
