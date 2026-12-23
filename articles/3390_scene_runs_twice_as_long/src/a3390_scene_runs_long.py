"""3390 待つ回の少ない順で1場面が2倍の長さに延びるとき、その間に待つ人は、2番目の場面なら平均何人で、10番目の場面なら何人なのか？（撮影の順番）

共通の場（場の種3381）の、入れかえで決めた順を使い、撮る順の何番目かごとに、その場面で待っている人を数える。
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
from math import comb


def people_waiting(M, P): return np.bitwise_count(waiting(take(M, P))).astype(int)


def chance(j):
    """式：でたらめな順の j 番目の場面で、出番 x 回の人が待っている割合（x＝0〜20）"""
    return np.array([0 if x == 0 or j in (1, SCENES) else 1 - x / SCENES - (comb(j - 1, x) + comb(SCENES - j, x)) / comb(SCENES, x) for x in range(SCENES + 1)])


def main():
    out = checked(); M = make_field(); P, w = base_orders(M); k = counts(M); q = people_waiting(M, P); s = np.bitwise_count(waiting(M)).astype(int)
    f = np.stack([chance(j)[k].sum(0) for j in range(1, SCENES + 1)]); n = np.bitwise_count(take(M, P)).astype(int)
    out["main"] = {"second": band(q[1]), "tenth": band(q[9]), "difference": band(q[9] - q[1]), "times": list(ratio_band(q[9], q[1])), "nobody_waiting_pct": [float(100 * (q[i] == 0).mean()) for i in (1, 9)],
                   "second_more_pct": float(100 * (q[1] > q[9]).mean()), "same_pct": float(100 * (q[1] == q[9]).mean()), "people_on": [float(n[i].mean()) for i in (1, 9)]}
    out["by_position"] = [{"position": i + 1, "swap": band(q[i]), "story": band(s[i]), "random_formula": band(f[i]), "people_on_swap": float(n[i].mean())} for i in range(SCENES)]
    out["sum_of_positions"] = {"swap": float(q.mean(1).sum()), "wait_total": float(w.mean())}
    cut = lambda i, a: list(boot_band(lambda x, y: 100 * (1 - y / x), a[i], q[i]))
    out["cut_from_random_pct"] = {"second": cut(1, f), "tenth": cut(9, f)}; out["cut_from_story_pct"] = {"second": cut(1, s), "tenth": cut(9, s)}; out["cut_from_random_people"] = {"second": band(f[1] - q[1]), "tenth": band(f[9] - q[9])}
    out["distribution"] = [{"people_waiting": v, "second_pct": float(100 * (q[1] == v).mean()), "tenth_pct": float(100 * (q[9] == v).mean())} for v in range(9)]
    b = q.max(0); out["busiest_scene"] = {"mean_people": float(b.mean()), "position_9_to_12_pct": float(100 * np.isin(q.argmax(0), (8, 9, 10, 11)).mean())}
    out["settings"] = []
    for nm, kw, seed, T, st in (("出番の割合20%", dict(rate=.2), (3390, 0), 1000, 10), ("出番の割合50%", dict(rate=.5), (3390, 0), 1000, 10), ("出番の割合70%", dict(rate=.7), (3390, 0), 1000, 10),
                               ("引きつぎ0", dict(carry=0), (3381, 9), 500, 10), ("引きつぎ60%", dict(carry=.6), (3381, 9), 500, 10), ("4人", dict(people=4), (3381, 9), 500, 10), ("12人", dict(people=12), (3381, 9), 500, 10)):
        Y = make_field(FIELD_SEED, T, **kw); O, _ = swap_search(Y, g(*seed), starts=st); a = people_waiting(Y, O)
        out["settings"].append({"setting": nm, "tables": T, "second": band(a[1]), "tenth": band(a[9]), "difference": band(a[9] - a[1]), "second_more_pct": float(100 * (a[1] > a[9]).mean())})
    re = []
    for sd in REMAKES:
        Y = make_field(sd); a = people_waiting(Y, base_orders(Y, sd)[0]); re.append({"seed": sd, "second": float(a[1].mean()), "tenth": float(a[9].mean()), "difference": float((a[9] - a[1]).mean())})
    out["remake"] = {"rows": re, "range": {z: span([x[z] for x in re]) for z in ("second", "tenth", "difference")}}
    dump(out, "a3390_main.json")
    write(RES / "settings.csv", [{"setting": x["setting"], "tables": x["tables"], "second": x["second"][0], "tenth": x["tenth"][0], "difference": x["difference"][0], "low": x["difference"][1], "high": x["difference"][2]} for x in out["settings"]])
    write(DATA / "waiting_by_position.csv", [{"position": x["position"], "swap": x["swap"][0], "story": x["story"][0], "random_formula": x["random_formula"][0], "people_on_swap": x["people_on_swap"]} for x in out["by_position"]])
    write(DATA / "waiting_per_table.csv", [{"table": i + 1, "second": int(q[1, i]), "tenth": int(q[9, i])} for i in range(TABLES)])

    # 図1：何番目の場面か
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = range(1, 21)
    ax.plot(x, f.mean(1), ":^", color=ORANGE, ms=5, label="でたらめな順（式）"); ax.plot(x, s.mean(1), "--s", color=GREEN, ms=5, label="話の順"); ax.plot(x, q.mean(1), "-o", color=BLUE, ms=5, label="入れかえで決めた順")
    for i, dx, ha in ((1, .35, "left"), (9, 0, "center")): ax.plot(i + 1, q[i].mean(), "o", color=BLUE, ms=11, mec=INK, mew=1.4, zorder=6); ax.text(i + 1 + dx, q[i].mean() + (.22 if i == 9 else -.12), t(q[i].mean()) + "人", ha=ha, fontsize=10)
    ax.set_xticks((1, 2, 5, 10, 15, 19, 20)); ax.set_ylim(0, 6.2); ax.set_xlabel("撮る順の何番目の場面か"); ax.set_ylabel("その場面で待つ人（1,000の表の平均、人）"); ax.set_title("待つ人は端で少なく、真ん中で多い"); ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5); save(fig, "a3390_by_position.png", SRC)

    # 図2：表ごとの待つ人の数
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, sharey=True)
    for ax, key, i in ((axes[0], "second_pct", 1), (axes[1], "tenth_pct", 9)):
        v = [d[key] for d in out["distribution"]][:7]; ax.bar(range(7), v, color=BLUE, width=.7)
        for a, h in enumerate(v): ax.text(a, h + 2, t(h) + "%", ha="center", fontsize=9.5)
        ax.set_ylim(0, 100); ax.set_ylabel("表の割合（%）"); ax.set_title(f"{i + 1}番目に撮る場面（平均 {t(q[i].mean())}人）", loc="left", fontsize=11.5)
    axes[1].set_xlabel("その場面で待つ人の数（人）"); fig.suptitle("2番目では待つ人のいない表がほとんど（入れかえで決めた順）", fontsize=13); fig.tight_layout(); save(fig, "a3390_per_table.png", SRC)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 4.8)); al = [{"setting": "主な場", "second": out["main"]["second"], "tenth": out["main"]["tenth"]}] + out["settings"]
    for y, r in enumerate(al):
        ax.plot([r["second"][0], r["tenth"][0]], [y, y], color=GRAY, lw=1.2, zorder=1)
        for key, fc in (("second", "white"), ("tenth", BLUE)): ax.plot(r[key][0], y, "o", mfc=fc, mec=BLUE, mew=1.6, ms=9, zorder=4); ax.hlines(y, r[key][1], r[key][2], color=INK, lw=1.3, zorder=5)
        ax.text(r["tenth"][2] + .08, y, f"{t(r['second'][0])} と {t(r['tenth'][0])}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(al))); ax.set_yticklabels([r["setting"] for r in al]); ax.invert_yaxis(); ax.set_xlim(-.05, 5); ax.set_xlabel("待つ人の平均（人）"); ax.set_title("試した7つでも、10番目の方が多い（入れかえで決めた順）")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", mfc="white", mew=1.6, ms=9, lw=0, label="2番目の場面"), Line2D([], [], color=BLUE, marker="o", ms=9, lw=0, label="10番目の場面"), WHISK], frameon=False, loc="upper right", fontsize=9.5); save(fig, "a3390_settings.png", SRC)


if __name__ == "__main__":
    main()
