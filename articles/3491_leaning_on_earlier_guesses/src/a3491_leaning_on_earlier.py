"""3491 それまでに出た見当の平均へ6割寄って順に言うと、20人の真ん中の値の外れは、一斉に言ったときの何倍になるのか？（みんなの見当）

共通の場（場の種3489）を使う。場面の乱数は使わない。1人目は自分の見当のまま。2人目からは、それまでに言われた数の平均へ寄せて言う。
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

N, SHARE = 20, .6


def pair(g, share=SHARE, to="mean"):
    """順に言ったときと一斉のときの外れ、その倍"""
    a, b = mid(in_turn(g, share, to)), mid(g); return {"in_turn": mean_band(a), "together": mean_band(b), "times": ratio_band(a, b)}


def first_spread(own, q):
    """1人目の散らばりだけを q 倍にする"""
    return guesses(own[:N], spread=np.r_[SPREAD * q, np.full(N - 1, SPREAD)][:, None])


def main():
    out = checked(); own, both = make_noise(); g = guesses(own[:N]); said = in_turn(g, SHARE); v, b = mid(said), mid(g); lg = np.log(g)
    out["main"] = {**pair(g), "worse_runs_pct": pct(v > b), "in_turn_high_pct": pct(middle(said) - 1), "together_high_pct": pct(middle(g) - 1), "spread_said": float(np.log(said).std(0).mean()), "spread_own": float(lg.std(0).mean())}
    out["by_share"] = {str(w): pair(g, w) for w in (.1, .2, .3, .4, .5, .6, .7, .8, .9)}
    out["alike_with_result"] = {k: [float(np.corrcoef(lg[i], np.log(m))[0, 1]) for i in range(N)] for k, m in (("in_turn", middle(said)), ("together", middle(g)))}
    far = np.abs(lg[0]); lo, hi = np.quantile(far, [.25, .75]); out["first_person"] = {k: {"in_turn": mean_band(v[i]), "together": mean_band(b[i])} for k, i in (("near_quarter", far <= lo), ("far_quarter", far >= hi))}
    out["first_person_spread_times"] = {str(q): pair(first_spread(own, q)) for q in (.3, .5, .7)}
    out["by_lean"] = {str(c): pair(guesses(own[:N], lean=c)) for c in (.8, 1.2)}
    out["lean_to_whom"] = {to: pair(g, to=to) for to in ("mean", "middle", "last", "first")}
    out["by_people"] = {str(n): pair(guesses(own[:n])) for n in (3, 5, 10, 20, 50, 100)}
    a, c = avg(said), avg(g); out["put_together_by_average"] = {"in_turn": mean_band(a), "together": mean_band(c), "times": ratio_band(a, c)}
    out["by_spread"] = {str(s): pair(guesses(own[:N], spread=s)) for s in (.25, 1.)}
    out["alike_03"] = pair(guesses(own[:N], both, .3)); out["shapes"] = {s: pair(guesses(make_noise(shape=s)[0][:N])) for s in ("flat", "tails")}
    out["remake"] = {}
    for s in REMAKES:
        o = make_noise(s)[0]; h = guesses(o[:N]); q = pair(h)
        out["remake"][str(s)] = {**q, "times_share01": pair(h, .1)["times"], "times_share02": pair(h, .2)["times"], "times_first_spread03": pair(first_spread(o, .3))["times"], "times_lean08": pair(.8 * h)["times"]}
    dump(out, "a3491_main.json")
    flat = lambda r: {**band3("in_turn", r["in_turn"]), **band3("together", r["together"]), **band3("times", r["times"])}
    write(RES / "by_share.csv", [{"share": float(k), **flat(r)} for k, r in out["by_share"].items()])
    write(RES / "by_people.csv", [{"people": int(k), **flat(r)} for k, r in out["by_people"].items()])
    write(DATA / "alike_with_result.csv", [{"person": i + 1, **{k: x[i] for k, x in out["alike_with_result"].items()}} for i in range(N)])
    write(DATA / "first_runs.csv", [{"run": r + 1, "person": i + 1, "own_guess": float(g[i, r]), "said": float(said[i, r])} for r in range(5) for i in range(N)])

    # 図1：寄せる割合
    fig, ax = plt.subplots(figsize=(9, 5)); k = list(out["by_share"]); x = [10 * float(s) for s in k]; y = [out["by_share"][s]["in_turn"][0] for s in k]
    ax.plot(x, y, "o-", color=PURPLE, lw=2, ms=7, label="それまでの平均へ寄って順に言う"); ax.axhline(b.mean(), color=BLUE, lw=2, label="全員が別々に、一斉に言う")
    for i, s in enumerate(k): ax.text(x[i], y[i] + 1.1, t(out["by_share"][s]["times"][0], 2) + "倍", ha="right" if i > 3 else "center", fontsize=10)
    ax.set(xlim=(.4, 9.5), ylim=(0, 37), xlabel="寄せる割合（割）", ylabel="20人の真ん中の値の平均の外れ（%）"); ax.set_xticks(range(1, 10)); ax.legend(frameon=False, loc="upper left"); ax.set_title("1割寄るだけなら外れはわずかに減り、大きく寄るほど増える")
    save(fig, "a3491_by_share.png", SRC + "。20,000回の平均。数字は一斉に言ったときの何倍か")

    # 図2：1人目の効き方
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]}); ax = axs[0]; p = np.arange(1, N + 1)
    ax.plot(p, out["alike_with_result"]["in_turn"], "o-", color=PURPLE, lw=1.8, ms=6, label="順に言う（6割寄る）"); ax.plot(p, out["alike_with_result"]["together"], "s-", color=BLUE, lw=1.8, ms=5, label="一斉に言う")
    ax.set(ylim=(0, 1), xlabel="何番目の人か", ylabel="その人の見当と、まとめた数のそろい方（相関）"); ax.set_xticks([1, 5, 10, 15, 20]); ax.legend(frameon=False); ax.set_title("1人目の見当だけが強く残る", fontsize=12)
    ax = axs[1]
    for j, (q, col, nm) in enumerate((("in_turn", PURPLE, "順に言う（6割寄る）"), ("together", BLUE, "一斉に言う"))):
        for i, z in enumerate(("near_quarter", "far_quarter")):
            r = out["first_person"][z][q]; ax.bar(i + (j - .5) * .36, r[0], width=.33, color=col, label=nm if i == 0 else None); ax.vlines(i + (j - .5) * .36, r[1], r[2], color=INK, lw=1.4); ax.text(i + (j - .5) * .36, r[2] + .5, t(r[0]) + "%", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["1人目が近かった\n4分の1の回", "1人目が大きく外れた\n4分の1の回"]); ax.set(ylim=(0, 37), ylabel="平均の外れ（%）"); ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_title("1人目が外れた回は、全体も外れる", fontsize=12)
    fig.tight_layout(); save(fig, "a3491_first_person.png", SRC + "。20人・20,000回")

    # 図3：人数
    fig, ax = plt.subplots(figsize=(9, 4.8)); k = list(out["by_people"]); x = [int(n) for n in k]
    ax.plot(x, [out["by_people"][n]["in_turn"][0] for n in k], "o-", color=PURPLE, lw=2, ms=7, label="それまでの平均へ6割寄って順に言う"); ax.plot(x, [out["by_people"][n]["together"][0] for n in k], "s-", color=BLUE, lw=2, ms=6, label="全員が別々に、一斉に言う")
    for n in ("10", "20", "50", "100"): ax.text(int(n) + .6, out["by_people"][n]["in_turn"][0] + .9, t(out["by_people"][n]["times"][0], 2) + "倍", ha="left" if n != "100" else "center", fontsize=10.5)
    ax.set(xlim=(0, 105), ylim=(0, 34), xlabel="人数", ylabel="真ん中の値の平均の外れ（%）"); ax.set_xticks([3, 10, 20, 50, 100]); ax.legend(frameon=False); ax.set_title("人が増えるほど、一斉に言うときとの開きは大きい")
    save(fig, "a3491_by_people.png", SRC + "。20,000回の平均。数字は一斉に言ったときの何倍か")


if __name__ == "__main__":
    main()
