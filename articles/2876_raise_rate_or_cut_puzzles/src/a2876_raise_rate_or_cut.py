"""2876 1つの謎の解ける割合を9割から95%に上げるのと、謎を8つから6つに減らすのとで、全部解ける割合はどちらがどれだけ上がるのか？（謎解きの催し）

(a) 割合だけ95%、(b) 数だけ6つ（1つの平均6分のまま）。制限時間と1つの平均の時間を変えて、向きが逆になる所も見る。場の種2865（場面の乱数は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, LIMIT, TEAMS, make_field, own_time, can_solve, play, solved, all_done, per_run, mean_band, ratio_band, q_inv,
                    save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2876、場の乱数の種 2865）"


def band(v, k=1.0):
    """催しごとの値 v の平均と、500回の散らばりから出した幅（k 倍して返す）"""
    m, lo, hi = mean_band(v)
    return {"mean": R(k * m), "lo": R(k * lo), "hi": R(k * hi)}


pct = lambda x: band(per_run(x), 100)                             # 割合（%）
dif = lambda a, b: band(per_run(a) - per_run(b), 100)             # 割合の差（ポイント。同じ催しどうし）
run8 = lambda v: [R(100 * q_inv(v, q)) for q in (.1, .9)]         # 1回の催しの10%点・90%点


def base(F, n=c.N, mean=c.MEAN, p=c.P, sp=c.SKILL_P, st=c.SKILL_T, sd=c.SD_T, limit=LIMIT):
    """順に解く催し（ヒントなし）で、時間内に全部解けたか"""
    return all_done(play(own_time(F, n, mean, st, sd), can_solve(F, n, p, sp), limit=limit), limit)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok, flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(out):
    with open(RES / "a2876_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


sg = lambda v, n=2: f"{R(v, n):+.{n}f}".replace("-", "−")
err = lambda bs: [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


def verdict(b):
    return "割合を上げる方" if b["lo"] > 0 else "謎を減らす方" if b["hi"] < 0 else "どちらとも言えない"


def trio(F, **kw):
    """もとの催し・(a) 割合95%・(b) 6つ"""
    return base(F, 8, p=.9, **kw), base(F, 8, p=.95, **kw), base(F, 6, p=.9, **kw)


def summ(x, a, b):
    d = dif(a, b)
    return {"base": pct(x), "rate95": pct(a), "six": pct(b), "gain_rate95": dif(a, x), "gain_six": dif(b, x), "rate95_minus_six": d, "larger": verdict(d)}


def main():
    t0 = time.time(); out = start(); F = make_field(); names = ("base", "rate95", "six"); pn = ((8, .9), (8, .95), (6, .9))
    x, a, b = trio(F); P0, PA, PB = map(per_run, (x, a, b)); g = PA - PB
    out["main"] = {**summ(x, a, b), "runs": {"base_q10_q90": run8(P0), "rate95_q10_q90": run8(PA), "six_q10_q90": run8(PB), "diff_q10_q90": run8(g),
                                              "rate95_larger_runs": int((g > 1e-9).sum()), "same_runs": int((abs(g) <= 1e-9).sum()), "six_larger_runs": int((g < -1e-9).sum())}}
    out["by_limit"] = [{"limit_min": L, **summ(*trio(F, limit=float(L)))} for L in (50, 55, 60, 65, 70, 80, 90)]
    print("limit", round(time.time() - t0, 1), flush=True)
    out["by_mean"] = [{"mean_min": m, **summ(*trio(F, mean=m))} for m in (5., 5.5, 6., 6.5, 7.)]
    out["no_skill"] = summ(*trio(F, sp=0, st=0))
    y = base(F, 6, 8.); out["six_8min"] = {"all": pct(y), "gain": dif(y, x), "rate95_minus": dif(a, y)}
    fm = {"skill": [c.all_solved_no_limit(n, p) for n, p in pn], "product": [p ** n for n, p in pn]}
    out["formula_no_limit"] = {k: {**{q: R(100 * w) for q, w in zip(names, v)}, "gain_rate95": R(100 * (v[1] - v[0])), "gain_six": R(100 * (v[2] - v[0])), "rate95_minus_six": R(100 * (v[1] - v[2]))} for k, v in fm.items()}
    out["not_all_why"] = {}
    for k, (n, p), d in zip(names, pn, (x, a, b)):
        s = can_solve(F, n, p).all(1); out["not_all_why"][k] = {"has_unsolvable": pct(~s), "only_time_over": pct(s & ~d)}
    out["remake"] = []
    for sd in (286501, 286502, 286503):
        G = make_field(sd); q = trio(G); r = trio(G, limit=50.); out["remake"].append({"seed": sd, "limit60": dif(q[1], q[2]), "limit50": dif(r[1], r[2])})
    dump(out)
    rows = [("制限時間", v["limit_min"], v) for v in out["by_limit"]] + [("1つの平均", v["mean_min"], v) for v in out["by_mean"]]
    wcsv(RES / "by_limit_and_mean.csv", ["changed", "minutes", "base", "rate95", "six", "gain_rate95", "gain_six", "rate95_minus_six", "lo", "hi", "larger"],
         [[k, m, *[v[j]["mean"] for j in (*names, "gain_rate95", "gain_six")], *v["rate95_minus_six"].values(), v["larger"]] for k, m, v in rows])
    wcsv(DATA / "events_all_solved.csv", ["event", *names], [[i + 1, *[int(round(v[i] * TEAMS)) for v in (P0, PA, PB)]] for i in range(c.RUNS)])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, k, vs, xl, now in ((axes[0], "limit_min", out["by_limit"], "制限時間（分。1つの平均は6分）", 60), (axes[1], "mean_min", out["by_mean"], "1つの平均の時間（分。制限時間は60分）", 6.)):
        X = [v[k] for v in vs]; Y = [v["rate95_minus_six"] for v in vs]; ax.axhline(0, color=INK, lw=1, ls="--"); ax.plot(X, [q["mean"] for q in Y], "-", color=GRAY, lw=1.6)
        for p, q in zip(X, Y):
            cl = BLUE if q["lo"] > 0 else ORANGE if q["hi"] < 0 else GRAY; ax.plot(p, q["mean"], "o", color=cl, ms=10 if p == now else 6)
            ax.text(p, q["mean"] + 1.2, sg(q["mean"]), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4))
        ax.set_xticks(X); ax.set_xlabel(xl); ax.set_ylim(-10, 16); left = k == "mean_min"
        ax.text(.02 if left else .98, .04, "0より下：謎を減らす方が多く上がる", transform=ax.transAxes, ha="left" if left else "right", fontsize=9, color=ORANGE)
    axes[0].set_ylabel("上がりの差（95%にする方−6つに減らす方、ポイント）", fontsize=9); fig.tight_layout(); fig.suptitle("時間がきついと、どちらが多く上がるかが逆になる", y=1.04)
    save(fig, "a2876_which_is_larger.png", SRC + "。大きい点が主な場。500回の平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8.4, 4.5)); lab = ["もと\n（9割・8つ）", "割合を95%に\n（8つ）", "6つに減らす\n（9割）"]
    for dx, v, al in ((-.2, [out["formula_no_limit"]["skill"][k] for k in names], .4), (.2, [out["main"][k]["mean"] for k in names], 1)):
        for i, (w, cl) in enumerate(zip(v, (GRAY, BLUE, ORANGE))):
            ax.bar(i + dx, w, .37, color=cl, alpha=al); ax.text(i + dx, w + 1, f"{R(w, 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0, 88); ax.set_ylabel("全部解けた組の割合（%）"); ax.text(.99, .98, "薄い棒：時間を気にしない（式の値）\n濃い棒：60分の中（数えた値）", transform=ax.transAxes, ha="right", va="top", fontsize=9.5)
    ax.set_title("6つに減らすと時間が余り、60分の中でも割合があまり下がらない")
    save(fig, "a2876_limit_vs_no_limit.png", SRC + "。1つの平均6分、500回の平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4)); al = 100 * np.concatenate([P0, PA, PB]); bins = np.arange(np.floor(al.min()) - .25, al.max() + .75, .5)
    for v, cl, lb in ((P0, GRAY, "もと"), (PB, ORANGE, "6つに減らす"), (PA, BLUE, "割合を95%に")):
        ax.hist(100 * v, bins=bins, color=cl, alpha=.7, label=lb)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_xlabel("1回の催し（1,000組）で全部解けた組の割合（%、0.5ポイントごと）"); ax.set_ylabel("催しの数（500回のうち）"); ax.set_title("1回の催しごとの割合の振れ"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    save(fig, "a2876_per_event.png", SRC + "。制限時間60分", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
