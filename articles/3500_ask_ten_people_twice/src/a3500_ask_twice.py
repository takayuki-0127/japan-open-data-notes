"""3500 10人に日を空けて2回ずつ言ってもらい、同じ人の2回の似かよりが0.5なら、20個の見当の外れは、別々の人の何人分になるのか？（みんなの見当）

共通の場（場の種3489）の架空の見当を使う。2回の見当は、その人だけのずれと日ごとのずれを足して作る。外れが別々の人の式の値にいちばん近い人数を「何人分」とする。場面の種 3500 で、日ごとのずれを引く。
"""
import json
from common import *

REMAKES = (348901, 348902, 348903, 348904, 348905)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(rows, key):
    """幅つきの図のための、平均と上下の長さ"""
    m = np.array([r[key + "_mean"] for r in rows]); lo = np.array([r[key + "_low"] for r in rows]); hi = np.array([r[key + "_high"] for r in rows])
    return m, np.array([m - lo, hi - m])


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空の見当の場（%s）"


ASK = 10                                 # 聞く人数


def mm(g):
    return miss(middle(g))


def twice(own, both, day, n, same, times=2, spread=SPREAD, alike=0.):
    """n 人に times 回ずつ言ってもらった n×times 個の見当。same：同じ人の2回の似かより"""
    who = np.sqrt(alike) * both + 0 * own[:n] if alike else 0.
    return np.concatenate([np.exp(spread * (who + np.sqrt(1 - alike) * (np.sqrt(same) * own[:n] + np.sqrt(1 - same) * day[d][:n]))) for d in range(times)])


def main():
    out = start_results(); own, both = make_noise(); day = np.random.default_rng([3500, 0]).standard_normal((3, 100, RUNS)); K = lambda n, same=.5, **k: twice(own, both, day, n, same, **k)
    T = {n: middle_miss_by_rule(n) for n in range(1, 41)}; near = lambda v, t=T: min(t, key=lambda n: abs(t[n] - v))

    def row(name, g, t=T):
        b = band(mm(g)); return {"name": name, "numbers": len(g), **flat("miss", b), "people": near(b["mean"], t), "people_low": near(b["high"], t), "people_high": near(b["low"], t)}
    two = K(ASK); out["main"] = row("0.5", two); once = two[:ASK]; out["once"] = band(mm(once)); out["twice_over_once"] = rband(mm(two), mm(once)); out["apart_20"] = band(mm(guesses(own[:20])))
    same = []
    for r in (0., .1, .3, .5, .7, .9, 1.):
        g = K(ASK, r); q = row("%g" % r, g); q.update(alike_twice=r, rule_many=20 / (1 + 2 / np.pi * float(np.arcsin(r))), rule_average=20 / (1 + r), same_side_pct=float(100 * ((g[:ASK] > 1) == (g[ASK:] > 1)).mean())); same.append(q)
    far = {n: mm(guesses(own[:n])).mean() for n in range(1, 41)}
    h1, h2 = (np.exp(SPREAD * day[d][:ASK]) for d in (0, 1)); person = (two[:ASK] + two[ASK:]) / 2
    more = [row("1人ずつ2回を平均してから、10人の真ん中の値", person), row("3日聞く（30個）", K(ASK, times=3)), row("2回目に、1回目の答えへ半分寄せる", np.concatenate([h1, .5 * h1 + .5 * h2]))]
    more += [row("%d人に2回ずつ（%d個）" % (n, 2 * n), K(n)) for n in (3, 5, 20)]
    for s in (.25, 1.):
        more.append(row("散らばり%s" % s, K(ASK, spread=s), {n: mm(guesses(own[:n], spread=s)).mean() for n in range(1, 41)}))
    a = .3; al = {"ten_once": band(mm(K(ASK, alike=a)[:ASK])), "ten_twice": band(mm(K(ASK, alike=a))), "twenty_apart": band(mm(guesses(own[:20], both, a)))}
    al["saved_points"] = band(mm(K(ASK, alike=a)[:ASK]) - mm(K(ASK, alike=a))); out["saved_points"] = band(mm(once) - mm(two))
    rem = []
    for s in REMAKES:
        o, b = make_noise(s); d = np.random.default_rng([3500 + s - FIELD_SEED, 0]).standard_normal((3, 100, RUNS)); q = {"seed": s}
        for r in (.3, .5, .7):
            v = float(mm(twice(o, b, d, ASK, r)).mean()); q["miss_%g" % r] = v; q["people_%g" % r] = near(v)
        rem.append(q)
    out["remake"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in rem[0] if k != "seed"}
    out.update(by_alike_twice=same, more=more, people_alike=al, rule_table={str(n): T[n] for n in range(8, 24)}, counted_table={str(n): float(far[n]) for n in range(8, 24)}); finish(out, "a3500_main.json")
    wcsv(RES / "by_alike_twice.csv", same); wcsv(RES / "more.csv", more); wcsv(RES / "remake.csv", rem); wcsv(RES / "people_table.csv", [{"people": n, "rule": T[n], "counted": float(far[n])} for n in T])
    wcsv(DATA / "first_run_10_people.csv", [{"person": i + 1, "first": float(two[i, 0]), "second": float(two[ASK + i, 0])} for i in range(ASK)])

    # 図1：別々の人の外れの表と、2回ずつの外れ
    src = SRC % "乱数の種 3489・3500"; fig, ax = plt.subplots(figsize=(9, 5)); n = np.arange(9, 22)
    ax.plot(n, [T[k] for k in n], color=GRAY, ls="--", lw=1.3, label="別々の人（式）"); ax.plot(n, [far[k] for k in n], "o", mfc="white", mec=BLUE, mew=1.5, ms=8, label="別々の人（数えた値）")
    for q in same:
        if q["alike_twice"] in (.3, .5, .7):
            v = q["miss_mean"]; ax.errorbar([q["people"]], [v], [[v - q["miss_low"]], [q["miss_high"] - v]], fmt="s", color=BLUE, ms=9, label="10人に2回ずつ（20個）" if q["alike_twice"] == .5 else None, **EB)
            ax.plot([8.5, q["people"]], [v, v], color=BLUE, lw=.8, ls=":"); ax.text(8.6, v + .06, "似かより%g：%.2f%% → %d人分" % (q["alike_twice"], round_half_up(v, 2), q["people"]), fontsize=9.5)
    ax.set_xlim(8.5, 21.5); ax.set_xticks(n); ax.set_ylim(10, 16); ax.set_xlabel("別々の人の人数"); ax.set_ylabel("真ん中の値の外れ（%）※縦の目もりは10から"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("10人に2回ずつ聞いた20個は、似かより0.5なら別々の約15人分"); save(fig, "a3500_people_equal.png", src + "。20,000回の平均。細い線は平均の確かさの幅（95%）")

    # 図2：似かよりと何人分
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); z = np.linspace(0, 1, 101); ax.plot(z, 20 / (1 + 2 / np.pi * np.arcsin(z)), color=GRAY, ls="--", lw=1.5, label="人が多いときの近い式（真ん中の値）")
    x = [q["alike_twice"] for q in same]; m = np.array([q["people"] for q in same]); e = np.array([m - [q["people_low"] for q in same], np.array([q["people_high"] for q in same]) - m])
    ax.errorbar(x, m, e, fmt="s", color=BLUE, ms=8, label="10人に2回ずつ（数えた値から読んだ人数）", **EB)
    for i, v in zip(x, m):
        ax.text(i + .02, v + .55, "%d" % v, fontsize=10)
    ax.set_ylim(0, 24); ax.set_xlim(-.05, 1.08); ax.set_xticks(x); ax.set_xticklabels(["%g" % i for i in x]); ax.set_xlabel("同じ人の2回の似かより（主は0.5）"); ax.set_ylabel("別々の人の何人分か"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("20人分から10人分まで、2回の似かよりで決まる"); save(fig, "a3500_by_alike.png", src + "。細い線は外れの幅（95%）の両端で読んだ人数")

    # 図3：人どうしが似ている場
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True); names = ["10人に\n1回ずつ", "10人に\n2回ずつ", "別々の\n20人"]
    for ax, bs, t in ((axes[0], (out["once"], band(mm(two)), out["apart_20"]), "人どうしは関わりなし（主）"), (axes[1], (al["ten_once"], al["ten_twice"], al["twenty_apart"]), "人どうしの似かより0.3")):
        for i, (b, st) in enumerate(zip(bs, (dict(color=LIGHT), dict(color=BLUE), dict(color="white", edgecolor=BLUE, lw=1.5)))):
            ax.bar(i, b["mean"], .6, yerr=[[b["mean"] - b["low"]], [b["high"] - b["mean"]]], error_kw=EB, **st); ax.text(i, b["high"] + .5, "%.2f%%" % round_half_up(b["mean"], 2), ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_title(t, fontsize=12); ax.set_ylim(0, 31)
    axes[0].set_ylabel("真ん中の値の外れ（%）"); fig.suptitle("みんなの見当が初めから似ていると、2回目を聞いてもほとんど減らない", y=1.0); save(fig, "a3500_people_alike.png", src + "。20,000回の平均。同じ人の2回の似かよりは0.5", y=-.04)
    print(json.dumps({k: out[k] for k in ("main", "once", "twice_over_once", "saved_points", "people_alike", "remake", "more")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
