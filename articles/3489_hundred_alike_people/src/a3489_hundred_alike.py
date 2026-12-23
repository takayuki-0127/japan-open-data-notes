"""3489 見当の似かよりが0.3あると、100人の真ん中の値の外れは、互いに関わりのない何人分の外れと同じになるのか？（みんなの見当）

共通の場（場の種3489）を使う。答えは式で決まる。数えた値は式の確かめと、組の中だけ似る場・見当の形を替えた場に使う。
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

ALIKE = (.01, .05, .1, .2, .3)
RULE = {n: middle_miss_by_rule(n) for n in range(1, 101)}     # 互いに関わりのない n 人の真ん中の値の外れ（式）


def people(v, table=RULE):
    """外れがいちばん近い人数"""
    return min(table, key=lambda n: abs(table[n] - v))


def counted_table(own, how=mid, upto=12, **k): return {n: float(how(guesses(own[:n], **k)).mean()) for n in range(1, upto + 1)}


def grouped(own, z, groups, alike=.3):
    """100人を同じ人数の組に分け、組の中の人だけに同じずれが入る。組どうしは関わりなし"""
    return np.exp(SPREAD * (np.sqrt(alike) * z[np.arange(100) % groups] + np.sqrt(1 - alike) * own))


def group_rows(own, seed):
    z = np.random.default_rng([seed, 3]).standard_normal((20, RUNS)); r = {}
    for k in (2, 5, 10, 20):
        b = mean_band(mid(grouped(own, z, k))); r[str(k)] = {"people_in_a_group": 100 // k, "miss": b, "worth_people": people(b[0])}
    return r


def main():
    out = checked(); own, both = make_noise(); end = float(miss_by_rule(SPREAD * .3 ** .5))
    x = middle_miss_by_rule(100, .3); v = mean_band(mid(guesses(own, both, .3)))
    out["main"] = {"rule_100_alike": x, "rule_worth_people": people(x), "rule_no_end": end, "rule_no_end_worth_people": people(end), "rule_unrelated": {str(n): RULE[n] for n in (3, 4, 5, 6, 20, 100)},
                   "counted_100_alike": v, "counted_worth_people": people(v[0]), "counted_unrelated": {str(n): mean_band(mid(guesses(own[:n]))) for n in (3, 4, 5, 20, 100)}}
    rows = []
    for a in ALIKE:
        for n in (20, 50, 100, 0):
            m = middle_miss_by_rule(n, a) if n else float(miss_by_rule(SPREAD * a ** .5)); over = m < RULE[100]
            rows.append({"alike": a, "people": n or "no_end", "miss_rule": m, "worth_unrelated_people": "over_100" if over else people(m)})
    out["by_alike_rule"] = rows
    out["groups"] = group_rows(own, FIELD_SEED)
    out["by_spread"] = {}
    for sp in (.25, 1.):
        b = mean_band(mid(guesses(own, both, .3, spread=sp))); T = counted_table(own, spread=sp); out["by_spread"][str(sp)] = {"miss": b, "worth_people": people(b[0], T), "unrelated": {str(n): T[n] for n in range(3, 8)}}
    b = mean_band(avg(guesses(own, both, .3))); T = counted_table(own, avg); out["put_together_by_average"] = {"miss": b, "worth_people": people(b[0], T), "unrelated": {str(n): T[n] for n in range(3, 8)}}
    out["shapes"] = {}
    for s in ("flat", "tails"):
        o, w = make_noise(shape=s); b = mean_band(mid(guesses(o, w, .3))); T = counted_table(o); out["shapes"][s] = {"miss": b, "worth_people": people(b[0], T), "unrelated": {str(n): T[n] for n in range(2, 9)}}
    out["remake"] = {}
    for s in REMAKES:
        o, w = make_noise(s); b = mean_band(mid(guesses(o, w, .3))); g = group_rows(o, s)
        out["remake"][str(s)] = {"miss": b, "worth_people": people(b[0]), "groups": {k: {"miss": q["miss"][0], "worth_people": q["worth_people"]} for k, q in g.items()}}
    dump(out, "a3489_main.json")
    write(RES / "by_alike.csv", rows)
    write(RES / "groups.csv", [{"groups": int(k), "people_in_a_group": q["people_in_a_group"], **band3("miss", q["miss"]), "worth_people": q["worth_people"]} for k, q in out["groups"].items()])
    ns = list(range(1, 101)); hill = [middle_miss_by_rule(n, .3) for n in ns]
    write(DATA / "miss_by_people_rule.csv", [{"people": n, "miss_unrelated": RULE[n], "miss_alike_03": h} for n, h in zip(ns, hill)])

    # 図1：人数と外れ（式の線と、数えた点）
    fig, ax = plt.subplots(figsize=(9, 5)); q = (1, 2, 3, 4, 5, 7, 10, 20, 30, 50, 70, 100)
    ax.plot(ns, [RULE[n] for n in ns], "--", color=GRAY, lw=1.5, label="式の値"); ax.plot(ns, hill, "--", color=GRAY, lw=1.5)
    ax.plot(q, [mid(guesses(own[:n])).mean() for n in q], "o", color=BLUE, mfc="white", mew=1.7, ms=7, label="互いに関わりのない人（数えた値）")
    ax.plot(q, [mid(guesses(own[:n], both, .3)).mean() for n in q], "o", color=BLUE, ms=7, label="似かより0.3の人（数えた値）")
    ax.axhline(end, color=INK, lw=1, ls=":"); ax.text(98, end - .6, f"似かより0.3なら、何人でも{t(end)}%より下がらない", ha="right", va="top", fontsize=10)
    ax.annotate(f"100人で{t(x)}%", (100, x), (84, 30), arrowprops=dict(arrowstyle="-", color=INK, lw=.9), fontsize=10.5, ha="center"); ax.annotate(f"4人で{t(RULE[4])}%", (4, RULE[4]), (17, 17.6), arrowprops=dict(arrowstyle="-", color=INK, lw=.9), fontsize=10.5, ha="left")
    ax.set(xlim=(0, 103), ylim=(0, 48), xlabel="人数", ylabel="真ん中の値の平均の外れ（%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("似かより0.3では、100人集めても関わりのない4人とほぼ同じ外れ")
    save(fig, "a3489_by_people.png", SRC + "。点は20,000回の平均")

    # 図2：似かよりごとに、100人が何人分か
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); r = [q for q in rows if q["people"] == 100]; y = [q["worth_unrelated_people"] for q in r]
    ax.bar(range(len(r)), y, color=BLUE, width=.58)
    for i, w in enumerate(y): ax.text(i, w + 1, f"{w}人分", ha="center", fontsize=11)
    ax.set_xticks(range(len(r))); ax.set_xticklabels([str(q["alike"]) for q in r]); ax.set(ylim=(0, 70), xlabel="全員どうしの似かより", ylabel="互いに関わりのない何人分か"); ax.set_title("同じ100人でも、わずかな似かよりで何人分かが大きく減る")
    save(fig, "a3489_worth_by_alike.png", "出典：作成者が置いた架空の見当。式の値。外れがいちばん近い人数")

    # 図3：組の中だけ似る場
    fig, ax = plt.subplots(figsize=(9, 4.6)); lab = ["全員が似る", "2組（50人ずつ）", "5組（20人ずつ）", "10組（10人ずつ）", "20組（5人ずつ）", "だれも似ていない"]
    val = [v] + [out["groups"][k]["miss"] for k in ("2", "5", "10", "20")] + [out["main"]["counted_unrelated"]["100"]]; w = [people(v[0])] + [out["groups"][k]["worth_people"] for k in ("2", "5", "10", "20")] + [100]
    for i, (b, n) in enumerate(zip(val, w)):
        ax.barh(i, b[0], height=.6, color=LIGHT if 0 < i < 5 else BLUE if i == 0 else "white", edgecolor=BLUE, hatch="///" if 0 < i < 5 else None, lw=1.4); ax.plot(b[1:], [i, i], color=INK, lw=1.5); ax.text(b[2] + .35, i, f"{t(b[0])}%（{n}人分）", va="center", fontsize=10.5)
    ax.barh(9, 0, color=BLUE, label="全員どうしの似かより0.3"); ax.barh(9, 0, color=LIGHT, edgecolor=BLUE, hatch="///", label="同じ組の中だけ似かより0.3"); ax.barh(9, 0, color="white", edgecolor=BLUE, label="互いに関わりのない人")
    ax.set_yticks(range(6)); ax.set_yticklabels(lab); ax.set(ylim=(5.6, -.6), xlim=(0, 30), xlabel="100人の真ん中の値の平均の外れ（%）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5); ax.set_title("似るのが組の中だけなら、組が多いほど外れは減る")
    save(fig, "a3489_groups.png", SRC + "。20,000回の平均。細い線は95%の幅")


if __name__ == "__main__":
    main()
