"""3829 同じ絵が4枚ずつ重なった山を2回・4回だけ差しこみ切りして4人に配ると、同じ絵を3枚以上持つ人は、1枚ずつ順に配るのと12枚ずつまとめて配るのとで、平均何人ずつなのか？（札の切り混ぜ）

同じ山を2通りの配り方で配り、どれか1種類の絵を3枚以上持つ人を4人の中で数える。
"""
import csv
import json
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, round_half_up, rng_of, new_decks, riffle, mean_band, diff_band,
                    RUNS, RES, DATA, save, GREEN, PURPLE, GRAY, INK)

NO = 3829
SRC = "出典：作成者が置いた架空のデータ（記事3829）。架空の絵札48枚の山を20,000回ずつ、乱数の種 3829"


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def r4(v):
    return round_half_up(v, 4)


def b4(band):
    """［値, 幅の下, 幅の上］を小数4桁に"""
    return [r4(v) for v in band]


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows([list(r.values()) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def span(rows):
    """作り直し5通りの最小〜最大（列ごと）"""
    a = np.array(rows); return [[r4(lo), r4(hi)] for lo, hi in zip(a.min(0), a.max(0))]


def yerr(bands):
    a = np.array(bands); return [a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]]


RULES = {"1枚ずつ落とす（主な場）": {}, "平均2枚ずつかたまる": {"clump": 2}, "4対6に分ける": {"half": .4}, "半分は交互に落とす": {"neat": .5}}

TIMES = range(1, 9)            # 切る回数


def people(d, by=1, need=3):
    """上から by 枚ずつ4人に順に配り、同じ絵を need 枚以上持つ人の数。by 1＝1枚ずつ、by 12＝まとめて"""
    t = len(d); who = np.arange(48) // by % 4
    pic = d // 4; best = np.zeros((t, 4), int)
    for p in range(4):
        h = pic[:, who == p]
        best[:, p] = (h[:, :, None] == np.arange(12)).sum(1).max(1)
    return (best >= need).sum(1)


def cuts(seed, most=8, runs=RUNS, part=1, **kw):
    """1〜most 回切った山を順に返す"""
    g = rng_of(seed, part); d = new_decks(runs)
    for k in range(1, most + 1):
        d = riffle(d, g, **kw)
        yield k, d


def slow(times, by, runs=2000):
    """別の作り：札を1枚ずつ落とし、1枚ずつ手わたして数える"""
    g = rng_of(NO, 700 + 10 * times + by); out = []
    for _ in range(runs):
        d = list(range(48))
        for _ in range(times):
            c = g.binomial(48, .5); a, b, o = d[:c], d[c:], []
            while a or b:
                o.append((a if g.random() * (len(a) + len(b)) < len(a) else b).pop(0))
            d = o
        hand = [[] for _ in range(4)]
        for i, x in enumerate(d):
            hand[i // by % 4].append(x // 4)
        out.append(sum(max(Counter(h).values()) >= 3 for h in hand))
    return mean_band(out)


def main():
    out = {"field_check": checked()}
    ran = np.argsort(rng_of(NO, 3).random((RUNS, 48)), 1)
    out["random"] = {f"{n}枚以上": {"1枚ずつ": b4(mean_band(people(ran, 1, n))), "まとめて": b4(mean_band(people(ran, 12, n)))} for n in (3, 4)}
    # 主な値と、切る回数ごと
    by_times, spread, other, deals = [], [], [], []
    for k, d in cuts(NO):
        one, bulk = people(d), people(d, 12)
        by_times.append({"切る回数": k, "1枚ずつ": b4(mean_band(one)), "まとめて": b4(mean_band(bulk)),
                         "差（同じ山どうし）": b4(mean_band(bulk - one)), "差（別々の山とみた幅）": b4(diff_band(bulk, one)),
                         "まとめての方が多い山の%": r4((bulk > one).mean() * 100), "同じ数の山の%": r4((bulk == one).mean() * 100),
                         "1枚ずつの方が多い山の%": r4((bulk < one).mean() * 100)})
        other.append({"切る回数": k, **{f"{n}枚以上_{s}": b4(mean_band(people(d, b, n))) for n in (2, 4) for s, b in (("1枚ずつ", 1), ("まとめて", 12))}})
        if k in (2, 4):
            for p in range(5):
                spread.append({"切る回数": k, "人数": p, "1枚ずつの山": int((one == p).sum()), "まとめての山": int((bulk == p).sum()), "でたらめな山": int((people(ran) == p).sum())})
            for b in (1, 2, 3, 4, 6, 12):
                deals.append({"切る回数": k, "何枚ずつ配るか": b, "人数": b4(mean_band(people(d, b)))})
    out["by_times"] = by_times; out["other_lines"] = other; out["deal_by"] = deals
    out["deal_by_random"] = {str(b): b4(mean_band(people(ran, b))) for b in (1, 2, 3, 4, 6, 12)}
    # 切り方の決まりを変える（1〜8回）
    rules = {}
    for n, kw in RULES.items():
        rules[n] = [{"切る回数": k, "1枚ずつ": b4(mean_band(people(d))), "まとめて": b4(mean_band(people(d, 12))),
                     "差": b4(mean_band(people(d, 12) - people(d)))} for k, d in cuts(NO, **kw)]
    out["rules"] = rules
    steps = {}
    for i, (key, vals) in enumerate((("clump", (1.25, 1.5, 2, 3)), ("neat", (.1, .2, .3, .4, .5)))):
        for v in vals:
            for k, d in cuts(NO, 4, **{key: v}):
                pass
            steps[f"{key}{v}"] = {"1枚ずつ": b4(mean_band(people(d))), "まとめて": b4(mean_band(people(d, 12))), "差": b4(mean_band(people(d, 12) - people(d)))}
    out["four_cuts_steps"] = steps
    # 作り直し5通り
    def four(seed, **kw):
        r = []
        for k, d in cuts(seed, 4, **kw):
            if k in (2, 4):
                r += [people(d).mean(), people(d, 12).mean()]
        return r
    names = ("2回_1枚ずつ", "2回_まとめて", "4回_1枚ずつ", "4回_まとめて")
    seeds = [NO * 100 + i for i in range(1, 6)]
    out["remake"] = {n: dict(zip(names, span([four(s, **kw) for s in seeds]))) for n, kw in RULES.items() if n != "4対6に分ける"}
    out["remake_diff_by_times"] = {str(k): v for k, v in zip(TIMES, span([[(people(d, 12) - people(d)).mean() for _, d in cuts(s)] for s in seeds]))}
    out["remake_diff_four_cuts"] = {f"neat{v}": span([[r[3] - r[2]] for r in (four(s, neat=v) for s in seeds)])[0] for v in (.1, .2)}
    out["one_by_one"] = {f"{k}回_{b}枚ずつ": b4(slow(k, b)) for k in (2, 4) for b in (1, 12)}
    dump(out, "a3829_main.json")

    flat = lambda n, b: {n: b[0], n + "_幅の下": b[1], n + "_幅の上": b[2]}
    wcsv(RES / "by_times.csv", [{"切る回数": r["切る回数"], **flat("1枚ずつ", r["1枚ずつ"]), **flat("まとめて", r["まとめて"]), **flat("差", r["差（同じ山どうし）"])} for r in by_times])
    wcsv(RES / "rules.csv", [{"切り方": n, "切る回数": r["切る回数"], **flat("1枚ずつ", r["1枚ずつ"]), **flat("まとめて", r["まとめて"]), **flat("差", r["差"])} for n, x in rules.items() for r in x])
    wcsv(DATA / "people_counts.csv", spread)

    # 図1 切る回数ごと
    rnd = out["random"]["3枚以上"]["1枚ずつ"][0]
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); x = np.arange(9)
    a = [0] + [r["1枚ずつ"][0] for r in by_times]; b = [4] + [r["まとめて"][0] for r in by_times]
    ax.bar(x - .2, a, .38, color=GREEN, label="1枚ずつ順に配る"); ax.bar(x + .2, b, .38, facecolor="white", edgecolor=GREEN, lw=1.6, label="12枚ずつまとめて配る")
    for i in x:
        box = dict(fc="white", ec="none", pad=.6)
        ax.text(i - .2, a[i] + .07, show(a[i]), ha="center", fontsize=8.5, bbox=box); ax.text(i + .2, b[i] + .07, show(b[i]), ha="center", fontsize=8.5, bbox=box)
    ax.axhline(rnd, color=INK, ls=":", lw=1.3, label=f"でたらめな山（{show(rnd)}人）")
    ax.set_xticks(x, [f"{i}回" for i in x]); ax.set_xlabel("差しこみ切りの回数（0回は切らずに配る）"); ax.set_ylabel("同じ絵を3枚以上持つ人（4人の中の平均、人）")
    ax.set_ylim(0, 4.7); ax.legend(frameon=False, loc="upper right"); ax.set_title("切り足りない山では、配り方で人数が分かれる（1枚ずつ落とす場）")
    save(fig, "a3829_by_times.png", SRC)

    # 図2 切り方の決まりを変えた4回目までの線
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for ax, (n, c) in zip(axs, (("1枚ずつ落とす（主な場）", GREEN), ("平均2枚ずつかたまる", PURPLE), ("半分は交互に落とす", GRAY))):
        r = rules[n]; k = [v["切る回数"] for v in r]
        ax.plot(k, [v["1枚ずつ"][0] for v in r], "-o", color=c, label="1枚ずつ順に配る")
        ax.plot(k, [v["まとめて"][0] for v in r], "--o", color=c, mfc="white", label="12枚ずつまとめて配る")
        ax.axhline(rnd, color=INK, ls=":", lw=1.2, label="でたらめな山"); ax.set_title(n, fontsize=12); ax.set_xlabel("差しこみ切りの回数（回）"); ax.set_xticks(k)
        v = r[3]; hi, lo = ("まとめて", "1枚ずつ") if v["まとめて"][0] > v["1枚ずつ"][0] else ("1枚ずつ", "まとめて")
        ax.annotate(show(v[hi][0]), (4, v[hi][0]), (4.1, v[hi][0] + .22), fontsize=9); ax.annotate(show(v[lo][0]), (4, v[lo][0]), (4.0, v[lo][0] - .34), fontsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    axs[0].set_ylim(0, 4.9); axs[0].set_ylabel("同じ絵を3枚以上持つ人（平均、人）")
    fig.suptitle("札の落ち方を変えると、差の大きさも向きも変わる（数字は4回切ったとき）", fontsize=13); fig.tight_layout()
    save(fig, "a3829_rules.png", SRC)

    # 図3 何枚ずつ配るか
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); bs = (1, 2, 3, 4, 6, 12); x = np.arange(6)
    for k, off, st in ((2, -.2, dict(color=GREEN)), (4, .2, dict(facecolor="white", edgecolor=GREEN, lw=1.6, hatch="//"))):
        v = [r["人数"] for r in deals if r["切る回数"] == k]
        ax.bar(x + off, [q[0] for q in v], .38, label=f"{k}回切った山", **st)
        for i, q in enumerate(v):
            ax.text(i + off, q[0] + .07, show(q[0]), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axhline(rnd, color=INK, ls=":", lw=1.3, label=f"でたらめな山（{show(rnd)}人）")
    ax.set_xticks(x, [f"{b}枚ずつ" for b in bs]); ax.set_xlabel("1人に続けて渡す枚数"); ax.set_ylabel("同じ絵を3枚以上持つ人（平均、人）"); ax.set_ylim(0, 4.6)
    ax.legend(frameon=False, loc="upper left"); ax.set_title("続けて渡す枚数を増やすと、2回切った山では人数が大きく変わる")
    save(fig, "a3829_deal_by.png", SRC)


if __name__ == "__main__":
    main()
