"""3836 札を24・48・96・192枚と増やすと、残る隣が枚数の1割以下になるまでの回数は、差しこみ切りと重ね切りで何倍になるか（札の切り混ぜ）

重ね切りの束は枚数の8分の1を主にし、枚数に比例させない置き方も並べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (left_neighbours, new_decks, rng_of, mean_band, ratio_band, share_band, q_inv, times_until, random_neighbours, riffle, overhand, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK)

NO = 3836
SIZES = (24, 48, 96, 192)
RUNS_OF = {24: 20_000, 48: 20_000, 96: 10_000, 192: 4_000}
SRC = f"出典：作成者が置いた架空の絵札（記事{NO}）。"


def band(b, nd=4):
    """(値, 幅の下, 幅の上) を四捨五入"""
    return [round_half_up(v, nd) for v in b]


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows(list(r.values()) for r in rows)


def packs(rule):
    """重ね切り。rule：枚数から束の大きさを決める式"""
    return lambda n: (lambda d, g: overhand(d, g, rule(n)))


def riffles(**kw):
    return lambda n: (lambda d, g: riffle(d, g, **kw))


HOWS = {"差しこみ切り": riffles(), "重ね切り（束が枚数の8分の1）": packs(lambda n: n / 8), "重ね切り（束6枚のまま）": packs(lambda n: 6)}


def tries(cut, seed, part, line, runs=RUNS_OF, most=2000):
    """枚数ごとの、残る隣が line(枚数) 組以下になるまでの回数"""
    return [times_until(rng_of(seed, part + i), cut(n), lambda d, n=n: left_neighbours(d) <= line(n), runs[n], n, most) for i, n in enumerate(SIZES)]


def tenth(n):
    return .1 * n


def line_row(name, x):
    r = {"way": name}
    for n, v in zip(SIZES, x):
        b = band(mean_band(v)); r |= {f"cards_{n}": b[0], f"low_{n}": b[1], f"high_{n}": b[2]}
    b = band(ratio_band(x[3], x[0])); return r | {"ratio_192_24": b[0], "ratio_low": b[1], "ratio_high": b[2]}


def by_hand(n, way, runs, part):
    """別の作り：1枚ずつ・1束ずつ動かす"""
    g = rng_of(NO, part); out = []
    for _ in range(runs):
        d, k = list(range(n)), 0
        while True:
            if way == "riffle":
                c = g.binomial(n, .5); a, b = d[:c], d[c:]; o = []
                while a or b:
                    s = a if g.random() * (len(a) + len(b)) < len(a) else b; o.append(s.pop(0))
                d = o
            else:
                o, b = [], [d[0]]
                for x in d[1:]:
                    if g.random() < way(n):
                        o, b = b + o, [x]
                    else:
                        b.append(x)
                d = b + o
            k += 1
            if sum(abs(x - y) == 1 for x, y in zip(d, d[1:])) <= .1 * n:
                break
        out.append(k)
    return np.array(out)


def main():
    quarter = {n: max(v // 4, 500) for n, v in RUNS_OF.items()}; five = {24: 5000, 48: 5000, 96: 5000, 192: 2000}
    res = {n: tries(c, NO, 10 * j, tenth) for j, (n, c) in enumerate(HOWS.items())}
    rows = [line_row(n, x) for n, x in res.items()]
    out = {"lines": [{"cards": n, "line_pairs": int(tenth(n)), "random_deck_mean_formula": round_half_up(random_neighbours(n), 4)} for n in SIZES],
           "main": [{**r, "p10_p90": [[int(q_inv(v, .1)), int(q_inv(v, .9))] for v in res[r["way"]]]} for r in rows]}
    re = []
    for s in range(1, 6):
        for j, (n, c) in enumerate(HOWS.items()):
            r = line_row(n, tries(c, NO * 100 + s, 10 * j, tenth)); re.append({"seed": NO * 100 + s, "way": n, **{k: r[k] for k in ("cards_24", "cards_48", "cards_96", "cards_192", "ratio_192_24")}})
    out["remake"] = [{"way": n, **{k: [min(r[k] for r in re if r["way"] == n), max(r[k] for r in re if r["way"] == n)] for k in ("cards_24", "cards_48", "cards_96", "cards_192", "ratio_192_24")}} for n in HOWS]
    out["cards_192_runs_8000"] = [{"way": n, "cuts": band(mean_band(times_until(rng_of(NO, 200 + j), c(192), lambda d: left_neighbours(d) <= 19.2, 8000, 192)))} for j, (n, c) in enumerate(HOWS.items())]
    other = rows[1:] + [line_row(n, tries(packs(f), NO, p, tenth, quarter)) for n, f, p in (("束が枚数の4分の1", lambda n: n / 4, 300), ("束が枚数の16分の1", lambda n: n / 16, 310), ("束が枚数の平方根", lambda n: n ** .5, 320), ("束3枚のまま", lambda n: 3, 330), ("束12枚のまま", lambda n: 12, 340))]
    drops = [rows[0]] + [line_row(n, tries(riffles(**kw), NO, 0, tenth, quarter)) for n, kw in (("平均2枚ずつかたまる", {"clump": 2}), ("4対6に分ける", {"half": .4}), ("半分は交互に落とす", {"neat": .5}))]
    drops.append(line_row("かたまりが枚数の24分の1", tries(lambda n: (lambda d, g: riffle(d, g, clump=n / 24)), NO, 350, tenth, quarter)))
    lines = []
    for name, f, runs, p in (("枚数の1割以下（主な線）", tenth, None, 0), ("枚数の2割以下", lambda n: .2 * n, quarter, 400), ("枚数によらず5組以下", lambda n: 5, five, 70), ("でたらめな山の平均＋枚数の1割以下", lambda n: random_neighbours(n) + .1 * n, quarter, 500)):
        for j, (n, c) in enumerate(HOWS.items()):
            lines.append({"line": name, **(rows[j] if runs is None else line_row(n, tries(c, NO, p + 10 * j, f, runs)))})
    k = lambda pack: np.log(10) / -np.log(1 - 1 / pack)
    out["guess_formula_no_cut_pairs"] = {"差しこみ切り": round_half_up(np.log(10) / np.log(2), 4), "重ね切り（束が枚数の8分の1）": [round_half_up(k(n / 8), 4) for n in SIZES], "重ね切り（束6枚のまま）": round_half_up(k(6), 4)}
    rnd = [np.argsort(rng_of(NO, 90).random((20000, n)), 1) for n in SIZES]
    out["random_deck_within_line_pct"] = [{"cards": n, "pct": band(share_band(left_neighbours(d) <= tenth(n)))} for n, d in zip(SIZES, rnd)]
    out["other_way"] = [{"way": w, "cards": n, "cuts": band(mean_band(by_hand(n, f, r, 900 + i)))} for i, (w, n, f, r) in enumerate((("差しこみ切り", 24, "riffle", 2000), ("差しこみ切り", 192, "riffle", 400), ("重ね切り（束が枚数の8分の1）", 24, lambda n: 8 / n, 1500), ("重ね切り（束が枚数の8分の1）", 192, lambda n: 8 / n, 200)))]
    out |= {"packs": other, "drops": drops, "lines_changed": lines}
    dump(out)
    wcsv(RES / "main.csv", rows); wcsv(RES / "packs.csv", other); wcsv(RES / "drops.csv", drops); wcsv(RES / "lines_changed.csv", lines); wcsv(RES / "remake.csv", re)
    wcsv(DATA / "cuts_counts.csv", [{"way": w, "cards": n, "cuts": int(c), "decks": int((v == c).sum())} for w, x in res.items() for n, v in zip(SIZES, x) for c in np.unique(v)])

    def lines_of(ax, sets):
        for r, c, ls, mk, face, lb in sets:
            ax.plot(SIZES, [r[f"cards_{n}"] for n in SIZES], color=c, ls=ls, marker=mk, mfc=face, lw=1.7, ms=6.5, label=lb)
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off(); ax.set_xlabel("札の枚数（枚）")
    three = [(BLUE, "-", "o", BLUE), (ORANGE, "-", "s", ORANGE), (ORANGE, "--", "s", "white")]
    # ---- 図1：主な答え ----
    fig, ax = plt.subplots(figsize=(8.5, 4.7)); lines_of(ax, [(r, *s, r["way"]) for r, s in zip(rows, three)])
    for r in rows:
        for n in SIZES:
            if not (r is rows[2] and n == 48):
                ax.annotate(f'{r[f"cards_{n}"]:.1f}', (n, r[f"cards_{n}"]), (0, 8), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    ax.set_ylim(0, 62); ax.set_xlim(21, 220); ax.set_ylabel("残る隣が1割以下になるまでの平均（回）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("枚数を増やしたときの、切る回数")
    save(fig, f"a{NO}_by_cards.png", SRC + "線は枚数の1割（2・4・9・19組以下）")

    # ---- 図2：線の取り方 ----
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw={"wspace": .25})
    for ax, nm, t in zip(axs, ("枚数の1割以下（主な線）", "枚数の2割以下", "枚数によらず5組以下"), ("枚数の1割以下（主な線）", "枚数の2割以下", "枚数によらず5組以下")):
        rr = [r for r in lines if r["line"] == nm]; lines_of(ax, [(r, *s, r["way"]) for r, s in zip(rr, three)]); ax.set_ylim(0, 100); ax.set_xlim(21, 250); ax.set_title(t, fontsize=12)
        ys = sorted(((r["cards_192"], r["ratio_192_24"]) for r in rr)); last = -99
        for y, q in ys:
            yy = max(y, last + 6); last = yy; ax.text(205, yy, f"{q:.1f}倍", va="center", fontsize=9.5)
        ax.set_xlim(21, 310)
    axs[0].set_ylabel("線に入るまでの平均（回）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, f"a{NO}_lines.png", SRC + "右の数字は192枚の回数÷24枚の回数", y=-.03)

    # ---- 図3：束とかたまりの決め方 ----
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"wspace": .5})
    for ax, rr, tt in ((axs[0], [other[2], other[0], other[3], other[4], other[1], other[5], other[6]], "重ね切り：束の大きさの決め方"), (axs[1], drops, "差しこみ切り：札の落とし方")):
        y = np.arange(len(rr))[::-1]
        for yy, r in zip(y, rr):
            w = r["way"]; c = ORANGE if "重ね" in w or "束" in w else BLUE if w == "差しこみ切り" else PURPLE if "かたま" in w else GRAY; fill = "重ね" in w or not "束" in w
            ax.barh(yy, r["ratio_192_24"], .6, color=c if fill else "white", ec=c, lw=1.4); ax.text(max(r["ratio_192_24"], 1) + .12, yy, f'{r["ratio_192_24"]:.2f}倍（{r["cards_24"]:.1f}→{r["cards_192"]:.1f}回）', va="center", fontsize=9)
        ax.axvline(1, color=INK, ls="-", lw=.8); ax.set_yticks(y); ax.set_yticklabels([{"重ね切り（束が枚数の8分の1）": "束が枚数の8分の1（主な場）", "重ね切り（束6枚のまま）": "束6枚のまま（主な比べ）", "差しこみ切り": "1枚ずつ落とす（主な場）"}.get(r["way"], r["way"]) for r in rr], fontsize=9.5)
        ax.set_xlabel("192枚の回数÷24枚の回数（倍）"); ax.set_title(tt, fontsize=12); ax.set_xlim(0, max(r["ratio_192_24"] for r in rr) * 1.6)
    save(fig, f"a{NO}_packs_and_drops.png", SRC + "線は枚数の1割", y=-.03)


if __name__ == "__main__":
    main()
