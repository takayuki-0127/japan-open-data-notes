"""3830 差しこみ切り3回のあと、残る隣をもっと減らすのは、重ね切りを3回足すのと、差しこみ切りを1回足すのとのどちらで、束の大きさを3枚・6枚・12枚に変えても同じなのか？（札の切り混ぜ）

差しこみ切り3回の山に2通りの手を足し、番号の差が1の2枚が隣にいる組を数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, round_half_up, rng_of, new_decks, riffle, overhand, left_neighbours,
                    mean_band, diff_band, riffle_neighbours, random_neighbours, RUNS, RES, DATA, save, BLUE, ORANGE, PURPLE, GRAY, INK, LIGHT)

NO = 3830
SRC = "出典：作成者が置いた架空のデータ（記事3830）。架空の絵札48枚の山を20,000回ずつ、乱数の種 3830"
PACKS = (3, 6, 12)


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


def seq(seed, part, order, pack=6, runs=RUNS, even=False, **kw):
    """order の順に切った山。R＝差しこみ切り、O＝重ね切り"""
    g = rng_of(seed, part); d = new_decks(runs)
    for c in order:
        d = riffle(d, g, **kw) if c == "R" else overhand(d, g, pack, even)
    return d


def left(*a, **kw):
    return left_neighbours(seq(*a, **kw))


def five(seed, **kw):
    """差しこみ3回のまま・差しこみを1回足す・重ね切りを3回足す（束3・6・12枚）"""
    return [left(seed, 0, "RRR", **kw), left(seed, 1, "RRRR", **kw)] + [left(seed, 2 + i, "RRROOO", p, **kw) for i, p in enumerate(PACKS)]


def close(d):
    """番号の差が1の47組が、それぞれ隣にいるか［回×47］"""
    return np.abs(np.diff(np.argsort(d, 1), axis=1)) == 1


def kept_and_back(part, order, pack):
    """終わりに隣にいる組を、始めから一度も離れなかった組と、離れたあとまた隣になった組に分ける"""
    g = rng_of(NO, part); d = new_decks(); keep = np.ones((RUNS, 47), bool)
    for c in order:
        d = riffle(d, g) if c == "R" else overhand(d, g, pack)
        now = close(d); keep &= now
    return keep.sum(1), (now & ~keep).sum(1)


def slow(order, pack, runs=2000):
    """別の作り：差しこみ切りは1枚ずつ落とし、重ね切りは束を1つずつ重ねる"""
    g = rng_of(NO, 700 + len(order) * 20 + pack); out = []
    for _ in range(runs):
        d = list(range(48))
        for c in order:
            if c == "R":
                n = g.binomial(48, .5); a, b, o = d[:n], d[n:], []
                while a or b:
                    o.append((a if g.random() * (len(a) + len(b)) < len(a) else b).pop(0))
            else:
                o, b = [], [d[0]]
                for x in d[1:]:
                    if g.random() < 1 / pack:
                        o, b = b + o, [x]
                    else:
                        b.append(x)
                o = b + o
            d = o
        out.append(sum(abs(x - y) == 1 for x, y in zip(d, d[1:])))
    return mean_band(out)


def main():
    out = {"field_check": checked(), "random_formula": r4(random_neighbours()), "riffle_formula": {str(k): [r4(v) for v in riffle_neighbours(k)] + [r4(sum(riffle_neighbours(k)))] for k in (2, 3, 4, 5)}}
    names = ("差しこみ3回のまま", "差しこみを1回足す") + tuple(f"重ね切りを3回足す（束{p}枚）" for p in PACKS)
    seeds = [NO * 100 + i for i in range(1, 6)]

    def block(**kw):
        x = five(NO, **kw); re = [five(s, **kw) for s in seeds]
        return {"値": {n: b4(mean_band(v)) for n, v in zip(names, x)}, "作り直し": dict(zip(names, span([[v.mean() for v in r] for r in re]))),
                "差（重ね3回−差しこみ1回）": {str(p): b4(diff_band(v, x[1])) for p, v in zip(PACKS, x[2:])},
                "差の作り直し": {str(p): span([[r[2 + i].mean() - r[1].mean()] for r in re])[0] for i, p in enumerate(PACKS)}}
    out["rules"] = {n: block(**kw) for n, kw in RULES.items()}
    out["even_packs"] = block(even=True)
    main_ = out["rules"]["1枚ずつ落とす（主な場）"]
    # かたまりを少しずつ変える
    steps = {}
    for i, c in enumerate((1, 1.25, 1.5, 1.75, 2, 3)):
        a = left(NO, 400 + 10 * i, "RRRR", clump=c)
        steps[str(c)] = {"差しこみ1回": b4(mean_band(a)), **{f"束{p}枚": b4(mean_band(left(NO, 401 + 10 * i + j, "RRROOO", p, clump=c))) for j, p in enumerate(PACKS)}}
    out["clump_steps"] = steps
    # 足す回数
    times = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10); add = []
    for i, p in ((2, 3), (3, 6), (4, 12)):
        for k in times:
            add.append({"束": p, "足す回数": k, "残る隣": b4(mean_band(left(NO, 20 + 20 * i + k, "RRR" + "O" * k, p)))})
    out["add_more"] = add
    # 順番を変える：重ね切りを先に入れる
    big = 100_000
    b = left(NO, 301, "RRRR", runs=big); a = left(NO, 300, "OOORRR", 3, runs=big)
    first = {"3": b4(mean_band(a)), "差しこみ4回": b4(mean_band(b)), "差（束3枚を先に−差しこみ4回）": b4(diff_band(a, b))}
    re = [(left(s, 300, "OOORRR", 3, runs=big).mean(), left(s, 301, "RRRR", runs=big).mean()) for s in seeds]
    first["作り直し"] = dict(zip(("束3枚を先に", "差しこみ4回", "差"), span([[u, v, u - v] for u, v in re])))
    for i, p in ((1, 6), (2, 12)):
        first[str(p)] = b4(mean_band(left(NO, 10 + i, "OOORRR", p)))
    out["overhand_first"] = first
    # 始めの差しこみの回数を変える
    start = {"2": {"差しこみ1回": b4(mean_band(left(NO, 200, "RRR"))), **{f"束{p}枚": b4(mean_band(left(NO, 201 if p == 6 else 220 + p, "RROOO", p))) for p in PACKS}},
             "4": {"差しこみ1回": b4(mean_band(left(NO, 210, "RRRRR"))), **{f"束{p}枚": b4(mean_band(left(NO, 211 + i, "RRRROOO", p))) for i, p in enumerate(PACKS)}}}
    out["start_other"] = start
    # 離れなかった組と、また隣になった組
    parts = []
    for n, part, order, p in ((names[0], 0, "RRR", 6), (names[1], 1, "RRRR", 6), (names[2], 2, "RRROOO", 3), (names[3], 3, "RRROOO", 6), (names[4], 4, "RRROOO", 12), ("重ね切り3回（束3枚）を先に入れる", 10, "OOORRR", 3)):
        k, back = kept_and_back(part, order, p)
        still = 47 / 2 ** order.count("R") * (1 - 1 / p) ** order.count("O")
        parts.append({"切り方": n, "一度も離れない": b4(mean_band(k)), "また隣になった": b4(mean_band(back)), "切れ目が一度も入らない（式）": r4(still), "合計": r4((k + back).mean())})
    out["kept_and_back"] = parts
    # 差しこみ3回の山で、番号が続く2枚が何枚はなれているか
    d3 = seq(NO, 0, "RRR"); d4 = seq(NO, 1, "RRRR")
    gap = lambda d: np.abs(np.diff(np.argsort(d, 1), axis=1)); g3, g4 = gap(d3), gap(d4)
    apart = [{"何枚はなれ": k, "差しこみ3回": r4((g3 == k).sum(1).mean()), "差しこみ4回": r4((g4 == k).sum(1).mean()), "でたらめな山（式）": r4(2 * (48 - k) / 48)} for k in range(1, 13)]
    out["apart"] = apart
    out["one_by_one"] = {"差しこみ4回": b4(slow("RRRR", 6)), **{f"束{p}枚": b4(slow("RRROOO", p)) for p in PACKS}, "束3枚を先に": b4(slow("OOORRR", 3))}
    dump(out, "a3830_main.json")

    flat = lambda n, b: {n: b[0], n + "_幅の下": b[1], n + "_幅の上": b[2]}
    wcsv(RES / "rules.csv", [{"差しこみ切りの落ち方": n, "足す手": m, **flat("残る隣", v), "作り直しの最小": r["作り直し"][m][0], "作り直しの最大": r["作り直し"][m][1]} for n, r in out["rules"].items() for m, v in r["値"].items()])
    wcsv(RES / "add_more.csv", [{"束の大きさ": r["束"], "足す回数": r["足す回数"], **flat("残る隣", r["残る隣"])} for r in add])
    wcsv(RES / "kept_and_back.csv", [{"切り方": r["切り方"], **flat("一度も離れない", r["一度も離れない"]), **flat("また隣になった", r["また隣になった"]), "切れ目が一度も入らない_式": r["切れ目が一度も入らない（式）"], "合計": r["合計"]} for r in parts])
    wcsv(DATA / "apart.csv", apart)

    # 図1 主な場と、平均2枚ずつかたまる場
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); lab = ["差しこみ\n3回のまま", "差しこみ\n1回足す", "重ね3回\n束3枚", "重ね3回\n束6枚", "重ね3回\n束12枚"]
    for ax, n, c in ((axs[0], "1枚ずつ落とす（主な場）", BLUE), (axs[1], "平均2枚ずつかたまる", PURPLE)):
        v = list(out["rules"][n]["値"].values()); y = [q[0] for q in v]
        ax.bar(range(5), y, .62, color=[LIGHT, c, ORANGE, ORANGE, ORANGE], yerr=yerr(v), ecolor=INK, error_kw=dict(lw=1))
        for i, q in enumerate(y):
            ax.text(i, q + max(y) * .02, show(q), ha="center", fontsize=10)
        ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.2); ax.axhline(y[1], color=c, ls="--", lw=1)
        ax.set_xticks(range(5), lab, fontsize=9.5); ax.set_ylim(0, max(y) * 1.15); ax.set_title(n if c == BLUE else "札が平均2枚ずつかたまって落ちる場合", fontsize=12); ax.set_ylabel("残る隣（組、平均）")
    fig.suptitle("どちらを足すと残る隣が減るかは、札の落ち方で変わる（点線：でたらめな山 1.96組）", fontsize=13); fig.tight_layout()
    save(fig, "a3830_main.png", SRC)

    # 図2 重ね切りを足す回数
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for p, m, ls in ((3, "o", "-"), (6, "s", "--"), (12, "^", "-.")):
        y = [main_["値"][names[0]][0]] + [r["残る隣"][0] for r in add if r["束"] == p]
        ax.plot(range(11), y, ls, marker=m, color=ORANGE, label=f"重ね切りを足す（束{p}枚）")
    ax.axhline(main_["値"][names[1]][0], color=BLUE, lw=1.6, label=f"差しこみ切りを1回足す（{show(main_['値'][names[1]][0])}組）")
    ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.2, label="でたらめな山（式、1.96組）")
    ax.set_xlabel("差しこみ切り3回のあとに足す重ね切りの回数（回）"); ax.set_ylabel("残る隣（組、平均）"); ax.set_ylim(0, 6.5); ax.set_xticks(range(11)); ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0, .0))
    ax.set_title("重ね切りを何回足すと、差しこみ切り1回に並ぶか（1枚ずつ落とす場）")
    save(fig, "a3830_add_more.png", SRC)

    # 図3 離れなかった組と、また隣になった組
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); x = np.arange(6); k = [r["一度も離れない"][0] for r in parts]; w = [r["また隣になった"][0] for r in parts]
    c = [LIGHT, BLUE] + [ORANGE] * 4
    ax.bar(x, k, .6, color=c, edgecolor=INK, lw=.8); ax.bar(x, w, .6, bottom=k, color="white", edgecolor=INK, lw=.8, hatch="///")
    for i in x:
        ax.text(i, k[i] / 2, show(k[i]), ha="center", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1)); ax.text(i, k[i] + w[i] + .08, f"計 {show(k[i] + w[i])}", ha="center", fontsize=9.5)
    ax.bar([0], [0], color=GRAY, edgecolor=INK, label="始めから一度も離れない組（塗り）"); ax.bar([0], [0], color="white", edgecolor=INK, hatch="///", label="離れたあと、また隣になった組（斜線）")
    ax.set_xticks(x, lab + ["重ね3回\n束3枚を先に"], fontsize=9.5); ax.set_ylim(0, 7.4); ax.set_ylabel("残る隣（組、平均）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("小さい束は多く離すが、また隣になる組も多い（1枚ずつ落とす場）")
    save(fig, "a3830_kept_and_back.png", SRC)


if __name__ == "__main__":
    main()
