"""3792 40枚のうち10枚をでたらめになくすと、残る組は柄が20種類・5種類・1種類で何組ずつか（靴下の片割れ）"""
import csv, json
from collections import Counter
from math import comb
from common import *

ARTICLE = 3792
SRC = "出典：作成者が置いた架空の靴下（乱数の種 3789）"
KINDS = (20, 5, 1)
LOOK = {20: dict(color=BLUE), 5: dict(color=ORANGE), 1: dict(facecolor="white", edgecolor=ORANGE, linewidth=1.8)}


def fs(k):
    """場の種：主な場は 3789、作り直しは 378901〜378905"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "band_low": lo, "band_high": hi}


def spread(v):
    """回ごとの幅：10%点・真ん中・90%点と、いちばん小さい値・大きい値"""
    v = np.asarray(v)
    return {"q10": int(q_inv(v, .1)), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "min": int(v.min()), "max": int(v.max())}


def place(main, again):
    """主な値が、作り直し5通りのいちばん小さい値〜大きい値のどこにあるか"""
    lo, hi = min(again), max(again)
    return {"main": main, "remake_values": again, "remake_min": lo, "remake_max": hi, "place": "下に外れる" if main < lo else "上に外れる" if main > hi else "範囲の中"}


def write_csv(path, rows):
    """小数は四捨五入で4桁。名前にコンマが入れば引用符で囲む"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([round_half_up(x, 4) if isinstance(x, float) else x for x in r.values()])


def write_json(path, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def whisker(ax, x, b):
    ax.plot([x, x], [b["band_low"], b["band_high"]], color=INK, lw=1.2)


def formula(kinds, lost):
    """残る組の平均（式）。1つの柄の m 枚から i 枚残る確からしさ×(i÷2 の切り捨て) を足し、柄の数を掛ける"""
    m = 40 // kinds
    return kinds * sum(comb(m, i) * comb(40 - m, 40 - lost - i) / comb(40, lost) * (i // 2) for i in range(m + 1) if 40 - lost - i >= 0)


def both_gone(j, lost=10):
    """全部違う柄で、なくした lost 枚の中に、2枚そろった組がちょうど j 組ある確からしさ（式）"""
    one = lost - 2 * j
    return comb(20, j) * comb(20 - j, one) * 2 ** one / comb(40, lost)


def uneven(weight, seed):
    """なくなりやすさ weight［靴下の番号］に比例して1枚ずつなくしていくときの、なくなる順"""
    return np.argsort(-np.log(np.random.default_rng([seed, 1]).random((RUNS, 40))) / weight, axis=1)


def by_hand(order, kinds, runs=300):
    """別の作り：1回ずつ、残った靴下を柄ごとに数える"""
    return [sum(v // 2 for v in Counter(s // 2 % kinds for s in row[10:]).values()) for row in order[:runs].tolist()]


def main():
    out = {}; o = draw_order(); left = {n: pairs_left(o, 10, n) for n in KINDS}; again = {n: [float(pairs_left(draw_order(fs(k)), 10, n).mean()) for k in range(1, 6)] for n in KINDS}
    out["main"] = {n: {**band(v), "formula": formula(n, 10), **spread(v), "no_partner": float(30 - 2 * v.mean()), "no_partner_formula": 30 - 2 * formula(n, 10)} for n, v in left.items()}
    out["remake"] = {n: place(float(left[n].mean()), again[n]) for n in KINDS}
    out["formula"] = {L: {n: formula(n, L) for n in (20, 10, 5, 2, 1)} for L in (5, 10, 20)}
    out["pairs_pct"] = {n: {k: float((left[n] == k).mean() * 100) for k in range(10, 16)} for n in KINDS}
    out["pairs_pct_formula_20kinds"] = {10 + j: both_gone(j) * 100 for j in range(6)}
    out["both_gone_mean_formula"] = sum(j * both_gone(j) for j in range(6))
    gone = np.sort(o[:, :10] // 2, axis=1); two = (gone[:, 1:] == gone[:, :-1]).sum(1); out["pairs_equal_10_plus_both_gone"] = bool((left[20] == 10 + two).all()); out["both_gone_mean"] = float(two.mean())
    out["by_hand_same"] = {n: by_hand(o, n) == left[n][:300].tolist() for n in KINDS}
    half, side = np.where(np.arange(40) < 20, 3., 1.), np.where(np.arange(40) % 2, 3., 1.)
    how = {"どれも同じなくなりやすさ（主な場）": o, "半分の組だけ3倍なくなりやすい": uneven(half, ARTICLE), "どの組も片方だけ3倍なくなりやすい": uneven(side, ARTICLE), "相手とかたまってなくなる（強さ0.6）": draw_order(near=.6),
           "いつも2枚そろってなくなる": draw_order(near=1.), "いつも別々の組から1枚ずつなくなる": draw_order(left_first=True)}
    out["how"] = {name: {n: band(pairs_left(q, 10, n)) for n in KINDS} for name, q in how.items()}
    hr = {}
    for name, w in (("半分の組だけ3倍なくなりやすい", half), ("どの組も片方だけ3倍なくなりやすい", side)):
        hr[name] = {n: place(out["how"][name][n]["mean"], [float(pairs_left(uneven(w, ARTICLE * 100 + k), 10, n).mean()) for k in range(1, 6)]) for n in (20, 5)}
    hr["相手とかたまってなくなる（強さ0.6）"] = {n: place(out["how"]["相手とかたまってなくなる（強さ0.6）"][n]["mean"], [float(pairs_left(draw_order(fs(k), near=.6), 10, n).mean()) for k in range(1, 6)]) for n in (20, 5)}
    out["how_remake"] = hr
    write_json(RES / "a3792_main.json", out)
    write_csv(RES / "by_lost.csv", [{"lost": L, **{f"pairs_{n}_kinds": v[n] for n in v}} for L, v in out["formula"].items()])
    write_csv(RES / "how_lost.csv", [{"how": name, **{f"pairs_{n}_kinds": v[n]["mean"] for n in KINDS}} for name, v in out["how"].items()])
    write_csv(DATA / "pairs_counts.csv", [{"kinds": n, "pairs": k, "runs": int((left[n] == k).sum())} for n in KINDS for k in range(10, 16)])

    # 図1：残る組と、相手のない靴下
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for i, n in enumerate(KINDS):
        b = out["main"][n]; axes[0].bar(i, b["mean"], width=.55, **LOOK[n]); whisker(axes[0], i, b); axes[0].text(i, b["mean"] + .4, f"{r1(b['mean'])}組", ha="center"); axes[0].plot([i - .36, i + .36], [b["formula"]] * 2, ":", color=INK, lw=1.8, label="式の値" if i == 0 else None)
        axes[1].bar(i, b["no_partner"], width=.55, color=GREEN, label="相手のない靴下" if i == 0 else None); axes[1].text(i, b["no_partner"] + .2, f"{r1(b['no_partner'])}枚", ha="center")
    for ax in axes:
        ax.set_xticks(range(3), [f"{n}種類" for n in KINDS]); ax.legend(frameon=False, loc="upper left" if ax is axes[0] else "upper right")
    axes[0].set_ylim(0, 18.5); axes[0].set_yticks(range(0, 16, 5)); axes[0].set_ylabel("残る組（組）"); axes[0].set_title("残る組"); axes[1].set_ylim(0, 9.5); axes[1].set_ylabel("相手のない靴下（枚）"); axes[1].set_title("残った30枚のうち、相手のない靴下"); fig.tight_layout(); save(fig, "a3792_pairs_left.png", SRC + "。10枚をでたらめになくした20,000回の平均")

    # 図2：回ごとの散らばり
    fig, ax = plt.subplots(figsize=(7.8, 4.3)); k = np.arange(10, 16)
    for j, n in enumerate(KINDS):
        v = [out["pairs_pct"][n][i] for i in k]; v = np.array(v); ax.bar((k + (j - 1) * .28)[v > 0], v[v > 0], width=.25, label=f"{n}種類", **LOOK[n])
        for a, y in zip(k, v):
            if y >= .05:
                ax.text(a + (j - 1) * .28, y + 1.5, r1(y), ha="center", fontsize=8.5)
    ax.set_xticks(k, [f"{i}組" for i in k]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("残る組"); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("10枚なくしたあとに残る組の、回ごとの割合"); save(fig, "a3792_spread.png", SRC + "。20,000回。0.05%より少ない所は数字を省いた")

    # 図3：なくなり方
    fig, ax = plt.subplots(figsize=(9, 4.6)); names = list(how); y = np.arange(len(names))[::-1]
    for i, name in zip(y, names):
        v = out["how"][name]; edge = name.startswith("いつも"); ax.plot([v[20]["mean"], v[5]["mean"]], [i, i], color=GRAY, lw=1.2, zorder=1)
        ax.scatter(v[20]["mean"], i, s=75, color=BLUE, zorder=3, label="20種類" if i == y[0] else None); ax.scatter(v[5]["mean"], i, s=170 if edge else 75, color=ORANGE, zorder=2, label="5種類" if i == y[0] else None)
        same = abs(v[20]["mean"] - v[5]["mean"]) < .05
        ax.text(v[20]["mean"] - (.13 if not same else .2), i, r1(v[20]["mean"]), ha="right", va="center", fontsize=9.5, color=BROWN if edge else INK)
        if not same:
            ax.text(v[5]["mean"] + .13, i, r1(v[5]["mean"]), ha="left", va="center", fontsize=9.5)
    ax.axvline(15, color=INK, ls=":", lw=1.6, label="1種類（いつも15組）"); ax.set_yticks(y, names); ax.set_xlim(9.2, 15.6); ax.set_ylim(-.6, 6.4); ax.set_xlabel("残る組の平均（組。軸は9.2組から）"); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9.5); ax.set_title("同じ10枚でも、なくなり方で残る組は変わる"); save(fig, "a3792_how_lost.png", SRC[:-1] + "・3792）。それぞれ20,000回の平均")


if __name__ == "__main__":
    main()
