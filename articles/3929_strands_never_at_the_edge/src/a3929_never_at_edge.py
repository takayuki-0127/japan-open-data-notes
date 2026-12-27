"""3929 でたらめに組んだひもで、一度も端に来ない糸の本数と、いちばん長く端にいた糸の割合"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
R = lambda *k: np.random.default_rng(list(k))


def band(x, k=1.0):
    """平均と、平均±1.96×標準誤差"""
    x = np.asarray(x, float) * k; e = 1.96 * x.std(ddof=1) / len(x) ** 0.5
    return [r4(x.mean()), r4(x.mean() - e), r4(x.mean() + e)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(no, obj):
    got = rounded(field_check())
    obj = {"no": no, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{no}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
NO, MS = 3929, (30, 60, 120)
SRC = f"作成者が置いた架空のデータ（記事{NO}、共通の場の乱数の種 {FIELD_SEED}）"


def ends(h, m, left_only=False):
    """m 手までの並び（始めも入れて m＋1 個）で、端にいたか。返り値：来なかった糸の本数、いちばん長い糸の%、[ひも, 糸] の端にいた割合"""
    w = places(h[:, :m + 1]); n = h.shape[2]
    e = (w == 0) if left_only else (w == 0) | (w == n - 1)
    s = e.mean(axis=1)
    return (~e.any(axis=1)).sum(axis=1), 100 * s.max(axis=1), 100 * s


def never(n, ms, left_only=False):
    """足し算：1本だけの場所を追い、端に来たら外す。始めの場所ごとに、m 手まで端に来ない割合"""
    edge = [0] if left_only else [0, n - 1]
    p = np.eye(n); p[:, edge] = 0; out = {}
    for t in range(1, max(ms) + 1):
        q = np.zeros_like(p)
        for i in range(n):
            k = (i > 0) + (i < n - 1)
            q[:, i] += p[:, i] * (n - 1 - k) / (n - 1)
            if i > 0: q[:, i - 1] += p[:, i] / (n - 1)
            if i < n - 1: q[:, i + 1] += p[:, i] / (n - 1)
        q[:, edge] = 0; p = q
        if t in ms: out[t] = p.sum(axis=1)
    return out


def main():
    h = make_field()[1]; ex = never(7, MS); main_, hist = {}, {}
    for m in MS:
        a, b, s = ends(h, m); hist[m] = b
        top = s.max(axis=1, keepdims=True); began = ((s == top)[:, [0, 6]]).any(axis=1)
        main_[m] = {"never_count": r4(ex[m].sum()), "never_drawn": band(a), "none_left_pct": band(a == 0, 100), "longest_pct": band(b),
                    "longest_p10_p90": [r4(q_inv(b, q)) for q in (.1, .9)], "never_pct_by_start": [r4(100 * v) for v in ex[m]],
                    "longest_began_at_edge_pct": band(began, 100), "mean_edge_pct_by_start": [r4(v) for v in s.mean(axis=0)]}
    redo = []
    for s in range(1, 6):
        g = make_field((NO, s), runs=5000, moves=120)[1]
        redo.append({m: [r4(v.mean()) for v in ends(g, m)[:2]] for m in MS})
    big = {m: [] for m in MS}
    for s in range(11, 16):
        g = make_field((NO, s), runs=20_000, moves=120)[1]
        for m in MS: big[m].append(ends(g, m)[1])
    big = {m: band(np.concatenate(v)) for m, v in big.items()}
    vary = {}
    for name, n, runs, seed, nr in (("5本", 5, 10_000, 5, False), ("9本", 9, 10_000, 9, False), ("7本・同じ場所を続けない", 7, 20_000, 9, True)):
        g = weave(draw_spots(R(NO, seed), n, runs, 120, nr), n)
        e = None if nr else never(n, MS)
        vary[name] = {m: {"never_drawn": band(ends(g, m)[0]), "never_count": None if nr else r4(e[m].sum()), "longest_pct": band(ends(g, m)[1])} for m in MS}
    lo = never(7, MS, True)
    left = {m: {"never_count": r4(lo[m].sum()), "never_drawn": band(ends(h, m, True)[0]), "longest_pct": band(ends(h, m, True)[1])} for m in MS}
    rule = {m: dict(zip(("never", "longest_pct"), [float(r4(v[0])) for v in ends(rule_lines(7, m)[None], m)[:2]])) for m in (10, 20, 30, 40, 60, 120)}
    dump(NO, {"main": main_, "redo_5000": redo, "longest_100000": big, "vary": vary, "left_edge_only": left, "rule": rule, "equal_share_pct": r4(200 / 7)})
    curve = {n: never(n, tuple(range(1, 121))) for n in (5, 7, 9)}
    write_csv(DATA / "never_by_moves.csv", ["手数", "5本のひもで端に来ない糸（本）", "7本", "9本"], [[t] + [r4(curve[n][t].sum()) for n in (5, 7, 9)] for t in range(1, 121)])
    write_csv(RES / "by_way.csv", ["組み方", "手数", "端に来ない糸（本）", "本数の幅の下", "本数の幅の上", "いちばん長い糸の%", "%の幅の下", "%の幅の上"],
              [["7本・主な場", m, *main_[m]["never_drawn"], *main_[m]["longest_pct"]] for m in MS] +
              [[k, m, *v[m]["never_drawn"], *v[m]["longest_pct"]] for k, v in vary.items() for m in MS] +
              [["7本・左端だけを端と数える", m, *left[m]["never_drawn"], *left[m]["longest_pct"]] for m in MS] +
              [["7本・決まりどおり（1手で3回越す）", m, v["never"], "", "", v["longest_pct"], "", ""] for m, v in rule.items()])

    # 図1：糸の道の例
    a, b, s = ends(h, 30); k = int(np.argmax((a == 1) & (np.abs(b - 67.7419) < 1.7)))
    w = places(h[k, :31]); long_, none = int(np.argmax(s[k])), int(np.argmin(s[k]))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for y in (0, 6): ax.axhspan(y - .3, y + .3, color=LIGHT, alpha=.35, lw=0)
    for i in range(7):
        if i not in (long_, none): ax.plot(range(31), w[:, i], color=LIGHT, lw=2)
    ax.plot(range(31), w[:, long_], color=INK, lw=3.2, label=f"いちばん長く端にいた糸（{t1(s[k, long_])}%）"); ax.plot(range(31), w[:, none], color=INK, lw=2.4, ls="--", label="一度も端に来ない糸")
    ax.set_yticks(range(7)); ax.set_yticklabels(["左端", 1, 2, 3, 4, 5, "右端"]); ax.set_ylim(6.6, -.6); ax.set_xlabel("手数（1手＝となりどうしを1回越す）"); ax.set_ylabel("糸のいる場所")
    ax.set_title("30手の間、1本は端に長くいて、1本は端に来ない"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    save(fig, f"a{NO}_paths.png", SRC + "。端に来ない糸が1本で、いちばん長い糸の割合が平均に近いひもを、引いた順に見て初めの1本を選んだ", y=-.1)

    # 図2：端に来ない糸の減り方
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for n, ls in ((9, "--"), (7, "-"), (5, ":")):
        v = [n - 2] + [curve[n][t].sum() for t in range(1, 121)]; ax.plot(range(121), v, color=BLUE, ls=ls, lw=3 if n == 7 else 2, label=f"{n}本のひも")
        for t in MS:
            if n > 5: ax.plot(t, v[t], "o", color=BLUE, ms=6); ax.text(t + 1.5, v[t] + .14, f"{t1(v[t], 2)}本", fontsize=10)
    ax.set_xlim(0, 130); ax.set_ylim(0, 7.3); ax.set_xlabel("手数（1手＝となりどうしを1回越す）"); ax.set_ylabel("一度も端に来ない糸（平均、本）"); ax.legend(frameon=False)
    ax.set_title("端に来ない糸は手数とともに減り、本数が多いほど長く残る"); save(fig, f"a{NO}_never_by_moves.png", SRC + "。線は足し算の値で、散らばりの幅はない")

    # 図3：いちばん長く端にいた糸の割合の分かれ方
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True); bins = np.arange(20, 105, 5)
    for ax, m in zip(axs, MS):
        c = np.histogram(hist[m], bins)[0] / len(h) * 100; ax.bar(bins[:-1] + 2.5, c, 4.6, color=LIGHT); mu = main_[m]["longest_pct"][0]
        ax.axvline(mu, ymax=.76, color=BLUE, lw=2.5, label=f"平均{t1(mu)}%"); ax.axvline(rule[m]["longest_pct"], color=ORANGE, lw=2.5, label=f"決まりどおり{t1(rule[m]['longest_pct'])}%"); ax.axvline(200 / 7, color=INK, ls=":", label="どの糸も同じなら28.6%")
        ax.set_title(f"{m}手"); ax.set_xlabel("いちばん長くいた糸が端にいた割合（%）"); ax.set_ylim(0, 40); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axs[0].set_ylabel("ひもの割合（%）"); fig.tight_layout(); save(fig, f"a{NO}_longest.png", SRC + "。7本のひも20,000本。決まりどおりは1手で3回、でたらめは1手で1回越す")


if __name__ == "__main__":
    main()
