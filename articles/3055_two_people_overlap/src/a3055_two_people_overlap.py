"""3055 でたらめに選んだ2人の先祖は、5代前・8代前・10代前でそれぞれ何%が同じ人か（先祖の数）

2人の組ごとに、同じ代の先祖のうち両方の先祖である人を数える。1人の先祖の数で割る値と、2人合わせた人の数で割る値を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (parents, trace_focus, count_ancestors, shared, mean_band, boot_band, round_half_up, rounded, field_check, save,
                    FIELD_EXPECTED, FIELD_SEED, DATA, RES, ORANGE, GRAY, INK)

NO = 3055
SRC = "出典：作成者が置いた架空のデータ（記事3055）。"
REMAKE = (304501, 304502, 304503, 305501, 305502)      # 場を作り直すときの種
MARKS = (5, 8, 10)


def band(v):
    """回ごとの値の平均と95%の幅"""
    return list(mean_band(np.asarray(v, float)))


def ratio(fn, *cols):
    """回ごとの列の平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def write_json(path, d):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=4)


def remade(rows, key, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    v = [r[key][0] for r in rows]
    return {"low": min(v), "high": max(v), "main": now, "main_inside": min(v) <= now <= max(v)}


def one_gen(n, t, C):
    """1つの代の値。of_one＝1人の先祖のうち、of_both＝2人合わせた人のうち、apart＝別々に選んだと見た見込み（先祖の数÷人数）"""
    s, a = shared(C).mean(1), count_ancestors(C).mean(1)
    return {"n": n, "gen": t, "ancestors": band(a), "same": band(s), "of_one": ratio(lambda x, y: 100 * x / y, s, a), "of_both": ratio(lambda x, y: 100 * x / (2 * y - x), s, a),
            "apart": float(100 * a.mean() / n), "times_apart": ratio(lambda x, y: x / y / (y / n), s, a), "no_same_pct": band(100 * (shared(C) == 0).mean(1))}


def inherited(n, t, C, before):
    """両方の先祖である人のうち、1つ下の代ですでに両方の先祖だった人の親である人の割合（%）。before は1つ下の代の［回×組×人］"""
    now = (C[:, 0::2] > 0) & (C[:, 1::2] > 0); P = parents(t, n, n); up = np.zeros_like(now); r, g, h = np.nonzero(before)
    for j in (0, 1):
        up[r, g, P[r, h, j]] = True
    return now, ratio(lambda x, y: 100 * x / y, (now & up).sum((1, 2)), now.sum((1, 2))), int((up & ~now).sum())


def walk_check(runs=40, n=1000, gens=10):
    """別の作り：1人ずつ番号の集まりでたどり、5・8・10代前の同じ人の数を出して、合わない数を返す"""
    P = [parents(t, n, n)[:runs] for t in range(1, gens + 1)]; got = {t: shared(C) for t, C, _ in trace_focus(n, gens) if t in MARKS}; bad = 0
    for k in range(runs):
        for i in range(5):
            S = [{2 * i}, {2 * i + 1}]
            for t in range(1, gens + 1):
                S = [{int(z) for h in s for z in P[t - 1][k, h]} for s in S]
                bad += t in MARKS and len(S[0] & S[1]) != got[t][k, i]
    return {"pairs": runs * 5, "mismatch": int(bad)}


def main():
    out = {"field_check": check_field()}; rows = []; before = np.zeros((1000, 5, 1000), bool); runs = {}; lost = 0
    for t, C, _ in trace_focus(1000, 15):
        r = one_gen(1000, t, C); before, w, bad = inherited(1000, t, C, before) if t > 1 else ((C[:, 0::2] > 0) & (C[:, 1::2] > 0), [0.0, 0.0, 0.0], 0)
        r["inherited"] = w; lost += bad; rows.append(r)
        if t in MARKS:
            runs[t] = (shared(C).mean(1), count_ancestors(C).mean(1))
    out["main"] = {str(t): rows[t - 1] for t in MARKS}; out["by_gen"] = rows; out["parents_of_same_not_same"] = lost
    other = [one_gen(n, t, C) for n in (200, 500) for t, C, _ in trace_focus(n, 10) if t in MARKS]; out["other_sizes"] = other; re = []
    for s in REMAKE:
        re += [{"seed": s, **{k: v for k, v in one_gen(1000, t, C).items() if k in ("gen", "same", "of_one", "of_both")}} for t, C, _ in trace_focus(1000, 10, s) if t in MARKS]
    out["remake"] = re; out["remake_range"] = {str(t): remade([r for r in re if r["gen"] == t], "of_one", rows[t - 1]["of_one"][0]) for t in MARKS}
    out["walk_check"] = walk_check(); write_json(RES / "a3055_main.json", out)
    line = lambda r: {"n": r["n"], "gen": r["gen"], "ancestors": r["ancestors"][0], **flat("same", r["same"]), **flat("of_one", r["of_one"]), **flat("of_both", r["of_both"]), "apart": r["apart"], "times_apart": r["times_apart"][0], "no_same_pct": r["no_same_pct"][0]}
    write_csv(RES / "by_gen.csv", [{**line(r), "inherited_pct": r["inherited"][0]} for r in rows]); write_csv(RES / "other_sizes.csv", [line(r) for r in other])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, **{f"{k}_gen{t}": float(runs[t][j][i]) for t in MARKS for j, k in enumerate(("same", "ancestors"))}} for i in range(1000)])

    # 図1：3つの代
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(3); r = [rows[t - 1] for t in MARKS]
    ax.bar(x - .2, [q["of_one"][0] for q in r], .4, color=ORANGE, label="数えた値（1人の先祖のうち）"); ax.bar(x + .2, [q["apart"] for q in r], .4, color=GRAY, label="別々に選んだと見た見込み")
    bands(ax, x - .2, [q["of_one"] for q in r])
    for i, q in enumerate(r):
        ax.text(i - .2, q["of_one"][0] + 1.5, num(q["of_one"][0]) + "%", ha="center"); ax.text(i + .2, q["apart"] + 1.5, num(q["apart"]) + "%", ha="center", color="#5b5a55")
    ax.set_xticks(x, [f"{t}代前" for t in MARKS]); ax.set_ylabel("2人に共通の先祖の割合（%）"); ax.set_ylim(0, 85); ax.legend(frameon=False, loc="upper left")
    ax.set_title("2人の先祖の重なりは、さかのぼると急に増える（1,000人の集まり）", loc="left"); save(fig, "a3055_three_gens.png", SRC)

    # 図2：割る数の違い
    fig, ax = plt.subplots(figsize=(8, 4.5)); g = range(1, 16)
    ax.plot(g, [q["of_one"][0] for q in rows], color=ORANGE, marker="o", label="1人の先祖の数で割る"); ax.plot(g, [q["of_both"][0] for q in rows], color=ORANGE, marker="s", ls="--", mfc="white", label="2人合わせた人の数で割る")
    for t in MARKS:
        a, b = rows[t - 1]["of_one"][0], rows[t - 1]["of_both"][0]
        ax.annotate(num(a) + "%", (t, a), xytext=(-7, 5), textcoords="offset points", ha="right", fontsize=9); ax.annotate(num(b) + "%", (t, b), xytext=(7, -13), textcoords="offset points", fontsize=9)
    ax.set_xticks(g); ax.set_ylim(-7, 105); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("何代前か"); ax.set_ylabel("2人に共通の先祖の割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("同じ人の数は同じでも、何で割るかで割合は変わる", loc="left"); save(fig, "a3055_denominator.png", SRC)

    # 図3：人数ごと
    fig, ax = plt.subplots(figsize=(8, 4.5)); sz = {n: [q["of_one"] for q in other if q["n"] == n] for n in (200, 500)}; sz[1000] = [q["of_one"] for q in r]
    for n, mk, ls in ((200, "^", ":"), (500, "s", "--"), (1000, "o", "-")):
        ax.plot(MARKS, [v[0] for v in sz[n]], color=ORANGE, marker=mk, ls=ls, label=f"{n:,}人の集まり")
        for t, v in zip(MARKS, sz[n]):
            ax.annotate(num(v[0]) + "%", (t, v[0]), xytext={5: (-8, -3), 8: (-2, 8), 10: (9, -3)}[t], textcoords="offset points", ha="left" if t == 10 else "right", fontsize=9)
    ax.set_xticks(MARKS, [f"{t}代前" for t in MARKS]); ax.set_xlim(4.3, 10.8); ax.set_ylim(0, 105); ax.set_ylabel("1人の先祖のうち、2人に共通の割合（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("集まりの人数が少ないほど、同じ代での重なりは大きい", loc="left"); save(fig, "a3055_by_size.png", SRC)


if __name__ == "__main__":
    main()
