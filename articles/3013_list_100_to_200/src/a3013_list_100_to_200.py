"""3013 語の一覧を100語から200語に倍にすると、つながりを見分けられる割合はどう変わるか（似た語の偶然）

共通の場（場の種3009）の20,000組で、10千年前に同じ元から分かれた2つの言葉を、前の100語と200語で比べる。
足す100語の入れかわりやすさ・分かれた年数・線の引き方を変えて確かめる。場面の乱数は並べ替えの線だけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, related, same, chance_one, tail, line_of, shuffle_lines, field_check, rounded,
                    FIELD_EXPECTED, round_half_up, mean_band, q_inv, save, RES, DATA, KEEP, SHIFT, BLUE, ORANGE, GRAY, INK)

ART = 3013
SRC = "出典：作成者が置いた架空の言葉A・言葉B（記事3013。乱数の種 3009）"
Q0 = chance_one()
L1, L2 = line_of(100, Q0), line_of(200, Q0)
YEARS = (8, 9, 10, 11, 12)
SHUF = 5000
REMAKE = (300901, 300902, 300903, 300904, 300905)


# ---------------- 書き出しと数え方の小さな関数 ----------------
def pct(x):
    """割合（%）と幅。返り値は［平均、幅の下、幅の上］"""
    return list(mean_band(np.asarray(x) * 100.0))


def avg(x):
    """平均と幅、1つずつの振れ（5%点〜95%点）"""
    return {"mean": list(mean_band(x)), "q05": float(q_inv(x, .05)), "q95": float(q_inv(x, .95))}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        keys = list(rows[0]); f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def check(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(main, others):
    """作り直した場の値の幅と、主な値がその外に出るか"""
    return {"main": main, "values": others, "min": min(others), "max": max(others),
            "main_outside": bool(main < min(others) or main > max(others))}


def r2(x):
    """図の中の数字：小数2桁に四捨五入"""
    return f"{round_half_up(x, 2):.2f}"


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


# ---------------- 式 ----------------
def one_rate(years, keep=KEEP, shift=SHIFT):
    """同じ元から分かれた2つの言葉で、1組の語がそろう割合"""
    r = keep ** (2 * years); c = (1 + (1 - 2 * shift) ** (2 * years)) / 2
    return r * c * c + (1 - r) * Q0


def dist(rates):
    """そろう割合が語ごとに違うときの、組の数の割合の並び"""
    p = np.array([1.0])
    for q in rates:
        p = np.convolve(p, [1 - q, q])
    return p


def seen(n, years):
    return 100 * tail(n, one_rate(years), line_of(n, Q0))


def seen_mixed(years, keep2, l2=L2):
    """前の100語は残る割合0.85、足す100語は keep2 のとき、200語で線以上になる割合（%）"""
    return 100 * float(dist([one_rate(years)] * 100 + [one_rate(years, keep2)] * 100)[l2:].sum())


def seen_exact(n, years):
    """つながりのない言葉で線以上になる割合がちょうど5%になるように、線の1つ下の組の数のときは一部だけ「あり」と見る"""
    k = line_of(n, Q0); g = (0.05 - tail(n, Q0, k)) / (tail(n, Q0, k - 1) - tail(n, Q0, k))
    q = one_rate(years)
    return 100 * (tail(n, q, k) + g * (tail(n, q, k - 1) - tail(n, q, k)))


def even_keep(years, l1=L1, l2=L2):
    """200語の見分ける割合が100語と同じになる、足す100語の残る割合"""
    lo, hi, goal = 0.5, KEEP, 100 * tail(100, one_rate(years), l1)
    for _ in range(40):
        mid = (lo + hi) / 2
        if seen_mixed(years, mid, l2) > goal:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def both_lists(f, years, keep=KEEP):
    a, b, _ = related(f, years, keep=keep)
    m = same(a, b)
    return m[:, :100].sum(1), m.sum(1)


def main():
    t0 = time.time()
    f = make_field()
    out = {"field_check": check(f), "lines": {"100": L1, "200": L2, "real_pct_100": 100 * tail(100, Q0, L1), "real_pct_200": 100 * tail(200, Q0, L2)}}

    # ---- 主な値と、分かれた年数 ----
    rows, keepn = [], {}
    for T in YEARS:
        n1, n2 = both_lists(f, T); x, y = n1 >= L1, n2 >= L2
        if T == 10:
            keepn = {"n1": n1, "n2": n2}
        rows.append({"years": T, "w100": pct(x), "w200": pct(y), "diff": pct(y.astype(float) - x),
                     "f100": seen(100, T), "f200": seen(200, T)})
    out["by_years"] = rows
    n1, n2 = keepn["n1"], keepn["n2"]; x, y = n1 >= L1, n2 >= L2
    out["main"] = {**rows[2], "pairs_100": avg(n1), "pairs_200": avg(n2),
                   "only_200": pct(y & ~x), "only_100": pct(x & ~y), "both": pct(x & y), "neither": pct(~x & ~y)}
    out["by_years_formula"] = [{"years": T, "f100": seen(100, T), "f200": seen(200, T), "diff": seen(200, T) - seen(100, T)} for T in range(1, 21)]
    print("years", round(time.time() - t0, 1))

    # ---- 足す100語が入れかわりやすいとき ----
    add = []
    for k2 in (KEEP, .82, .80, .77, .75, .70):
        _, m2 = both_lists(f, 10, np.r_[np.full(100, KEEP), np.full(100, k2)]); z = m2 >= L2
        add.append({"keep_pct": round(100 * k2), "w200": pct(z), "diff": pct(z.astype(float) - x), "formula": seen_mixed(10, k2),
                    "added_pairs": float((m2 - n1).mean())})
    out["added_words"] = add
    out["even_keep_pct"] = {str(T): 100 * even_keep(T) for T in YEARS}
    out["even_keep_other_lines"] = [{"line_100": i, "line_200": j, "real_100": 100 * tail(100, Q0, i), "real_200": 100 * tail(200, Q0, j),
                                     "even_keep_pct": 100 * even_keep(10, i, j)} for i, j in ((4, 6), (4, 7), (5, 7), (5, 8))]
    # 足す100語の方が残りやすいとき（逆の置き方）
    _, m2 = both_lists(f, 10, np.r_[np.full(100, KEEP), np.full(100, .88)])
    out["added_words_88"] = {"w200": pct(m2 >= L2), "formula": seen_mixed(10, .88)}
    print("added", round(time.time() - t0, 1))

    # ---- 線の刻み ----
    out["line_step"] = {"w200_line8": 100 * tail(200, one_rate(10), 8), "w200_line8_real": 100 * tail(200, Q0, 8),
                        "exact5_100": seen_exact(100, 10), "exact5_200": seen_exact(200, 10)}
    out["line_step"]["exact5_diff"] = out["line_step"]["exact5_200"] - out["line_step"]["exact5_100"]
    sizes = [{"words": n, "line": line_of(n, Q0), "real_pct": 100 * tail(n, Q0, line_of(n, Q0)), "seen_pct": seen(n, 10)} for n in range(50, 401)]
    write_csv(RES / "by_words.csv", sizes)
    drops = [(s["words"], p["seen_pct"], s["seen_pct"]) for p, s in zip(sizes, sizes[1:]) if s["seen_pct"] < p["seen_pct"]]
    out["words_drops"] = [{"words": d[0], "before": d[1], "after": d[2]} for d in drops]
    out["words_pick"] = [s for s in sizes if s["words"] in (50, 75, 100, 125, 150, 200, 250, 300, 400)]

    # ---- 組ごとの並べ替えの線 ----
    a, b, _ = related(f, 10); sh = {}
    for w in (100, 200):
        l = shuffle_lines(a[:SHUF, :w], b[:SHUF, :w], [ART, 4]); hit = same(a[:SHUF, :w], b[:SHUF, :w]).sum(1) >= l
        l0 = shuffle_lines(f["a"][:SHUF, :w], f["b"][:SHUF, :w], [ART, 4]); h0 = same(f["a"][:SHUF, :w], f["b"][:SHUF, :w]).sum(1) >= l0
        sh[str(w)] = {"seen": pct(hit), "unrelated": pct(h0), "lines": {str(k): int(v) for k, v in enumerate(np.bincount(l)) if v}}
        sh[f"hit{w}"] = hit
    sh["diff"] = pct(sh.pop("hit200").astype(float) - sh.pop("hit100")); out["shuffle"] = sh
    print("shuffle", round(time.time() - t0, 1))

    # ---- つながりのない言葉での組の数（図のため） ----
    un = same(f["a"], f["b"]); u1, u2 = un[:, :100].sum(1), un.sum(1)
    out["unrelated"] = {"100": pct(u1 >= L1), "200": pct(u2 >= L2)}
    top = 25
    d = {k: np.bincount(np.minimum(v, top), minlength=top + 1) / len(v) * 100 for k, v in (("u1", u1), ("u2", u2), ("n1", n1), ("n2", n2))}
    write_csv(DATA / "pair_counts.csv", [{"pairs": i, "unrelated_100_pct": float(d["u1"][i]), "related_100_pct": float(d["n1"][i]),
                                          "unrelated_200_pct": float(d["u2"][i]), "related_200_pct": float(d["n2"][i])} for i in range(top + 1)])
    del f, a, b, un

    # ---- 場を作り直す ----
    re = []
    for s in REMAKE:
        g = make_field(s); p1, p2 = both_lists(g, 10)
        _, p3 = both_lists(g, 10, np.r_[np.full(100, KEEP), np.full(100, .75)])
        x_, y_, z_ = (p1 >= L1).mean() * 100, (p2 >= L2).mean() * 100, (p3 >= L2).mean() * 100
        re.append({"seed": s, "w100": float(x_), "w200": float(y_), "diff": float(y_ - x_), "w200_keep75": float(z_), "diff_keep75": float(z_ - x_)})
        del g
    m = out["main"]
    out["remake"] = {"rows": re, **{k: spread(v, [r[k] for r in re]) for k, v in
                     (("w100", m["w100"][0]), ("w200", m["w200"][0]), ("diff", m["diff"][0]), ("diff_keep75", add[4]["diff"][0]))}}
    print("remake", round(time.time() - t0, 1))
    write_csv(RES / "by_years.csv", [{"years": r["years"], **{f"{k}_{n}": r[k][i] for k in ("w100", "w200", "diff") for i, n in enumerate(("pct", "low", "high"))},
                                      "formula_100": r["f100"], "formula_200": r["f200"]} for r in rows])
    write_csv(RES / "added_words.csv", [{"keep_pct": r["keep_pct"], **{f"{k}_{n}": r[k][i] for k in ("w200", "diff") for i, n in enumerate(("pct", "low", "high"))},
                                         "formula_200": r["formula"]} for r in add])
    dump(out, "a3013_main.json")

    # ---- 図1：足す100語の入れかわりやすさ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    vals = [m["w100"]] + [r["w200"] for r in add]
    lab = ["100語\n（足す前）"] + [f"{r['keep_pct']}%" for r in add]
    ax.bar(0, vals[0][0], width=.62, color="white", edgecolor=BLUE, hatch="///", label="100語（線5組）")
    ax.bar(range(1, len(vals)), [v[0] for v in vals[1:]], width=.62, color=BLUE, label="200語（線7組）")
    for i, v in enumerate(vals):
        ax.plot([i, i], v[1:], color=INK, lw=1); ax.text(i, v[1] - 1, f"{r2(v[0])}%", ha="center", va="top", fontsize=9.5, color=INK if i == 0 else "white", bbox={"fc": "white", "ec": "none", "pad": 1.5} if i == 0 else None)
    ax.axhline(m["w100"][0], color=INK, lw=1, ls=":", label="100語のときの割合")
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(lab); ax.set_ylim(0, 92)
    ax.set_xlabel("200語：足した100語が1千年に残る割合（前の100語は85%）"); ax.set_ylabel("「つながりあり」と見分けた割合（%）")
    ax.set_title("足す100語が入れかわりやすいと、100語のときより低くなることもある"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3013_added_words.png", SRC + "。分かれて10千年、20,000組。細い線は幅", y=-.05)

    # ---- 図2：分かれた年数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); fr = out["by_years_formula"]
    ax.plot([r["years"] for r in fr], [r["f100"] for r in fr], color=GRAY, ls="--", lw=1.4, label="100語・式")
    ax.plot([r["years"] for r in fr], [r["f200"] for r in fr], color=GRAY, lw=1.4, label="200語・式")
    ax.plot(YEARS, [r["w100"][0] for r in rows], "o", color=BLUE, mfc="white", ms=7, label="100語・数えた値")
    ax.plot(YEARS, [r["w200"][0] for r in rows], "o", color=BLUE, ms=7, label="200語・数えた値")
    for r in rows:
        ax.plot([r["years"]] * 2, [r["w100"][0] + 2.5, r["w200"][0] - 2.5], color=INK, lw=.7)
        ax.text(r["years"], (r["w100"][0] + r["w200"][0]) / 2, r2(r["diff"][0]), fontsize=8, va="center", ha="center", bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xlim(.5, 20.5); ax.set_ylim(0, 104); ax.set_xticks(range(1, 21)); ax.set_xlabel("分かれてからの年数（千年）")
    ax.set_ylabel("「つながりあり」と見分けた割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("倍にしたときの差は、10千年のあたりで大きい（図の中の数字は差、ポイント）", fontsize=12)
    save(fig, "a3013_by_years.png", SRC + "。足す100語も同じ残りやすさ（85%）")

    # ---- 図3：組の数の分かれ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True); xs = np.arange(top + 1)
    for ax, u, r, L, w in ((axes[0], d["u1"], d["n1"], L1, 100), (axes[1], d["u2"], d["n2"], L2, 200)):
        ax.bar(xs - .2, u, width=.4, color=ORANGE, label="つながりのない2つの言葉"); ax.bar(xs + .2, r, width=.4, color=BLUE, label="10千年前に分かれた2つの言葉")
        ax.axvline(L - .5, color=INK, ls=":", lw=1.2); ax.text(L - .3, 33.5, f"線{L}組\n（この右が「あり」）", fontsize=8.5, va="top")
        ax.set_xlim(-.7, 20.7); ax.set_ylim(0, 36); ax.set_title(f"{w}語"); ax.set_xlabel("そろう組の数")
    axes[0].set_ylabel("割合（%）"); axes[1].legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle("足す100語も同じ残りやすさなら、200語の方が2つの山が離れる", y=1.0)
    save(fig, "a3013_pair_counts.png", SRC + "。足す100語も同じ残りやすさ（85%）")
    print("done", out["field_check"]["all_equal"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
