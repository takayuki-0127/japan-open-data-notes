"""3484 言いかえた字の割合が同じ1割でも、全体に散らばるのと1か所に固まるのとで、線16字で見逃す使い回しは何ポイント違うのか？（似た文章探し）

共通の場の使い回し50組で、写した字のちょうど1割の字数（四捨五入）を、①でたらめな位置に散らして、②続いた1か所に固めて言いかえる。
線8・12・16・20・30字で見逃す割合を数える。3か所に分けて固める置き方、言いかえの割合、使い回しの字数、作り直し5通りも数える。
どの置き方の見逃しも、字数と言いかえる位置だけから式で出し、数えた値と並べる。
"""
import json, time
from math import comb
import numpy as np
import sys
import matplotlib.pyplot as plt
from common import (make_habit, one_set, split_pairs, mean_band, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, SETS, RES, DATA, BLUE, BROWN, INK, GRAY)

REMAKE = [347701, 347702, 347703, 347704, 347705]
LINES = (8, 12, 16, 20, 30)


def r4(z):
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


# ---- 言いかえる字の選び方（u は写した字ごとの0〜1の数、q は割合。真の字を言いかえる） ----
def count(u, q):
    """ちょうど q の割合の字数（四捨五入）"""
    return int(np.floor(q * u.size + .5 + 1e-9))


def scatter(u, q):
    """でたらめな位置に散らす"""
    return u.argsort().argsort() < count(u, q)


def block(u, q):
    """続いた1か所に固める（始まりの位置は u の1つ目で決める）"""
    k = count(u, q); at = int(u[0] * (u.size - k + 1)); return (np.arange(u.size) >= at) & (np.arange(u.size) < at + k)


def three(u, q):
    """使い回しを3つに等しく分け、それぞれに1か所ずつ固める"""
    o = np.zeros(u.size, bool); k = count(u, q)
    for t, part in enumerate(np.array_split(np.arange(u.size), 3)):
        z = k // 3 + (t < k % 3); at = part[0] + int(u[t] * (part.size - z + 1)); o[at:at + z] = True
    return o


MARKS = {"scatter": scatter, "block": block, "three": three}
NAMES = {"scatter": "散らばる", "block": "1か所に固まる", "three": "3か所に固まる"}


# ---- 式：size 字のうち k 字を言いかえたとき、変わらない字の続きが line 字に1つも届かない割合（前後の字がたまたま合う分は入れない） ----
def f_scatter(size, k, line):
    """残る字を k＋1 個のすき間に分ける分け方のうち、どのすき間も line 字に届かない分"""
    left = size - k
    return sum((-1) ** j * comb(k + 1, j) * comb(left - j * line + k, k) for j in range(k + 2) if left >= j * line) / comb(size, k)


def f_block(size, k, line):
    """前と後ろの残りが、どちらも line 字に届かない始まりの位置の割合"""
    left = size - k; return sum(a < line and left - a < line for a in range(left + 1)) / (left + 1)


def f_three(size, k, line):
    """3つに分けた所を順に見て、いま続いている字数ごとの割合を持ち、line 字に届いた分を除いていく"""
    now = {0: 1.0}
    for t, part in enumerate(np.array_split(np.arange(size), 3)):
        z = k // 3 + (t < k % 3); new = {}; m = part.size
        for r, v in now.items():
            for a in range(m - z + 1) if z else ():
                if r + a < line and m - z - a < line:
                    new[m - z - a] = new.get(m - z - a, 0) + v / (m - z + 1)
            if not z and r + m < line:
                new[r + m] = new.get(r + m, 0) + v
        now = new
    return sum(now.values())


FORMULA = {"scatter": f_scatter, "block": f_block, "three": f_three}


def formula(q, sizes=range(30, 201)):
    """置き方ごと・線ごとの見逃しの割合（%）。字数はどれも同じ割合"""
    k = lambda z: int(np.floor(q * z + .5 + 1e-9))
    return {n: [100 * float(np.mean([f(z, k(z), x) for z in sizes])) for x in LINES] for n, f in FORMULA.items()}


def go(sd, mark, sets, habit=None, **kw):
    """集まりごと・線ごとの見逃しの割合（%）と、線16字で見逃した使い回しの字数"""
    h = habit or make_habit(sd); o = []; miss16 = []
    for r in range(sets):
        s = one_set(r, sd, h, mark=MARKS[mark], **kw); d = split_pairs(s)[1]
        o.append([100 * (d < x).mean() for x in LINES]); miss16 += s["size"][d < 16].tolist()
    return np.array(o), np.array(miss16, int)


def main():
    t0 = time.time(); out = {}
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    h = make_habit(FIELD_SEED)
    sc, zs = go(FIELD_SEED, "scatter", SETS, h); bl, zb = go(FIELD_SEED, "block", SETS, h)
    out["main"] = {"lines": list(LINES), "scatter": [mean_band(sc[:, i]) for i in range(len(LINES))], "block": [mean_band(bl[:, i]) for i in range(len(LINES))],
                   "diff": [mean_band(sc[:, i] - bl[:, i]) for i in range(len(LINES))],
                   "block_missed16_sizes": {"count": int(zb.size), "max": int(zb.max()) if zb.size else 0, "mean": float(zb.mean()) if zb.size else 0.0},
                   "scatter_missed16_sizes": {"count": int(zs.size), "max": int(zs.max()), "mean": float(zs.mean())}}
    with open(DATA / "per_set_line16.csv", "w", encoding="utf-8") as f:
        f.write("set,scatter_missed_pct,block_missed_pct\n")
        for r in range(SETS):
            f.write("%d,%s,%s\n" % (r, r4(sc[r, 2]), r4(bl[r, 2])))
    th, _ = go(FIELD_SEED, "three", 100, h)
    out["three_10pct"] = [mean_band(th[:, i]) for i in range(len(LINES))]
    rates = []
    for q in (.05, .2, .3, .5):
        d = {k: go(FIELD_SEED, k, 60, h, change=q)[0] for k in ("scatter", "three", "block")}
        rates.append({"change": q, **{k: [mean_band(v[:, i]) for i in range(len(LINES))] for k, v in d.items()},
                      "diff16": mean_band(d["scatter"][:, 2] - d["block"][:, 2]), "three_minus_scatter16": mean_band(d["three"][:, 2] - d["scatter"][:, 2]),
                      "three_minus_scatter12": mean_band(d["three"][:, 1] - d["scatter"][:, 1])})
    out["by_rate"] = rates
    sizes = []
    for z in (30, 60, 100):
        d = {k: go(FIELD_SEED, k, 60, h, short=z, long=z)[0] for k in ("scatter", "block")}
        sizes.append({"size": z, **{k: [mean_band(v[:, i]) for i in range(len(LINES))] for k, v in d.items()}})
    out["by_size"] = sizes
    out["formula"] = {"rates": {str(q): formula(q) for q in (.05, .1, .2, .3, .5)}, "sizes": {str(z): formula(.1, (z,)) for z in (30, 60, 100)}}
    F = out["formula"]["rates"]["0.1"]; out["formula"]["diff"] = [a - b for a, b in zip(F["scatter"], F["block"])]
    rows = []
    for name, src in (("言いかえ1割（主）", None), *(("言いかえ%d%%" % round(100 * x["change"]), x) for x in rates)):
        if src is None:
            rows.append({"name": name, "sets_scatter_block": SETS, "sets_three": 100, "scatter16": out["main"]["scatter"][2][0], "three16": out["three_10pct"][2][0], "block16": out["main"]["block"][2][0],
                         "scatter12": out["main"]["scatter"][1][0], "three12": out["three_10pct"][1][0], "block12": out["main"]["block"][1][0]})
        else:
            rows.append({"name": name, "sets_scatter_block": 60, "sets_three": 60, "scatter16": src["scatter"][2][0], "three16": src["three"][2][0], "block16": src["block"][2][0],
                         "scatter12": src["scatter"][1][0], "three12": src["three"][1][0], "block12": src["block"][1][0]})
    for x in sizes:
        rows.append({"name": "字数%d字・言いかえ1割" % x["size"], "sets_scatter_block": 60, "sets_three": 0, "scatter16": x["scatter"][2][0], "three16": "", "block16": x["block"][2][0],
                     "scatter12": x["scatter"][1][0], "three12": "", "block12": x["block"][1][0]})
    write_csv(RES / "cases.csv", rows)
    rem = []
    for sd in REMAKE:
        hh = make_habit(sd); a, _ = go(sd, "scatter", 100, hh); b, _ = go(sd, "block", 100, hh)
        rem.append({"seed": sd, "scatter16": mean_band(a[:, 2]), "block16": mean_band(b[:, 2]), "diff16": mean_band(a[:, 2] - b[:, 2])})
    out["remake"] = {"each": rem, "diff16": [min(x["diff16"][0] for x in rem), max(x["diff16"][0] for x in rem)],
                     "scatter16": [min(x["scatter16"][0] for x in rem), max(x["scatter16"][0] for x in rem)],
                     "block16": [min(x["block16"][0] for x in rem), max(x["block16"][0] for x in rem)]}
    write_csv(RES / "remake.csv", [{"seed": x["seed"], "scatter16": x["scatter16"][0], "block16": x["block16"][0], "diff16": x["diff16"][0]} for x in rem])
    write_csv(DATA / "by_line.csv", [{"line": L, "scatter": out["main"]["scatter"][i][0], "block": out["main"]["block"][i][0], "three": out["three_10pct"][i][0],
                                      "formula_scatter": F["scatter"][i], "formula_block": F["block"][i], "formula_three": F["three"][i],
                                      "diff": out["main"]["diff"][i][0], "diff_low": out["main"]["diff"][i][1], "diff_high": out["main"]["diff"][i][2]} for i, L in enumerate(LINES)])
    with open(RES / "a3484_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    figures()
    print("sec", round(time.time() - t0, 1))


SRC = "作成者が置いた架空の文章（記事3484、乱数の種 3477）"
STY = {"scatter": dict(color="white", edgecolor=BLUE, lw=1.6), "block": dict(color="white", edgecolor=BROWN, lw=1.6),
       "three": dict(color="white", edgecolor=BROWN, hatch="//", lw=1.2)}


def fmt(x, nd=2):
    """四捨五入して、3桁ごとの区切りを付け、末尾の0を除く"""
    s = "{:,.{}f}".format(round_half_up(x, nd), nd)
    return s.rstrip("0").rstrip(".") if "." in s else s


def figures():
    """図は results の json（丸めた値）から描く（図だけを描き直しても同じ図になるように）"""
    with open(RES / "a3484_main.json", encoding="utf-8") as f:
        out = json.load(f)
    m = out["main"]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    vals = [("scatter", m["scatter"][2]), ("three", out["three_10pct"][2]), ("block", m["block"][2])]
    for x, (k, v) in enumerate(vals):
        ax.bar(x, v[0], width=.55, **STY[k]); ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4, lw=1)
        ax.text(x, v[2] + .25, "%s%%" % fmt(v[0], 2), ha="center", va="bottom", fontsize=10, color=INK)
        ax.plot([x - .36, x + .36], [out["formula"]["rates"]["0.1"][k][2]] * 2, color=GRAY, lw=2, ls="--", label="式の値" if x == 0 else None)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xticks(range(3), ["散らばる", "3か所に固まる", "1か所に固まる"]); ax.set_ylabel("線16字で見逃す使い回し（%）"); ax.set_ylim(0, 11)
    ax.set_title("同じ1割の言いかえでも、固まり方で見逃しが変わる（主な場）", fontsize=12)
    save(fig, "a3484_line16.png", SRC + "。散らばる・1か所は集まり200個、3か所は100個の平均と幅")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for k, v, mk in (("scatter", m["scatter"], "o"), ("three", out["three_10pct"], "s"), ("block", m["block"], "D")):
        st = STY[k]; ax.plot(LINES, [z[0] for z in v], color=st["edgecolor"], marker=mk, mfc="white", mec=st["edgecolor"], ls="--" if k == "three" else "-",
                             label=NAMES[k])
    for L, z in zip(LINES, m["scatter"]):
        ax.text(L - .3, z[0] + 2.2, fmt(z[0], 2), ha="right" if L >= 20 else "center", fontsize=8.5, color=BLUE)
    for L, z in zip(LINES, m["block"]):
        ax.text(L, z[0] - 5, fmt(z[0], 2), ha="center", fontsize=8.5, color=BROWN)
    ax.set_xticks(LINES, ["%d字" % L for L in LINES]); ax.set_xlabel("線（続く字数）"); ax.set_ylabel("見逃す使い回し（%）"); ax.set_ylim(-8, 80)
    ax.axhline(0, color=INK, lw=.6, ls=":"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("線を上げるほど、置き方による見逃しの差が開く（言いかえ1割）", fontsize=12)
    save(fig, "a3484_by_line.png", SRC + "。散らばる・1か所は集まり200個、3か所は100個の平均")

    rs = out["by_rate"]; qs = ["5%", "10%（主）", "20%", "30%", "50%"]
    v = {k: [rs[0][k][2][0], (m[k] if k != "three" else out["three_10pct"])[2][0]] + [x[k][2][0] for x in rs[1:]] for k in ("scatter", "three", "block")}
    fig, ax = plt.subplots(figsize=(9.6, 4.6)); xs = np.arange(len(qs)); w = .26
    for j, k in enumerate(("scatter", "three", "block")):
        ax.bar(xs + (j - 1) * w, v[k], width=w, label=NAMES[k], **STY[k])
        for x, y in zip(xs, v[k]):
            ax.text(x + (j - 1) * w, y + 1, fmt(y, 2), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(xs, qs); ax.set_xlabel("言いかえた字の割合"); ax.set_ylabel("線16字で見逃す使い回し（%）"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("5%では3か所に固まるほうが、1割からは散らばるほうが多く見逃す（線16字）", fontsize=12)
    save(fig, "a3484_by_rate.png", SRC + "。10%は集まり200個（3か所は100個）、ほかは60個の平均")


if __name__ == "__main__":
    figures() if "--figures" in sys.argv else main()
