"""3482 文章の長さを100字から1,200字へ12倍にすると、続いて8字が同じになる偶然の組は12倍で済むのか、何倍になるのか？（似た文章探し）

使い回しのない共通の場で、文章1,000本の長さだけを100・200・400・1,200字に変え、続いて8字以上が同じになる組を数える。
線10字・線5字（300本）、作り直し5通りも数える。比べる式は、8字の始まりの位置の組の数の比（（1,193÷93）の2乗）。
"""
import json, time
import numpy as np
import sys
import matplotlib.pyplot as plt
from common import (make_habit, one_set, longest, expect_places, mean_band, ratio_band, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, SETS, RES, DATA, ORANGE, GRAY, INK)

REMAKE = [347701, 347702, 347703, 347704, 347705]
LENGTHS = (100, 200, 400, 1200)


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


def chance(seed, lines, sets, habit, **kw):
    """使い回しのない場で、集まりごと・線ごとの偶然の組の数（いちばん長い続きが線以上の組）"""
    o = []
    for r in range(sets):
        m = longest(one_set(r, seed, habit, pairs=0, **kw)["texts"], min(lines))[1]; o.append([(m >= x).sum() for x in lines])
    return np.array(o)


def formula(L, line=8):
    """line 字の始まりの位置の組の数の比（L 字と100字）"""
    return ((L - line + 1) / (100 - line + 1)) ** 2


def main():
    t0 = time.time(); out = {}
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    h = make_habit(FIELD_SEED)
    d = {L: chance(FIELD_SEED, (8, 10), SETS, h, length=L) for L in LENGTHS}
    out["by_length"] = [{"length": L, "chance8": mean_band(d[L][:, 0]), "chance10": mean_band(d[L][:, 1]),
                         "formula_places8": expect_places(h, 8, length=L), "formula_runs8": expect_places(h, 8, length=L) * (1 - h["same"]),
                         "times_vs100": ratio_band(d[L][:, 0], d[100][:, 0], False) if L != 100 else None, "formula_times": formula(L)} for L in LENGTHS]
    out["main"] = {"chance8_100": mean_band(d[100][:, 0]), "chance8_1200": mean_band(d[1200][:, 0]), "times": ratio_band(d[1200][:, 0], d[100][:, 0], False),
                   "formula_times": formula(1200), "times_length": 12.0, "times_length_squared": 144.0,
                   "pct_of_pairs_1200": 100 * d[1200][:, 0].mean() / 499500}
    out["step"] = [{"from": a, "to": b, "times": ratio_band(d[b][:, 0], d[a][:, 0], False), "formula": formula(b) / formula(a)} for a, b in ((100, 200), (200, 400), (400, 1200))]
    out["line10"] = {"chance_100": mean_band(d[100][:, 1]), "chance_1200": mean_band(d[1200][:, 1]), "times": ratio_band(d[1200][:, 1], d[100][:, 1], False),
                     "formula_times": formula(1200, 10)}
    e = {L: chance(FIELD_SEED, (5,), 40, h, length=L, n=300)[:, 0] for L in (100, 1200)}
    out["line5_300texts"] = {"pairs_all": 300 * 299 // 2, "chance_100": mean_band(e[100]), "chance_1200": mean_band(e[1200]), "times": ratio_band(e[1200], e[100], False),
                             "formula_times": formula(1200, 5), "pct_of_pairs_1200": 100 * e[1200].mean() / (300 * 299 / 2), "pct_of_pairs_100": 100 * e[100].mean() / (300 * 299 / 2)}
    write_csv(DATA / "by_length.csv", [{"length": x["length"], "chance8": x["chance8"][0], "low": x["chance8"][1], "high": x["chance8"][2], "chance10": x["chance10"][0],
                                        "formula_runs8": x["formula_runs8"], "formula_times8": x["formula_times"]} for x in out["by_length"]])
    rem = []
    for sd in REMAKE:
        hh = make_habit(sd); a = {L: chance(sd, (8,), 60, hh, length=L)[:, 0] for L in (100, 1200)}
        rem.append({"seed": sd, "chance_100": mean_band(a[100]), "chance_1200": mean_band(a[1200]), "times": ratio_band(a[1200], a[100], False)})
    out["remake"] = {"each": rem, "times": [min(x["times"][0] for x in rem), max(x["times"][0] for x in rem)]}
    write_csv(RES / "remake.csv", [{"seed": x["seed"], "chance_100": x["chance_100"][0], "chance_1200": x["chance_1200"][0], "times": x["times"][0],
                                    "times_low": x["times"][1], "times_high": x["times"][2]} for x in rem])
    write_csv(RES / "by_line.csv", [{"line": 5, "texts": 300, "sets": 40, "chance_100": out["line5_300texts"]["chance_100"][0], "chance_1200": out["line5_300texts"]["chance_1200"][0],
                                     "times": out["line5_300texts"]["times"][0], "low": out["line5_300texts"]["times"][1], "high": out["line5_300texts"]["times"][2], "formula": formula(1200, 5)},
                                    {"line": 8, "texts": 1000, "sets": SETS, "chance_100": out["main"]["chance8_100"][0], "chance_1200": out["main"]["chance8_1200"][0],
                                     "times": out["main"]["times"][0], "low": out["main"]["times"][1], "high": out["main"]["times"][2], "formula": formula(1200)},
                                    {"line": 10, "texts": 1000, "sets": SETS, "chance_100": out["line10"]["chance_100"][0], "chance_1200": out["line10"]["chance_1200"][0],
                                     "times": out["line10"]["times"][0], "low": out["line10"]["times"][1], "high": out["line10"]["times"][2], "formula": formula(1200, 10)}])
    with open(RES / "a3482_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    figures()
    print("sec", round(time.time() - t0, 1))


SRC = "作成者が置いた架空の文章（記事3482、乱数の種 3477）"


def fmt(x, nd=2):
    """四捨五入して、3桁ごとの区切りを付け、末尾の0を除く"""
    s = "{:,.{}f}".format(round_half_up(x, nd), nd)
    return s.rstrip("0").rstrip(".") if "." in s else s


def figures():
    """図は results の json（丸めた値）から描く（図だけを描き直しても同じ図になるように）"""
    with open(RES / "a3482_main.json", encoding="utf-8") as f:
        out = json.load(f)
    b = out["by_length"]; L = [x["length"] for x in b]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(L, [x["formula_runs8"] for x in b], color=GRAY, ls="--", marker="s", mfc="white", label="式（続きの数の見込み）")
    ax.plot(L, [x["chance8"][0] for x in b], color=ORANGE, marker="o", label="数えた偶然の組")
    for x in b:
        ax.text(x["length"], x["chance8"][0] * 1.35, "%s組" % fmt(x["chance8"][0], 2), ha="center", fontsize=9, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(L, ["%s字" % format(z, ",") for z in L]); ax.minorticks_off()
    ax.set_xlabel("文章の長さ（1,000本、線8字）"); ax.set_ylabel("偶然の組（集まり1つの平均、桁の目盛り）"); ax.set_ylim(30, 60000)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("長さを12倍にすると、偶然の組は約160倍（主な場）", fontsize=12)
    save(fig, "a3482_by_length.png", SRC + "。集まり200個の平均")

    rows = [("線5字（300本）", out["line5_300texts"]), ("線8字", {"times": out["main"]["times"], "formula_times": out["main"]["formula_times"]}), ("線10字", out["line10"])]
    fig, ax = plt.subplots(figsize=(7.0, 4.4)); xs = np.arange(3)
    for x, (nm, r) in zip(xs, rows):
        v = r["times"]; ax.bar(x, v[0], color=ORANGE, width=.5); ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4, lw=1)
        ax.scatter(x + .4, r["formula_times"], marker="_", s=260, color=GRAY, lw=3, zorder=3)
        ax.text(x, v[2] + 6, "%s倍" % fmt(v[0], 2), ha="center", va="bottom", fontsize=10, color=INK)
        ax.text(x + .4, r["formula_times"] + 4, "式 %s" % fmt(r["formula_times"], 1), ha="center", va="bottom", fontsize=8.5, color=GRAY)
    for y, t in ((12, "長さの比 12倍"), (144, "長さの2乗 144倍")):
        ax.axhline(y, color=INK, ls=":", lw=1); ax.text(3.3, y + 2, t, ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(xs, [r[0] for r in rows]); ax.set_xlim(-.5, 3.35); ax.set_ylim(0, 215); ax.set_ylabel("1,200字÷100字（偶然の組の何倍か）")
    ax.set_title("線5字では約16倍、8字・10字では約160倍（この場）", fontsize=12)
    save(fig, "a3482_times_by_line.png", SRC + "。線5字は300本・集まり40個、線8・10字は1,000本・集まり200個の平均と幅")

    rem = out["remake"]["each"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    v = [x["times"][0] for x in rem]
    ax.scatter(range(5), v, color=ORANGE, s=46, zorder=3, label="作り直し5通り（1通り集まり60個）")
    ax.axhline(out["main"]["times"][0], color=INK, lw=1.5, label="主な場 %s倍" % fmt(out["main"]["times"][0], 2))
    ax.axhline(out["main"]["formula_times"], color=GRAY, ls="--", lw=1.5, label="式 %s倍" % fmt(out["main"]["formula_times"], 2))
    for i, y in enumerate(v):
        ax.text(i, y - .6, fmt(y, 2), ha="center", va="top", fontsize=8.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
    ax.set_xticks(range(5), ["%d" % (i + 1) for i in range(5)]); ax.set_xlabel("続き方の決まりを作り直した通り"); ax.set_ylabel("1,200字÷100字（線8字）")
    ax.set_ylim(150, 172); ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_title("続き方の決まりを作り直した5通りと、主な場・式", fontsize=12)
    save(fig, "a3482_remake.png", "作成者が置いた架空の文章（記事3482、乱数の種 347701〜347705・3477）")


if __name__ == "__main__":
    figures() if "--figures" in sys.argv else main()
