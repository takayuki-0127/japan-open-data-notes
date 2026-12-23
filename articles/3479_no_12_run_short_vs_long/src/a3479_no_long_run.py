"""3479 字の1割を言いかえた使い回しで、同じ字が12字続く所が1つも残らない割合は、30字の使い回しと100字の使い回しで何%ずつなのか？（似た文章探し）

答えは式で決まる。言いかえ方を替えたときの割合も式で出る。式の値を、乱数（種3479）で作った10万本ずつで確かめる。
共通の場の文章に写したときの割合（前後の字がたまたま合う分も入る）は、数えて出す。
"""
import csv, json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import *

REMAKES = tuple(347701 + i for i in range(5))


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


def band(v):
    """平均と幅。数や割合なので、幅の下は0で止める"""
    m, a, b = mean_band(v)
    return [m, max(a, 0.0), b]


def num(x, nd=4):
    """四捨五入して、3桁ごとの区切りを付けた文字（図の中の数字）"""
    s = f"{round_half_up(x, nd):,.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


CHECK_SEED = 3479
TIMES = 100000                                 # 使い回しをいくつ作って数えるか
LINE = 12
WAYS = (("each", "1字ずつ10%"), ("exact", "ちょうど1割の字数"), ("twos", "2字ずつの語を10%"), ("fives", "5字ずつの語を10%"))


def pct_no_run(size, line=LINE, change=CHANGE):
    """式：size 字の使い回しに、line 字の続きが1つも残らない割合（%）"""
    return 100 * no_run(size, line, 1 - change)


def pct_ways(size, line=LINE):
    """式：言いかえ方4通りの、line 字の続きが1つも残らない割合（%）。
    ちょうど1割（k 字）は、残る字を k＋1 個のすき間に分ける分け方のうち、どのすき間も line 字に届かない分の割合。
    語ごとは、語を1つの単位にして、line 字に届くだけの語が続けて残る所が1つもない割合"""
    k = size // 10; left = size - k
    short = sum((-1) ** j * comb(k + 1, j) * comb(left - j * line + k, k) for j in range(k + 2) if left >= j * line)
    word = lambda w: 100 * no_run(size // w, -(-line // w), 1 - CHANGE)
    return {"each": pct_no_run(size, line), "exact": 100 * short / comb(size, k), "twos": word(2), "fives": word(5)}


def count_ways(seed):
    """言いかえ方4通りで、12字の続きが1つも残らない割合（%）を数える"""
    g = np.random.default_rng([seed, 0]); o = {}
    for z in (30, 100):
        u = g.random((TIMES, z)); same = np.ones((TIMES, z), bool)
        two = np.repeat(g.random((TIMES, z // 2)) < CHANGE, 2, axis=1); five = np.repeat(g.random((TIMES, z // 5)) < CHANGE, 5, axis=1)
        hit = {"each": u < CHANGE, "exact": u.argsort(1).argsort(1) < z // 10, "twos": two, "fives": five}
        o[str(z)] = {k: {"none_pct": band(100 * (longest_same(~v, same) < LINE)), "changed_pct": float(100 * v.mean())} for k, v in hit.items()}
    return o


def in_texts(size):
    """共通の場の文章に写したときの割合（%）。写した所の前後や、言いかえた字のまわりがたまたま合う分も入る"""
    h = make_habit(); return band([100 * (split_pairs(one_set(r, habit=h, short=size, long=size))[1] < LINE).mean() for r in range(SETS)])


def main():
    out = checked(); L = tuple(range(8, 21)); Z = (15, 20, 30, 40, 50, 60, 80, 100, 150, 200)
    out["formula"] = {"main": {str(z): pct_no_run(z) for z in (30, 100)}, "by_line": {str(z): {str(x): pct_no_run(z, x) for x in L} for z in (30, 100)}, "by_size": {str(z): pct_no_run(z) for z in Z},
                      "by_change": {str(z): {str(q): pct_no_run(z, change=q) for q in (.05, .1, .2, .3)} for z in (30, 100)}}
    out["formula"]["ways"] = {str(z): pct_ways(z) for z in (30, 100)}
    out["count"] = count_ways(CHECK_SEED); out["count_times"] = TIMES
    out["remake"] = [{"seed": sd, "count": count_ways(sd)} for sd in REMAKES]
    out["in_texts"] = {str(z): in_texts(z) for z in (30, 100)}
    dump(out, "a3479_main.json"); F, C = out["formula"], out["count"]
    write(RES / "a3479_ways.csv", [{"way": k, "size": z, "none_pct": C[str(z)][k]["none_pct"][0], "low": C[str(z)][k]["none_pct"][1], "high": C[str(z)][k]["none_pct"][2], "formula_pct": F["ways"][str(z)][k], "changed_pct": C[str(z)][k]["changed_pct"]} for z in (30, 100) for k, _ in WAYS])
    write(DATA / "a3479_formula_by_size.csv", [{"size": z, "none_pct": pct_no_run(z)} for z in range(12, 201)])

    # 図1：字数ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); z = np.arange(12, 201); ax.plot(z, [pct_no_run(k) for k in z], color=GRAY, lw=2.6, label="式の値")
    ax.plot((30, 100), [C[k]["each"]["none_pct"][0] for k in ("30", "100")], "o", mfc="white", mec=BLUE, mew=2, ms=9, label="10万本ずつ作って数えた値")
    for k, dx in (("30", 10), ("100", -14)): ax.annotate(f"{k}字：式で{num(F['main'][k])}%", (int(k), F["main"][k]), xytext=(dx, 14), textcoords="offset points", fontsize=11)
    ax.set_xlim(8, 204); ax.set_ylim(0, 78); ax.set_xticks((12, 30, 50, 100, 150, 200)); ax.set(xlabel="使い回しの字数", ylabel="12字の続きが1つも残らない割合（%）"); ax.legend(frameon=False, fontsize=10); ax.set_title("短い使い回しほど、12字の続きが残らない（式で決まる）"); save(fig, "a3479_by_size.png", "出典：作成者が置いた架空の使い回しの字数と言いかえの割合（1字ずつ10%）から出した式の値と、乱数で数えた値（乱数の種 3479）")

    # 図2：言いかえ方
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3)); y = np.arange(4)[::-1]
    for ax, s, top in zip(axs, ("30", "100"), (33, .56)):
        q = [C[s][k]["none_pct"] for k, _ in WAYS]; ax.barh(y, [t[0] for t in q], .55, color="white", ec=BLUE, lw=1.8); ax.hlines(y, [t[1] for t in q], [t[2] for t in q], color=INK, lw=1.4)
        for b, t in zip(y, q): ax.text(t[2] + top * .015, b, f"{num(t[0], 3)}%", va="center", fontsize=10.5)
        ax.vlines([F["ways"][s][k] for k, _ in WAYS], y - .4, y + .4, color=GRAY, ls="--", lw=2, label="式の値", zorder=4); ax.set_yticks(y, [n for _, n in WAYS] if s == "30" else [""] * 4); ax.set_xlim(0, top); ax.set_xlabel("12字の続きが1つも残らない割合（%）"); ax.set_title(f"{s}字の使い回し", fontsize=12)
    axs[0].legend(frameon=False, fontsize=9.5, loc="lower right"); fig.suptitle("同じ1割でも、語ごとにまとまって変わると残らない割合は小さい（横の目盛りは2つで違う）", fontsize=13); fig.tight_layout(); save(fig, "a3479_by_way.png", "出典：作成者が置いた架空の使い回しを、10万本ずつ作って数えた（乱数の種 3479）。細い線は95%の幅")

    # 図3：線の字数
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for s, st, mk, at, ha in (("30", "-", "o", (8, -13), "left"), ("100", "--", "s", (-5, 8), "right")):
        v = [F["by_line"][s][str(x)] for x in L]; ax.plot(L, v, mk, ls=st, color=GRAY, ms=6, label=f"{s}字の使い回し")
        for x in (8, 12, 16, 20) if s == "30" else (12, 16, 20): ax.annotate(f"{num(F['by_line'][s][str(x)], 2)}%", (x, F["by_line"][s][str(x)]), xytext=(0, 9) if x == 8 else at, textcoords="offset points", ha="center" if x == 8 else ha, fontsize=9.5)
    ax.axvline(LINE, color=INK, ls=":", lw=1.2); ax.set_xticks(L); ax.set_xlim(7.4, 21.3); ax.set_ylim(0, 86); ax.set(xlabel="線（続いて同じになる字の数）", ylabel="その続きが1つも残らない割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("線を上げると、100字の使い回しでも残らない割合が増える"); save(fig, "a3479_by_line.png", "出典：作成者が置いた架空の使い回しの字数と言いかえの割合（1字ずつ10%）から出した式の値。縦の点線は線12字")


if __name__ == "__main__":
    main()
