"""2913 出る回数の順に当てはめる解き方で、300文字の文は正しく戻せる文字が何%で、2,000文字の文では何%なのか？（文字の置き換えパズル）

共通の場（場の種2913）。問題の種だけは 29130 にする（2913 だと、表を作る集まりと、文ごとのくせ・文の文字を引く乱数が同じになるため）。
同じ5,000問の文を頭から50〜2,000文字ぶん使って解き、戻せた文字の割合を比べる。
確かめ：20,000文字まで伸ばした500問、文ごとのくせをなくした500問、場を作り直した5通り。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
from common import (make_field, make_texts, make_key, encode, count1, solve_rank, run_rank, field_check, rounded, mean_band, ratio_band, share_band,
                    q_inv, FIELD_EXPECTED, FOLD, KANA46, RES, DATA, save, ORANGE, GRAY, INK)

SEED = 29130
SRC = "出典：作成者が置いた架空のデータ（記事2913、乱数の種 2913・29130）"
LENS = (50, 100, 300, 500, 1000, 1500, 2000)


def pct(v):
    m, a, b = mean_band(v)
    return {"mean": 100 * m, "low": 100 * a, "high": 100 * b}


def spread(v):
    return {"q10": 100 * float(q_inv(v, .1)), "q50": 100 * float(q_inv(v, .5)), "q90": 100 * float(q_inv(v, .9)),
            "min": 100 * float(v.min()), "max": 100 * float(v.max()), "sd": 100 * float(v.std(ddof=1))}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def naive_check(X, rate, n=20):
    """1文字ずつ数える素朴な作りで n 問を解き、正しく戻せた文字の数が同じかを見る"""
    a = run_rank(X, rate, SEED)["token"][:n]
    key = make_key(len(X), 46, SEED)
    lets = sorted(range(46), key=lambda j: (-rate[j], j)); same = 0
    for q in range(n):
        s = [int(key[q][c]) for c in X[q]]
        codes = sorted(range(46), key=lambda j: (-s.count(j), j)); back = dict(zip(codes, lets))
        same += sum(back[m] == c for m, c in zip(s, X[q])) == round(a[q] * len(s))
    return {"problems": n, "same": int(same)}


def main():
    t0 = time.time()
    f = make_field(); Q, r = f["Q"], f["rate"]
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    X = FOLD[make_texts(Q, 5000, 2000, SEED)]
    R = {n: run_rank(X[:, :n], r, SEED) for n in LENS}; T = {n: R[n]["token"] for n in LENS}
    out["main"] = {str(n): {**pct(T[n]), **spread(T[n]), "kinds": float(R[n]["n_kind"].mean()),
                            "full_problems": int(R[n]["full"].sum())} for n in LENS}
    d = T[2000] - T[300]; q = ratio_band(T[2000], T[300])
    out["diff_2000_minus_300"] = {**pct(d), "ratio": q[0], "ratio_low": q[1], "ratio_high": q[2],
                                  "problems_2000_lower_pct": [100 * v for v in share_band(d < 0)]}
    out["chance_pct"] = 100 / 46
    out["table_top10"] = {KANA46[i]: 100 * float(r[i]) for i in np.argsort(-r, kind="stable")[:10]}
    out["naive_check"] = naive_check(X[:, :300], r)
    print("main", round(time.time() - t0, 1), flush=True)

    long = {}
    for nm, sd in (("habit", .2), ("no_habit", 0)):
        Y = FOLD[make_texts(Q, 500, 20000, 291301, sd)]
        long[nm] = {str(n): pct(run_rank(Y[:, :n], r, SEED)["token"]) for n in (300, 1000, 2000, 5000, 10000, 20000)}
    out["long_500problems"] = long
    print("long", round(time.time() - t0, 1), flush=True)
    rem = []
    for k in range(1, 6):
        g = make_field(291300 + k); Y = FOLD[make_texts(g["Q"], 2000, 2000, 291310 + k)]
        a, b = (run_rank(Y[:, :n], g["rate"], SEED)["token"] for n in (300, 2000))
        rem.append({"field_seed": 291300 + k, "problem_seed": 291310 + k, "pct_300": pct(a)["mean"], "pct_2000": pct(b)["mean"],
                    "diff": pct(b - a)["mean"], "diff_low": pct(b - a)["low"], "diff_high": pct(b - a)["high"]})
    out["remade_fields"] = rem
    with open(RES / "a2913_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    wcsv(RES / "by_length.csv", [{"letters": n, **out["main"][str(n)]} for n in LENS])
    wcsv(RES / "long_texts.csv", [{"habit": nm, "letters": n, **v} for nm in long for n, v in long[nm].items()])
    wcsv(RES / "remade_fields.csv", rem)
    e = np.arange(0, 61, 2); assert max(T[300].max(), T[2000].max()) < .6; H = {n: np.histogram(100 * T[n], e)[0] for n in (300, 2000)}
    wcsv(DATA / "problems_by_pct.csv", [{"from_pct": int(a), "problems_300": int(H[300][i]), "problems_2000": int(H[2000][i])} for i, a in enumerate(e[:-1])])
    key = make_key(5000, 46, SEED); G = solve_rank(count1(encode(X[:, :300], key), 46), r)
    wcsv(DATA / "example_first20.csv", [{"place": t + 1, "letter": KANA46[X[0, t]], "mark": int(key[0, X[0, t]]) + 1,
                                         "answer": KANA46[G[0, key[0, X[0, t]]]]} for t in range(20)])

    # 図1：文の長さと戻せた割合
    fig, ax = plt.subplots(figsize=(8, 4.3)); v = [out["main"][str(n)] for n in LENS]; x = np.arange(len(LENS))
    ax.bar(x, [z["mean"] for z in v], color=ORANGE, width=.6, label="解き方①（出る回数の順）、5,000問の平均")
    ax.errorbar(x, [z["mean"] for z in v], yerr=[z["high"] - z["mean"] for z in v], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.axhline(100 / 46, color=INK, ls=":", lw=1.3, label="でたらめに当てはめたとき（46分の1、式）")
    for i, z in enumerate(v):
        ax.text(i, z["high"] + .4, f"{z['mean']:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}" for n in LENS]); ax.set_ylim(0, 25)
    ax.set_xlabel("文の長さ（文字）"); ax.set_ylabel("正しく戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("300文字で13%弱、2,000文字でも18%あまり")
    save(fig, "a2913_by_length.png", SRC + "。縦の細い線は平均の幅。言葉の意味は使わない解き方で、人が解ける割合ではない")

    # 図2：長くしたときの頭打ち
    fig, ax = plt.subplots(figsize=(8, 4.3)); ns = [int(n) for n in long["habit"]]
    for nm, c, lb in (("habit", ORANGE, "文ごとのくせがある（主な場）"), ("no_habit", GRAY, "文ごとのくせをなくす")):
        z = list(long[nm].values()); y = [w["mean"] for w in z]
        ax.errorbar(ns, y, yerr=[w["high"] - w["mean"] for w in z], color=c, marker="o", ms=5, capsize=3, lw=2, label=lb)
        for n, u in zip(ns, y):
            ax.text(n, u + (3.4 if nm == "no_habit" else -5.2), f"{u:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(100 / 46, color=INK, ls=":", lw=1.3, label="でたらめに当てはめたとき（式）")
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(ns)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{n:,}" for n in ns]); ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlabel("文の長さ（文字。横は、何倍になるかが同じ幅になる目もり）"); ax.set_ylabel("正しく戻せた文字の割合（%）")
    ax.set_title("くせのある文は、20,000文字まで伸ばしても2割あまりで頭打ち")
    save(fig, "a2913_long_texts.png", "出典：作成者が置いた架空のデータ（記事2913、乱数の種 2913・291301・29130）。解き方①、500問ずつの平均")

    # 図3：問題ごとの散らばり
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.hist(100 * T[300], bins=e, color=ORANGE, label="300文字")
    ax.hist(100 * T[2000], bins=e, histtype="step", color=INK, lw=1.8, label="2,000文字")
    ax.set_xlim(0, 60); ax.set_xlabel("1問ごとの、正しく戻せた文字の割合（%、2ポイント刻み）"); ax.set_ylabel("問題の数（5,000問のうち）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("同じ長さでも、1問ごとの戻せた割合は大きく散らばる")
    save(fig, "a2913_by_problem.png", SRC + "。解き方①（出る回数の順）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
