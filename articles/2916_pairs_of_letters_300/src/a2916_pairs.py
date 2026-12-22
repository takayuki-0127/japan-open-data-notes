"""2916 よく続く2文字の組も使う解き方にすると、正しく戻せる文字の割合は、300文字の文で何ポイント上がるのか？（文字の置き換えパズル）

共通の場（場の種2913）、問題の種2916、2,000問。同じ問題を、解き方①（出る回数の順）と解き方②（2文字の組も使う、揺さぶり30回）で解いて比べる。
確かめ：100・1,000文字（1,000問ずつ）、揺さぶり0・5・10・30・100回（頭の1,000問）、②の方が低い問題、本当の答えとの点数の比べ。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_texts, run_pair, run_rank, count2, pair_score, field_check, rounded, mean_band, share_band, ratio_band, q_inv,
                    FIELD_EXPECTED, FOLD, KICKS, RES, DATA, save, BLUE, ORANGE, INK)

NO = 2916
SRC = "出典：作成者が置いた架空のデータ（記事2916、乱数の種 2913・2916）"


def band(t, k=100):
    return {"mean": k * t[0], "low": k * t[1], "high": k * t[2]}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def q3(v):
    return {f"q{int(100 * q)}": 100 * float(q_inv(v, q)) for q in (.1, .5, .9)}


def compare(a, b):
    """②の結果 a と①の結果 b を、同じ問題どうしで比べる"""
    d = a["token"] - b["token"]
    return {"problems": len(d), "pair": {**band(mean_band(a["token"])), **q3(a["token"])}, "rank": {**band(mean_band(b["token"])), **q3(b["token"])},
            "gain": {**band(mean_band(d)), **q3(d)}, "ratio": band(ratio_band(a["token"], b["token"]), 1),
            "lower_pct": band(share_band(d < 0)), "same_problems": int((d == 0).sum()), "pair_full": int(a["full"].sum()), "rank_full": int(b["full"].sum())}


def main():
    t0 = time.time()
    f = make_field(); Q, r, L = f["Q"], f["rate"], f["L"]
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "kicks": KICKS}
    X = FOLD[make_texts(Q, 2000, 1000, NO)]; A, B = {}, {}; out["by_length"] = {}
    for n, m in ((100, 1000), (300, 2000), (1000, 1000)):
        A[n], B[n] = run_pair(X[:m, :n], r, L, NO), run_rank(X[:m, :n], r, NO); out["by_length"][str(n)] = compare(A[n], B[n])
        print(n, round(time.time() - t0, 1), flush=True)
    a, b = A[300]["token"], B[300]["token"]; Y = X[:1000, :300]
    c2 = count2(Y, 46); true = pair_score(c2, L, np.tile(np.arange(46), (1000, 1)))
    out["by_kicks_300"] = {}
    for k in (0, 5, 10, 30, 100):
        z = {key: v[:1000] for key, v in A[300].items()} if k == KICKS else run_pair(Y, r, L, NO, k)       # 30回は、2,000問の頭の1,000問と同じ
        s = compare(z, {key: v[:1000] for key, v in B[300].items()}); found = pair_score(c2, L, z["guess"])
        s["found_higher_than_true_pct"] = band(share_band(found > true)); s["true_higher_than_found_pct"] = band(share_band(found < true)); out["by_kicks_300"][str(k)] = s
        print("kicks", k, round(time.time() - t0, 1), flush=True)
    g = A[300]["guess"]                      # 素朴な確かめ：2問で、どの2つを入れかえても点数が上がらないか。点数は1組ずつ足す
    worst = -1e9
    for q in range(2):
        sc = lambda h: sum(L[h[x], h[y]] for x, y in zip(Y[q][:-1], Y[q][1:])); base = sc(g[q])
        for i in range(46):
            for j in range(i):
                h = g[q].copy(); h[i], h[j] = h[j], h[i]; worst = max(worst, float(sc(h) - base))
    out["naive_check"] = {"problems": 2, "best_remaining_gain": worst}
    with open(RES / "a2916_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)

    def row(name, s):
        return {**name, "problems": s["problems"], "rank_pct": s["rank"]["mean"], "pair_pct": s["pair"]["mean"], "pair_low": s["pair"]["low"], "pair_high": s["pair"]["high"], "pair_median": s["pair"]["q50"],
                "gain": s["gain"]["mean"], "gain_low": s["gain"]["low"], "gain_high": s["gain"]["high"], "pair_lower_pct": s["lower_pct"]["mean"], "pair_full_problems": s["pair_full"]}
    wcsv(RES / "by_length.csv", [row({"letters": int(n)}, s) for n, s in out["by_length"].items()])
    wcsv(RES / "by_kicks_300.csv", [row({"kicks": int(k)}, s) for k, s in out["by_kicks_300"].items()])
    wcsv(DATA / "problems_300.csv", [{"problem": q + 1, "rank_pct": 100 * float(b[q]), "pair_pct": 100 * float(a[q])} for q in range(2000)])

    L1, L2 = "解き方①（出る回数の順）", "解き方②（2文字の組も使う、揺さぶり30回）"
    # 図1：長さごとの①と②
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3); S = list(out["by_length"].values())
    for i, (nm, c, lb) in enumerate((("rank", ORANGE, L1), ("pair", BLUE, L2))):
        v = [s[nm] for s in S]; p = x + (i - .5) * .36
        ax.bar(p, [z["mean"] for z in v], .33, color=c, label=lb); ax.errorbar(p, [z["mean"] for z in v], yerr=[z["high"] - z["mean"] for z in v], fmt="none", ecolor=INK, capsize=3, lw=1)
        for q, z in zip(p, v):
            ax.text(q, z["high"] + 1.3, f"{z['mean']:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(n):,}文字\n（{s['problems']:,}問）\n差 +{s['gain']['mean']:.1f}ポイント" for n, s in out["by_length"].items()])
    ax.set_ylim(0, 85); ax.set_ylabel("正しく戻せた文字の割合（%、平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("2文字の組も使う得は、文が長いほど大きい")
    save(fig, "a2916_by_length.png", SRC + "。縦の細い線は平均の幅", y=-0.05)

    # 図2：1問ごとの散らばり
    fig, ax = plt.subplots(figsize=(8, 4.3)); e = np.arange(0, 101, 5)
    ax.hist(100 * a, bins=e, color=BLUE, label=L2); ax.hist(100 * b, bins=e, histtype="step", color=ORANGE, lw=2.4, label=L1)
    ax.axvline(100 * a.mean(), color=INK, ls=":", lw=1.6, label=f"解き方②の平均 {100 * a.mean():.1f}%")
    ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 10)); ax.legend(frameon=False, fontsize=9.5); ax.set_xlabel("1問ごとの、正しく戻せた文字の割合（%、5ポイント刻み）"); ax.set_ylabel("問題の数（2,000問のうち）")
    ax.set_title("300文字では、大きく上がる問題と、ほとんど上がらない問題に分かれる")
    save(fig, "a2916_by_problem.png", SRC + "。300文字")

    # 図3：揺さぶりの回数
    fig, ax = plt.subplots(figsize=(8, 4.3)); K = list(out["by_kicks_300"].items()); x = np.arange(len(K)); v = [s["pair"] for _, s in K]
    ax.errorbar(x, [z["mean"] for z in v], yerr=[z["high"] - z["mean"] for z in v], color=BLUE, marker="o", lw=2, capsize=3, label="解き方②（2文字の組も使う）")
    ax.axhline(K[0][1]["rank"]["mean"], color=ORANGE, lw=2, label=L1)
    for i, z in enumerate(v):
        ax.text(i - .04, z["high"] + 1.2, f"{z['mean']:.1f}%", ha="center", fontsize=9.5)
    ax.text(len(K) - 1, K[0][1]["rank"]["mean"] + 1, f"{K[0][1]['rank']['mean']:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}回" + ("\n（主な置き方）" if int(k) == KICKS else "") for k, _ in K]); ax.set_ylim(0, 52); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xlabel("揺さぶってやり直す回数"); ax.set_ylabel("正しく戻せた文字の割合（%、平均）"); ax.set_title("解き方②の値は、探す手間をかけるほど上がる")
    save(fig, "a2916_by_kicks.png", SRC + "。300文字、頭の1,000問。縦の細い線は平均の幅。横の間隔は回数に比例しない", y=-0.07)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
