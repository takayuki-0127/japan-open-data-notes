"""2915 正しく戻せた文字が平均で8割でも、1問ごとに見て7割〜9割だけ戻せた問題は1,000問のうち何問で、全部戻せた問題は何%なのか？（文字の置き換えパズル）

共通の場（場の種2913）、問題の種2915、1,000問、解き方②（2文字の組も使う、揺さぶり30回）、1,500文字。
1問ごとの戻せた割合が両端に分かれ、誤りが一部の問題に固まることを数える。
確かめ：1,000・2,000文字、揺さぶり0・5回、間違えた種類の数、本当の答えと見つけた答えの点数、文字ごとの割合の掛け算。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_texts, run_pair, run_rank, count2, pair_score, field_check, rounded, mean_band, share_band, ratio_band, q_inv,
                    FIELD_EXPECTED, FOLD, KICKS, RES, DATA, save, BLUE, GRAY, LIGHT, INK)

NO, N = 2915, 1000
SRC = "出典：作成者が置いた架空のデータ（記事2915、乱数の種 2913・2915）。解き方②（揺さぶり30回）、1,000問"
BINS = ("below_half", "half_to_70", "70_to_90", "90_to_all", "all")
NAMES = ("半分未満", "半分以上\n7割未満", "7割以上\n9割未満", "9割以上\n（全部は除く）", "全部")


def band(t, k=100):
    return {"mean": k * t[0], "low": k * t[1], "high": k * t[2]}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def groups(a):
    t, full = a["token"], a["full"]
    return [t < .5, (t >= .5) & (t < .7), (t >= .7) & (t < .9), (t >= .9) & ~full, full]


def summary(a, length):
    t, full = a["token"], a["full"]; g = groups(a); wrong = np.rint((1 - t) * length); srt = np.sort(wrong)[::-1]
    return {"mean_pct": band(mean_band(t)), "median_pct": 100 * float(q_inv(t, .5)), "sd_points": 100 * float(t.std(ddof=1)),
            "full_pct": band(share_band(full)), "full_problems": int(full.sum()),
            "middle_70_90_pct": band(share_band(g[2])), "at_least_90_pct": band(share_band(t >= .9)), "below_half_pct": band(share_band(g[0])),
            "problems": {k: int(m.sum()) for k, m in zip(BINS, g)},
            "wrong_letters_in_below_half_pct": band(ratio_band(wrong * g[0], wrong)),
            "wrong_letters_in_worst_quarter_pct": 100 * float(srt[:N // 4].sum() / srt.sum()),
            "mean_token_below_half_pct": 100 * float(t[g[0]].mean()), "mean_token_rest_pct": 100 * float(t[~g[0]].mean())}


def main():
    t0 = time.time()
    f = make_field(); Q, r, L = f["Q"], f["rate"], f["L"]
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "kicks": KICKS}
    X = FOLD[make_texts(Q, N, 2000, NO)]; A = {}
    out["by_length"] = {}
    for n in (1000, 1500, 2000):
        A[n] = run_pair(X[:, :n], r, L, NO); out["by_length"][str(n)] = summary(A[n], n)
        print(n, round(time.time() - t0, 1), flush=True)
    a = A[1500]; C, ok, tk = a["count"], a["ok"], a["token"]; seen = C > 0; bad = (seen & ~ok).sum(1)
    out["wrong_kinds_among_not_full"] = {"not_full": int((bad > 0).sum()), "1": int((bad == 1).sum()), "2": int((bad == 2).sum()), "3_5": int(((bad > 2) & (bad < 6)).sum()),
                                         "6_20": int(((bad > 5) & (bad < 21)).sum()), "21_or_more": int((bad > 20).sum()), "median": int(q_inv(bad[bad > 0], .5))}
    acc = (ok & seen).sum(0) / np.maximum(seen.sum(0), 1)
    out["letter_product_pct"] = 100 * float(np.where(seen, acc, 1).prod(1).mean())
    c2 = count2(X[:, :1500], 46); I = np.tile(np.arange(46), (N, 1)); st, sg = pair_score(c2, L, I), pair_score(c2, L, a["guess"]); m = bad > 0
    half = tk < .5
    out["scores_among_not_full"] = {"true_higher_pct": 100 * float((st > sg)[m].mean()), "found_higher_pct": 100 * float((st < sg)[m].mean()), "equal_problems": int((st == sg)[m].sum()),
                                    "true_higher_problems": int((st > sg)[m].sum()), "found_higher_problems": int((st < sg)[m].sum()),
                                    "below_half_true_higher_pct": 100 * float((st > sg)[half].mean())}
    out["rank_only_full_2000"] = int(run_rank(X, r, NO)["full"].sum())
    out["by_kicks_1500"] = {str(k): summary(run_pair(X[:, :1500], r, L, NO, k), 1500) for k in (0, 5)}; out["by_kicks_1500"]["30"] = out["by_length"]["1500"]
    s0 = sum(L[a["guess"][0, x], a["guess"][0, y]] for x, y in zip(X[0, :1499], X[0, 1:1500]))          # 点数を1組ずつ足す素朴な作り
    out["naive_check"] = {"score_equal": bool(s0 == sg[0]), "token_equal": bool(sum(a["guess"][0, x] == x for x in X[0, :1500]) == round(tk[0] * 1500))}
    with open(RES / "a2915_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)

    def row(name, s):
        return {**name, "mean_pct": s["mean_pct"]["mean"], "mean_low": s["mean_pct"]["low"], "mean_high": s["mean_pct"]["high"], "median_pct": s["median_pct"], **s["problems"],
                "wrong_letters_in_below_half_pct": s["wrong_letters_in_below_half_pct"]["mean"]}
    wcsv(RES / "by_length.csv", [row({"letters": int(n)}, s) for n, s in out["by_length"].items()])
    wcsv(RES / "by_kicks_1500.csv", [row({"kicks": int(k)}, s) for k, s in out["by_kicks_1500"].items()])
    wcsv(DATA / "problems_1500.csv", [{"problem": q + 1, "pct_right": 100 * float(tk[q]), "wrong_kinds": int(bad[q])} for q in range(N)])

    # 図1：1問ごとの戻せた割合
    fig, ax = plt.subplots(figsize=(8, 4.3)); s = out["by_length"]["1500"]
    ax.axvspan(70, 90, color=GRAY, alpha=.25, lw=0, label=f"7割以上9割未満：{s['problems']['70_to_90']}問")
    h = ax.hist(100 * tk, bins=np.arange(0, 101, 5), color=BLUE, label="1,500文字の文、1,000問")[0]
    ax.axvline(s["mean_pct"]["mean"], color=INK, ls=":", lw=1.8, label=f"平均 {s['mean_pct']['mean']:.1f}%")
    ax.set_xlim(0, 100); ax.set_ylim(0, h.max() * 1.1); ax.set_xticks(range(0, 101, 10)); ax.legend(frameon=False, fontsize=9.5, loc="upper center")
    ax.set_xlabel("1問ごとの、正しく戻せた文字の割合（%、5ポイント刻み）"); ax.set_ylabel("問題の数")
    ax.set_title("平均は8割前後でも、8割前後の問題はほとんどない")
    save(fig, "a2915_by_problem.png", SRC)

    # 図2：長さごとの分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = np.arange(5)
    for i, (n, c) in enumerate(((1000, LIGHT), (1500, BLUE), (2000, GRAY))):
        s = out["by_length"][str(n)]; v = list(s["problems"].values()); p = x + (i - 1) * .27
        ax.bar(p, v, .25, color=c, label=f"{n:,}文字（平均 {s['mean_pct']['mean']:.1f}%）")
        for q, w in zip(p, v):
            ax.text(q, w + 8, str(w), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(NAMES, fontsize=9.5); ax.set_ylim(0, 820); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(.2, 1))
    ax.set_xlabel("1問ごとの、正しく戻せた文字の割合"); ax.set_ylabel("問題の数（1,000問のうち）"); ax.set_title("文の長さを変えても、真ん中が少なく両端に分かれる")
    save(fig, "a2915_by_length.png", SRC, y=-0.05)

    # 図3：全部の誤りがどの問題にあるか
    fig, ax = plt.subplots(figsize=(8, 4.3)); w = np.sort(np.rint((1 - tk) * 1500))[::-1]; cum = np.append(0, np.cumsum(w) / w.sum() * 100); k = out["by_length"]["1500"]["problems"]["below_half"]
    ax.plot(np.arange(N + 1) / 10, cum, color=BLUE, lw=2.4, label="解き方②の1,000問")
    ax.plot([0, 100], [0, 100], color=GRAY, lw=1.6, label="どの問題も同じ数だけ誤るとき")
    ax.plot([k / 10] * 2, [0, cum[k]], color=INK, ls=":", lw=1.3); ax.plot([0, k / 10], [cum[k]] * 2, color=INK, ls=":", lw=1.3)
    ax.text(k / 10 + 2, cum[k] - 9, f"半分も戻せない{k}問に、誤った文字の{cum[k]:.1f}%", fontsize=10)
    ax.set_xlim(0, 100); ax.set_ylim(0, 104); ax.set_xlabel("誤った文字の多い順に並べた問題（1,000問に対する割合、%）"); ax.set_ylabel("誤った文字全部のうち、そこまでに入る割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("誤りは、4分の1に足りない問題に固まる")
    save(fig, "a2915_errors_gather.png", SRC + "、1,500文字")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
