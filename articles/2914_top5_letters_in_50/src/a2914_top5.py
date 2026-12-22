"""2914 50文字の文では、文字の出る回数の順位が、文章の集まり全体の順位と、上位5文字のうち何文字入れかわるのか？（文字の置き換えパズル）

共通の場（場の種2913）、問題の種2914、5,000問。文の上位5文字のうち、表の上位5文字に入らない文字の数を数える。
同じ回数で並んだ文字はでたらめに選ぶ（乱数 [2914, 20]）。
確かめ：長さ、上位3・10文字、文ごとのくせなし、続き方もくせもない引き方（乱数 [2914, 21]・[2914, 22]）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_texts, count1, field_check, rounded, mean_band, share_band, FIELD_EXPECTED, FOLD, KANA46, LENGTHS,
                    RES, DATA, save, GREEN, GRAY, INK)

NO, N = 2914, 5000
SRC = "出典：作成者が置いた架空のデータ（記事2914、乱数の種 2913・2914）"


def band(t, k=1):
    return {"mean": k * t[0], "low": k * t[1], "high": k * t[2]}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def order(C, stream=20):
    """回数の多い順の文字の番号［問題×文字］。同じ回数はでたらめな順"""
    return np.argsort(-(C + np.random.default_rng([NO, stream]).random(C.shape) * .5), 1)


def outside(o, top, m):
    return m - np.isin(o[:, :m], top[:m]).sum(1)


def main():
    t0 = time.time()
    f = make_field(); Q, r = f["Q"], f["rate"]
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    top = np.argsort(-r, kind="stable"); out["table_top10"] = "".join(KANA46[i] for i in top[:10])
    out["table_top10_pct"] = [100 * float(r[i]) for i in top[:10]]
    X = FOLD[make_texts(Q, N, 2000, NO)]; X0 = FOLD[make_texts(Q, N, 2000, NO, 0)]
    rows = []; inn = {}
    for n in LENGTHS:
        o, o0 = order(count1(X[:, :n], 46)), order(count1(X0[:, :n], 46))
        for m in (5, 3, 10):
            u, w = outside(o, top, m), mean_band(outside(o0, top, m))
            rows.append({"top": m, "letters": n, **band(mean_band(u)), "same_members_pct": 100 * float((u == 0).mean()),
                         "same_order_pct": 100 * float((o[:, :m] == top[:m]).all(1).mean()),
                         "no_habit_mean": w[0], "no_habit_low": w[1], "no_habit_high": w[2]})
        inn[n] = np.bincount(o[:, :5].ravel(), minlength=46) / N * 100
        if n == 50:
            o50, u5 = o, outside(o, top, 5)
            out["distribution_50"] = [{"changed": k, "problems": int((u5 == k).sum()), "pct": 100 * float((u5 == k).mean())} for k in range(6)]
            out["three_or_more_50_pct"] = band(share_band(u5 >= 3), 100)
            out["top1_is_table_top1_50_pct"] = band(share_band(o[:, 0] == top[0]), 100)
            out["same_members_but_order_differs_50"] = int(((u5 == 0) & ~(o[:, :5] == top[:5]).all(1)).sum())
    out["by_length"] = rows
    C = count1(X[:, :50], 46); S = -np.sort(-C, 1)
    out["counts_50"] = {"fifth_mean": float(S[:, 4].mean()), "tie_5th_6th_pct": band(share_band(S[:, 4] == S[:, 5]), 100),
                        "expected_by_table_rank_1": 50 * float(r[top[0]]), "expected_by_table_rank_5": 50 * float(r[top[4]]),
                        "expected_by_table_rank_10": 50 * float(r[top[9]])}
    ind = np.random.default_rng([NO, 21]).multinomial(50, r / r.sum(), N)
    out["independent_50"] = band(mean_band(outside(order(ind, 22), top, 5)))
    same = 0                                 # 1文字ずつ数える素朴な作りと照らす：上位5文字の回数と、入れかわった数
    for q in range(20):
        s = [KANA46[i] for i in X[q, :50]]; c = {k: s.count(k) for k in KANA46}; five = [KANA46[i] for i in o50[q, :5]]
        same += [c[k] for k in five] == sorted(c.values(), reverse=True)[:5] and sum(k not in out["table_top10"][:5] for k in five) == u5[q]
    out["naive_check"] = {"problems": 20, "same": int(same)}
    with open(RES / "a2914_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    wcsv(RES / "by_length.csv", rows)
    wcsv(RES / "letters_in_top5.csv", [{"table_rank": k + 1, "letter": KANA46[i], "table_pct": 100 * float(r[i]),
                                        **{f"in_top5_pct_{n}": float(inn[n][i]) for n in LENGTHS}} for k, i in enumerate(top)])
    wcsv(DATA / "changed_letters_50.csv", out["distribution_50"])
    wcsv(DATA / "example_5problems.csv", [{"problem": q + 1, "text_50": "".join(KANA46[i] for i in X[q, :50]),
                                           "top5_in_text": "".join(KANA46[i] for i in o50[q, :5]), "counts": "-".join(str(int(C[q, i])) for i in o50[q, :5]),
                                           "changed": int(u5[q])} for q in range(5)])

    # 図1：何文字入れかわるか
    fig, ax = plt.subplots(figsize=(8, 4.2)); d = out["distribution_50"]; m5 = next(x for x in rows if x["top"] == 5 and x["letters"] == 50)
    ax.bar(range(6), [x["pct"] for x in d], color=GREEN, width=.62, label="50文字の文、5,000問")
    ax.axvline(m5["mean"], color=INK, ls=":", lw=1.6, label=f"平均 {m5['mean']:.2f}文字")
    for x in d:
        ax.text(x["changed"], x["pct"] + .9, f"{x['pct']:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{k}文字" for k in range(6)]); ax.set_ylim(0, 50); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlabel("文の上位5文字のうち、表の上位5文字に入らない文字の数"); ax.set_ylabel("問題の割合（%）")
    ax.set_title("50文字の文では、上位5文字の半分ほどが別の文字")
    save(fig, "a2914_changed_50.png", SRC + "。5位が同じ回数で並ぶときはでたらめに選ぶ")

    # 図2：長さで変わる
    fig, ax = plt.subplots(figsize=(8, 4.3)); z = [x for x in rows if x["top"] == 5]; x = np.arange(5)
    ax.errorbar(x, [w["mean"] for w in z], yerr=[w["high"] - w["mean"] for w in z], color=GREEN, marker="o", lw=2, capsize=3, label="文ごとのくせがある（主な場）")
    ax.errorbar(x, [w["no_habit_mean"] for w in z], yerr=[w["no_habit_high"] - w["no_habit_mean"] for w in z], color=GRAY, marker="s", lw=2, capsize=3, label="文ごとのくせをなくす")
    for i, w in enumerate(z):
        ax.text(i + .06, w["mean"] + .1, f"{w['mean']:.2f}", fontsize=9)
        ax.text(i - .06, w["no_habit_mean"] - .24, f"{w['no_habit_mean']:.2f}", fontsize=9, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}" for n in LENGTHS]); ax.set_ylim(0, 3); ax.set_xlim(-.4, 4.5); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xlabel("文の長さ（文字）"); ax.set_ylabel("上位5文字のうち入れかわる数（平均）"); ax.set_title("長くすると入れかわりは減るが、くせの分は残る")
    save(fig, "a2914_by_length.png", SRC + "。5,000問ずつの平均")

    # 図3：どの文字が上位5に入るか
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); x = np.arange(15); w = .4
    ax.bar(x - w / 2, inn[50][top[:15]], w, color=GREEN, label="50文字の文"); ax.bar(x + w / 2, inn[2000][top[:15]], w, color=GRAY, label="2,000文字の文")
    ax.axvline(4.5, color=INK, ls=":", lw=1.2); ax.text(4.42, 104, "表の上位5文字", ha="right", fontsize=9); ax.text(4.6, 104, "表の6位から下", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{KANA46[i]}\n{100*r[i]:.1f}%" for i in top[:15]], fontsize=9.5); ax.set_ylim(0, 112)
    ax.set_xlabel("文字（表の順位の順）と、表の割合"); ax.set_ylabel("文の上位5文字に入った問題の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("50文字では、表の6位から下の文字も上位5文字によく入る")
    save(fig, "a2914_letters_in_top5.png", SRC + "。文字の割合は作成者が置いた値から作った表。16位から下の文字は描いていない", y=-0.05)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
