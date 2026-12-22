"""2920 濁点の付く文字を別の文字と数えるか、元の文字にまとめるかで、300文字の文の戻せる割合はどれだけ違うのか？（文字の置き換えパズル）

共通の場（場の種2913）と同じ作りの文5,000本（種2920）を、濁点・半濁点の付く文字も別の印にした71種類の問題と、
元の文字にまとめた46種類の問題にして、同じ解き方で戻す。採点だけをゆるめた場合と、2文字の組も使う解き方でも比べる。
"""
import json
from common import *

NO, N, M = 2920, 5000, 500
LENS = (300, 1000, 2000)
MARKED = np.array([c in "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ" for c in KANA71])
SRC = "出典：作成者が置いた架空のデータ（記事2920）"


def pct(t):
    return [100 * float(v) for v in t]


def compare(a, b, n):
    """a＝71種類の成績、b＝46種類の成績。loose＝71種類で解き、元の文字まで合えば正しいとする採点"""
    loose = (a["count"] * (FOLD[a["guess"]] == FOLD[None])).sum(1) / n
    return {"k71": pct(mean_band(a["token"])), "k46": pct(mean_band(b["token"])), "merged_minus_separate": pct(mean_band(b["token"] - a["token"])),
            "ratio": list(ratio_band(b["token"], a["token"])), "k71_loose": pct(mean_band(loose)), "k46_minus_loose": pct(mean_band(b["token"] - loose)), "loose_minus_k71": pct(mean_band(loose - a["token"])),
            "merged_lower_pct": pct(share_band(b["token"] < a["token"])), "kinds_71": float(a["n_kind"].mean()), "kinds_46": float(b["n_kind"].mean()),
            "full_71": int(a["full"].sum()), "full_46": int(b["full"].sum())}, loose


def main():
    f = make_field(); got = rounded(field_check(f)); r, L, r71, L71 = f["rate"], f["L"], f["rate71"], f["L71"]
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "n_problems": N, "n_problems_pair_solver": M, "kicks": KICKS}
    X = make_texts(f["Q"], N, max(LENS), NO); Y = FOLD[X]
    out["example_first10"] = {"71": "".join(KANA71[i] for i in X[0, :10]), "46": "".join(KANA46[i] for i in Y[0, :10])}
    out["marked_rate_pct"] = float(100 * RATE71[MARKED].sum()); out["marked_in_texts_300_pct"] = float(100 * MARKED[X[:, :300]].mean())
    out["chance_pct"] = {"71": 100 / 71, "46": 100 / 46}
    out["rank_solver"], out["pair_solver"] = {}, {}
    for n in LENS:
        a, b = run_rank(X[:, :n], r71, NO), run_rank(Y[:, :n], r, NO); out["rank_solver"][str(n)], loose = compare(a, b, n)
        if n == 300:
            with open(DATA / "problems_300.csv", "w", encoding="utf-8") as h:
                h.write("problem,separate_71_pct,separate_71_loose_pct,merged_46_pct\n")
                for q in range(N):
                    h.write(f"{q + 1},{100 * a['token'][q]:.4f},{100 * loose[q]:.4f},{100 * b['token'][q]:.4f}\n")
            # 1文字ずつ戻して数える素朴な採点との照らし合わせ（100問）
            ok = True
            for q in range(100):
                ok &= abs(np.mean([a["guess"][q][c] == c for c in X[q, :n]]) - a["token"][q]) < 1e-12
                ok &= abs(np.mean([FOLD[a["guess"][q][c]] == FOLD[c] for c in X[q, :n]]) - loose[q]) < 1e-12
                ok &= abs(np.mean([b["guess"][q][c] == c for c in Y[q, :n]]) - b["token"][q]) < 1e-12
            out["naive_equal_100"] = bool(ok)
    print("rank done", flush=True)
    for n in (300, 1000):
        out["pair_solver"][str(n)], _ = compare(run_pair(X[:M, :n], r71, L71, NO), run_pair(Y[:M, :n], r, L, NO), n); print("pair", n, flush=True)
    with open(RES / "a2920_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    with open(RES / "merged_vs_separate.csv", "w", encoding="utf-8") as h:
        h.write("solver,length,value,mean,lo,hi\n")
        for s, nm in (("rank_solver", "出る回数の順"), ("pair_solver", "2文字の組も使う（揺さぶり30回）")):
            for n, d in out[s].items():
                for k in ("k71", "k71_loose", "k46", "merged_minus_separate", "k46_minus_loose"):
                    h.write(f"{nm},{n},{k}," + ",".join(f"{v:.6f}" for v in d[k]) + "\n")

    def bars(ax, x, ds, c, w=.36, off=.6):
        for k, (key_, col, l) in enumerate((("k71", GRAY, "別の文字と数える（71種類）"), ("k46", c, "元の文字にまとめる（46種類）"))):
            m = np.array([d[key_][0] for d in ds]); e = np.array([[d[key_][0] - d[key_][1], d[key_][2] - d[key_][0]] for d in ds]).T
            ax.bar(x + (k - .5) * w * 1.05, m, w, color=col, label=l, yerr=e, capsize=3, ecolor=INK)
            for i in range(len(x)):
                ax.text(x[i] + (k - .5) * w * 1.05, ds[i][key_][2] + off, f"{round_half_up(m[i], 2):.2f}%", ha="center", fontsize=9.5)
    # 図1：300文字、採点だけをゆるめた場合もならべる
    d = out["rank_solver"]["300"]; fig, ax = plt.subplots(figsize=(8, 4.6)); ks = ("k71", "k71_loose", "k46"); m = np.array([d[k][0] for k in ks])
    lab = ("別の文字と数える\n（71種類）", "71種類で解き、\n元の文字まで合えば\n正しいとする", "元の文字にまとめる\n（46種類）")
    for i, (c, l) in enumerate(((GRAY, "71種類の問題"), (LIGHT, "71種類の問題で、採点だけゆるめる"), (ORANGE, "46種類の問題"))):
        ax.bar(i, m[i], .5, color=c, label=l, yerr=[[m[i] - d[ks[i]][1]], [d[ks[i]][2] - m[i]]], capsize=4, ecolor=INK); ax.text(i, d[ks[i]][2] + .25, f"{round_half_up(m[i], 2):.2f}%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 18); ax.set_ylabel("戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("採点をゆるめるだけでは、差はほとんど縮まらない")
    save(fig, "a2920_merged_300.png", SRC + "。300文字の文5,000問、出る回数の順に当てはめる解き方。縦の線は幅", y=-.05)
    # 図2：長さ
    fig, ax = plt.subplots(figsize=(8, 4.6)); bars(ax, np.arange(3), [out["rank_solver"][str(n)] for n in LENS], ORANGE, off=.3)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{n:,}文字" for n in LENS]); ax.set_ylim(0, 25); ax.set_ylabel("戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("長い文でも、まとめた問題の方が高い")
    save(fig, "a2920_by_length.png", SRC + "。5,000問、出る回数の順に当てはめる解き方。縦の線は幅", y=-.03)
    # 図3：2文字の組も使う解き方
    fig, ax = plt.subplots(figsize=(8, 4.6)); bars(ax, np.arange(2), [out["pair_solver"][str(n)] for n in (300, 1000)], BLUE, off=1.2)
    ax.set_xticks(range(2)); ax.set_xticklabels(["300文字", "1,000文字"]); ax.set_ylim(0, 100); ax.set_ylabel("戻せた文字の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("2文字の組も使う解き方（揺さぶり30回）では、差がもっと開く")
    save(fig, "a2920_pair_solver.png", SRC + "。はじめの500問。縦の線は幅", y=-.03)


if __name__ == "__main__":
    main()
