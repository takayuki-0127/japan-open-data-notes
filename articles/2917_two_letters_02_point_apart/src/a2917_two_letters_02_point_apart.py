"""2917 出る割合の差が0.2ポイントの2つの文字は、1,000文字の文で何%の問題で順位が逆になるのか？（文字の置き換えパズル）

共通の場（場の種2913）と同じ作りの文を10,000本作り（種2917）、割合の差が0.2ポイントの2文字を3組えらんで、
割合の小さい方の文字が多く出た文（順位が逆）と、同じ回数の文を数える。文の長さと、文ごとのくせの有無を変えて確かめる。
"""
import json
from math import erf, sqrt
from common import *

NO, N = 2917, 10000
LENS = (300, 1000, 2000)
PAIRS = ("はに", "おら", "ほめ")
SRC = "出典：作成者が置いた架空のデータ（記事2917）"


def pct(t):
    return [100 * float(v) for v in t]


def formula(p, q, n):
    """左右対称の山で近づけた、回数の順が逆になる割合（%）。続き方と文ごとのくせは入らない"""
    z = (-.5 - n * (p - q)) / sqrt(n * (p + q - (p - q) ** 2))
    return 100 * .5 * (1 + erf(z / sqrt(2)))


def main():
    f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows, diffs, naive = [], {}, True
    for sd in (HABIT_SD, 0):
        X = FOLD[make_texts(f["Q"], N, max(LENS), NO, sd)]
        if sd:
            out["example_first10"] = "".join(KANA46[i] for i in X[0, :10])
        for n in LENS:
            C = count1(X[:, :n], 46)
            for x, y in PAIRS:
                i, j = KANA46.index(x), KANA46.index(y); a, b = C[:, i], C[:, j]
                if sd and n == 1000:
                    diffs[x + y] = a - b
                    for k in range(100):            # 1文字ずつ数える素朴な作りとの照らし合わせ
                        s = "".join(KANA46[c] for c in X[k, :n]); naive &= s.count(x) == a[k] and s.count(y) == b[k]
                rev, tie = pct(share_band(a < b)), pct(share_band(a == b))
                rows.append({"habit": "あり" if sd else "なし", "pair": x + "・" + y, "rate_large_pct": float(100 * RATE46[i]), "rate_small_pct": float(100 * RATE46[j]),
                             "length": n, "reversed_pct": rev[0], "reversed_lo": rev[1], "reversed_hi": rev[2], "tie_pct": tie[0], "tie_lo": tie[1], "tie_hi": tie[2],
                             "formula_reversed_pct": formula(RATE46[i], RATE46[j], n), "mean_count_large": float(a.mean()), "mean_count_small": float(b.mean()),
                             "mean_diff": float((a - b).mean()), "sd_diff": float((a - b).std(ddof=1))})
    out["n_problems"] = N
    out["table_rate_pct"] = {c: float(100 * f["rate"][KANA46.index(c)]) for p in PAIRS for c in p}
    out["naive_count_equal_100"] = bool(naive)
    out["rows"] = rows
    with open(RES / "a2917_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    with open(RES / "reversed_by_length.csv", "w", encoding="utf-8") as h:
        ks = list(rows[0]); h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(DATA / "count_difference_1000.csv", "w", encoding="utf-8") as h:
        h.write("pair,difference,problems\n")
        for p in PAIRS:
            for v, c in zip(*np.unique(diffs[p], return_counts=True)):
                h.write(f"{p[0]}・{p[1]},{v},{c}\n")

    get = lambda hb, p, n: next(r for r in rows if r["habit"] == hb and r["pair"] == p[0] + "・" + p[1] and r["length"] == n)
    lab = lambda p: f"{p[0]}・{p[1]}\n（{100*RATE46[KANA46.index(p[0])]:.2f}%・{100*RATE46[KANA46.index(p[1])]:.2f}%）"
    # 図1：1,000文字の3組
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3); R = [get("あり", p, 1000) for p in PAIRS]
    v, t = np.array([r["reversed_pct"] for r in R]), np.array([r["tie_pct"] for r in R])
    ax.bar(x, v, .5, color=GREEN, label="順位が逆"); ax.bar(x, t, .5, bottom=v, color=LIGHT, label="同じ回数")
    for k, r in enumerate(R):
        ax.hlines(r["formula_reversed_pct"], k - .32, k + .32, color=INK, ls=":", lw=1.8, label="順位が逆の見込み（式。くせは入らない）" if k == 0 else None)
        ax.text(k, v[k] / 2, f"{v[k]:.2f}%", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        ax.text(k, v[k] + t[k] + .7, f"同じ回数 {t[k]:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([lab(p) for p in PAIRS]); ax.set_ylim(0, 60); ax.set_ylabel("問題の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("差は同じ0.2ポイントでも、割合の大きい2文字ほど逆になりやすい")
    save(fig, "a2917_three_pairs_1000.png", SRC + "。1,000文字の文10,000問", y=-.03)
    # 図2：長さと、くせの有無
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True); xs = np.arange(len(LENS))
    for ax, p in zip(axes, PAIRS):
        for hb, c in (("あり", GREEN), ("なし", GRAY)):
            r = [get(hb, p, n) for n in LENS]; v = [q["reversed_pct"] for q in r]
            ax.errorbar(xs, v, yerr=[[q["reversed_pct"] - q["reversed_lo"] for q in r], [q["reversed_hi"] - q["reversed_pct"] for q in r]], color=c, marker="o", capsize=3, label=f"文ごとのくせ{hb}")
            for k in range(3):
                ax.text(xs[k], v[k] + (1.8 if hb == "あり" else -3.6), f"{v[k]:.2f}", ha="center", fontsize=8.5, color=c if hb == "あり" else "#6b6a65")
        ax.plot(xs, [get("あり", p, n)["formula_reversed_pct"] for n in LENS], color=INK, ls=":", label="式の値")
        ax.set_xticks(xs); ax.set_xticklabels([f"{n:,}" for n in LENS]); ax.set_xlim(-.35, 2.35); ax.set_title(lab(p), fontsize=11); ax.set_xlabel("文の長さ（文字）")
    axes[0].set_ylim(0, 50); axes[0].set_ylabel("順位が逆の問題の割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("は・に は、文を長くしてもほとんど減らない", y=1.03)
    save(fig, "a2917_by_length.png", SRC + "。各10,000問。縦の線は幅", y=-.03)
    # 図3：回数の差の散らばり
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True)
    for ax, p in zip(axes, PAIRS):
        u, c = np.unique(diffs[p], return_counts=True); c = c / N * 100
        for m, col, l in ((u < 0, GREEN, "順位が逆"), (u == 0, LIGHT, "同じ回数"), (u > 0, GRAY, "割合のとおりの順")):
            ax.bar(u[m], c[m], 1, color=col, label=l)
        ax.set_title(f"{p[0]}の回数 − {p[1]}の回数", fontsize=11); ax.set_xlabel("1つの文での回数の差"); ax.set_xlim(-50, 50)
    axes[0].set_ylabel("問題の割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("回数の差の真ん中は3組とも2回ほど。散らばりは、割合の大きい2文字ほど広い", y=1.02)
    save(fig, "a2917_count_difference.png", SRC + "。1,000文字の文10,000問", y=-.03)


if __name__ == "__main__":
    main()
