"""2919 かなの文字の種類のうち、300文字の文に1回も出てこない文字はいくつあるのか？（文字の置き換えパズル）

共通の場（場の種2913）と同じ作りの文を5,000本作り（種2919）、1回も出ない文字の種類を、
元の文字にまとめた46種類と、濁点の付く文字も別にした71種類の両方で数える。1文字ずつの割合からの式の値と並べる。
"""
import json
from common import *

NO, N = 2919, 5000
SRC = "出典：作成者が置いた架空のデータ（記事2919）"


def pct(t):
    return [100 * float(v) for v in t]


def main():
    f = make_field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "n_problems": N}
    X = make_texts(f["Q"], N, max(LENGTHS), NO); X0 = make_texts(f["Q"], N, 300, NO, 0)
    out["example_first10"] = "".join(KANA71[i] for i in X[0, :10])
    rows, letters, hist = [], [], {}
    for nm, Z, Z0, k, R, K in (("46", FOLD[X], FOLD[X0], 46, RATE46, KANA46), ("71", X, X0, 71, RATE71, KANA71)):
        o = out[nm] = {}
        for n in LENGTHS:
            C = count1(Z[:, :n], k); u = (C == 0).sum(1); once = (C == 1).sum(1)
            o[str(n)] = {"unseen": list(mean_band(u)), "q10_50_90": [int(q_inv(u, q)) for q in (.1, .5, .9)], "min_max": [int(u.min()), int(u.max())], "all_kinds_seen_pct": pct(share_band(u == 0)),
                         "formula_unseen": float(((1 - R) ** n).sum()), "formula_equal_rates": float(k * (1 - 1 / k) ** n), "once": list(mean_band(once))}
            rows.append([nm, n, *o[str(n)]["unseen"], *o[str(n)]["q10_50_90"], o[str(n)]["formula_unseen"], *o[str(n)]["all_kinds_seen_pct"]])
            if n == 300:
                hist[nm] = np.bincount(u, minlength=k + 1)
                miss = 100 * (C == 0).mean(0)
                for i in range(k):
                    letters.append([nm, K[i], 100 * R[i], miss[i], 100 * (1 - R[i]) ** n])
                o["naive_equal"] = all(int(u[q]) == k - len(set(Z[q, :n].tolist())) for q in range(N))
                low = R < .003; o["low_rate_letters"] = {"limit_pct": .3, "kinds": int(low.sum()), "unseen_mean": float((C[:, low] == 0).sum(1).mean())}
        # くせと続き方を1つずつ外す（300文字）
        o["300_no_habit"] = list(mean_band((count1(Z0, k) == 0).sum(1)))
        o["300_no_habit_no_pairs"] = list(mean_band((np.random.default_rng([NO, 20]).multinomial(300, R / R.sum(), N) == 0).sum(1)))
    with open(RES / "a2919_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    with open(RES / "unseen_by_length.csv", "w", encoding="utf-8") as h:
        h.write("kinds,length,unseen_mean,unseen_lo,unseen_hi,q10,q50,q90,formula_unseen,all_seen_pct,all_seen_lo,all_seen_hi\n")
        for r in rows:
            h.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    with open(DATA / "unseen_by_letter_300.csv", "w", encoding="utf-8") as h:
        h.write("kinds,letter,rate_pct,unseen_pct,formula_unseen_pct\n")
        for r in letters:
            h.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f}\n")
    with open(DATA / "unseen_histogram_300.csv", "w", encoding="utf-8") as h:
        h.write("kinds,unseen,problems\n")
        for nm in hist:
            for v, c in enumerate(hist[nm]):
                if c:
                    h.write(f"{nm},{v},{c}\n")

    # 図1：300文字で1回も出ない種類の数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, nm, c, t in ((axes[0], "46", GREEN, "元の文字にまとめた46種類"), (axes[1], "71", GRAY, "濁点の付く文字も別にした71種類")):
        v = np.flatnonzero(hist[nm]); ax.bar(v, hist[nm][v] / N * 100, .85, color=c, label="文の割合"); m = out[nm]["300"]["unseen"][0]
        ax.axvline(m, color=INK, ls=":", lw=1.8, label=f"平均 {round_half_up(m, 2):.2f}種類"); ax.set_title(t, fontsize=12); ax.set_xlabel("1回も出ない文字の種類の数"); ax.set_ylabel("文の割合（%）")
        ax.set_ylim(0, hist[nm].max() / N * 100 * 1.28); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.xaxis.get_major_locator().set_params(integer=True)
    axes[0].set_xlim(-.7, None); fig.suptitle("300文字の文に1回も出ない文字", y=1.02)
    save(fig, "a2919_unseen_300.png", SRC + "。300文字の文5,000本", y=-.03)
    # 図2：長さ
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(LENGTHS))
    for nm, c, k, dy in (("71", GRAY, 71, 1.8), ("46", GREEN, 46, 1.8)):
        v = [out[nm][str(n)]["unseen"][0] for n in LENGTHS]; ax.plot(x, v, color=c, marker="o", label=f"{nm}種類で数える")
        for i in range(len(x)):
            ax.text(x[i] + .05, v[i] + dy, f"{round_half_up(v[i], 2):.2f}", fontsize=9, ha="left")
        ax.plot(x, [out[nm][str(n)]["formula_unseen"] for n in LENGTHS], color=INK, ls=":", lw=1.5, label="式の値" if nm == "46" else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{n:,}" for n in LENGTHS]); ax.set_xlim(-.2, 4.5); ax.set_ylim(0, 52); ax.set_xlabel("文の長さ（文字）"); ax.set_ylabel("1回も出ない種類の数（平均）")
    ax.legend(frameon=False); ax.set_title("長くすると減るが、1,000文字でもまだ残る")
    save(fig, "a2919_by_length.png", SRC + "。各5,000本", y=-.03)
    # 図3：文字ごと
    fig, ax = plt.subplots(figsize=(10.5, 4.6)); w = [r for r in letters if r[0] == "46"]; x = np.arange(46)
    ax.bar(x, [r[3] for r in w], .75, color=GREEN, label="1回も出なかった文の割合"); ax.plot(x, [r[4] for r in w], color=INK, ls=":", lw=1.6, label="式の値")
    ax.set_xticks(x); ax.set_xticklabels([r[1] for r in w], fontsize=9.5); ax.set_xlim(-.7, 45.7); ax.set_ylim(0, 85); ax.set_xlabel("文字（置いた割合の大きい順）"); ax.set_ylabel("文の割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("出てこないのは、置いた割合の小さい文字に固まる")
    save(fig, "a2919_by_letter.png", SRC + "。300文字の文5,000本、46種類", y=-.03)


if __name__ == "__main__":
    main()
