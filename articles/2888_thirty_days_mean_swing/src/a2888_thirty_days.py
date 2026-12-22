"""2888 答えを日ごとに1語ずつ出すとき、30日分の当てる回数の平均は、2,000語全部の平均から何回振れるのか？（言葉当て）

共通の場（場の種2877）の答え2,000語の回数（基本の試し方、最初の語 HAFBG）から、同じ語を使わずに30語を選ぶことを10,000回くり返す（種2888）。
続けて同じ乱数の並びで7日・365日も数える。式は 1語の散らばり÷√日数×√(1−日数÷2,000)。
確かめに、同じ30語を文字の多い最初の語から当てた平均との差と、種 [2888, k] で作り直した20の一覧の式の値を出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clues, first_split, mean_left, letter_score, play_left, field_check, text, q_inv, FIELD_EXPECTED, BLOCK,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)


def band(x):
    """一覧を作り直した値の、平均・平均の95%の幅（平均±1.96×標準偏差÷√一覧の数）・最小・最大"""
    x = np.asarray(x, dtype=float); m = x.mean(); h = 1.96 * x.std(ddof=1) / len(x) ** 0.5
    return {"n": len(x), "mean": float(m), "lo": float(m - h), "hi": float(m + h), "min": float(x.min()), "max": float(x.max()),
            "positive": int((x > 0).sum()), "zero": int((x == 0).sum()), "negative": int((x < 0).sum())}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + "\n")


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def start():
    got = field_check(); ok = got == FIELD_EXPECTED
    if not ok:
        raise SystemExit("共通の場の確かめの値が合わない")
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}

SEED, N, DAYS, N_LISTS = 2888, 10_000, (30, 7, 365), 20
SRC = "出典：作成者が置いた架空のデータ（記事2888。30語を10,000回選んだ乱数の種 2888、共通の場の種 2877）"


def formula(c, d):
    return float(c.std(ddof=1) / d ** .5 * (1 - d / len(c)) ** .5)


def main():
    t0 = time.time(); out = start()
    A = make_field()["words"][:BLOCK]; C = clues(A, A); B = int(mean_left(first_split(C)).argmin()); Q = int(letter_score(A, A).argmax())
    c, e = play_left(C, B), play_left(C, Q); r = np.random.default_rng(SEED); S = {}
    out["one_word"] = {"first": text(A[B]), "mean": float(c.mean()), "sd": float(c.std()), "sd_n_minus_1": float(c.std(ddof=1)), "counts_0_to_max": np.bincount(c).tolist()}
    out["days"] = {}; rows = []
    for d in DAYS:
        pick = np.stack([r.permutation(BLOCK)[:d] for _ in range(N)]); s = c[pick].sum(1); S[d] = (s, e[pick].sum(1)); m = s / d - c.mean()
        out["days"][d] = {"sd": float(m.std()), "sd_formula": formula(c, d), "mean": float(m.mean()), "q10": float(q_inv(m, .1)), "q90": float(q_inv(m, .9)), "q025": float(q_inv(m, .025)), "q975": float(q_inv(m, .975)),
                          "mean_abs": float(abs(m).mean()), "min": float(m.min()), "max": float(m.max()), "apart_0.1_pct": float((abs(m) >= .1).mean() * 100), "apart_0.2_pct": float((abs(m) >= .2).mean() * 100)}
        rows.append((d, *out["days"][d].values()))
    # 同じ30語を、文字の多い語から当てたとき
    w = (S[30][1] - S[30][0]); out["paired_30"] = {"other_first": text(A[Q]), "other_mean_all": float(e.mean()), "diff_all": float(e.mean() - c.mean()), "diff_sd": float((w / 30).std()), "diff_q10": float(q_inv(w / 30, .1)), "diff_q90": float(q_inv(w / 30, .9)),
                                                  "other_more_pct": float((w > 0).mean() * 100), "equal_pct": float((w == 0).mean() * 100), "other_less_pct": float((w < 0).mean() * 100)}
    L = []
    for k in range(N_LISTS):
        X = make_field(seed=[2888, k], n_blocks=1)["words"]; cc = clues(X, X); x = play_left(cc, int(mean_left(first_split(cc)).argmin())); L.append((k, float(x.mean()), float(x.std()), formula(x, 30)))
    out["remade"] = {"lists": N_LISTS, "mean": band([v[1] for v in L]), "sd_one_word": band([v[2] for v in L]), "sd_30_formula": band([v[3] for v in L])}
    dump("a2888_main.json", out)
    wcsv(RES / "days.csv", ["days", *out["days"][30]], rows); wcsv(RES / "remade_lists.csv", ["list", "mean", "sd_one_word", "sd_30_formula"], L)
    n = np.bincount(S[30][0]); k = np.flatnonzero(n); wcsv(DATA / "sum_30days.csv", ["sum_of_30", "times"], [(int(i), int(n[i])) for i in k])
    v, nv = np.unique(w, return_counts=True); wcsv(DATA / "paired_sum_diff_30days.csv", ["sum_diff", "times"], list(zip(v.tolist(), nv.tolist())))
    print("calc", round(time.time() - t0, 1))

    # ---- 図1：30日の平均の散らばり ----
    D = out["days"][30]; fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = k / 30; mid = (x >= c.mean() + D["q10"] - 1e-9) & (x <= c.mean() + D["q90"] + 1e-9)
    ax.bar(x, n[k], width=.029, color=np.where(mid, BLUE, LIGHT)); ax.axvline(c.mean(), color=INK, ls=":", lw=1.6); top = n.max(); ax.set_ylim(0, top * 1.2)
    ax.text(c.mean() + .015, top * 1.14, f"2,000語全部の平均 {c.mean():.3f}回", fontsize=9.5); lo, hi = c.mean() + D["q10"], c.mean() + D["q90"]
    ax.text(hi + .06, top * .72, f"濃い色：10%点〜90%点\n{lo:.3f}〜{hi:.3f}回\n（{D['q10']:+.4f}〜{D['q90']:+.4f}回）".replace("-", "−"), fontsize=9.5)
    ax.set_xlabel("30日分の当てる回数の平均（回）"); ax.set_ylabel("選び方の数（10,000回のうち）"); ax.set_title("30日分の平均は、選ばれた語しだいで振れる"); save(fig, "a2888_hist30.png", SRC)

    # ---- 図2：日数と振れ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); g = np.unique(np.round(np.geomspace(3, 1000, 200)).astype(int)); ax.plot(g, [formula(c, int(i)) for i in g], color=INK, ls=":", lw=1.8, label="式の値")
    ax.scatter(DAYS, [out["days"][d]["sd"] for d in DAYS], color=BLUE, s=55, zorder=4, label="10,000回選んで数えた値")
    for d in DAYS:
        ax.text(d * 1.09, out["days"][d]["sd"] + .012, f"{d}日 {out['days'][d]['sd']:.4f}回", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xticks([3, 7, 30, 100, 365, 1000]); ax.set_xticklabels(["3", "7", "30", "100", "365", "1,000"]); ax.minorticks_off(); ax.set_ylim(0, .6); ax.set_xlabel("日数（目盛りは倍々の幅）"); ax.set_ylabel("平均の振れの標準偏差（回）")
    ax.legend(frameon=False); ax.set_title("振れは式どおり、日数が増えるほど縮む"); save(fig, "a2888_days_formula.png", SRC)

    # ---- 図3：同じ30日で、最初の語だけ変えた差 ----
    P = out["paired_30"]; fig, ax = plt.subplots(figsize=(8.8, 4.2)); ax.bar(v / 30, nv, width=.029, color=np.where(v > 0, ORANGE, np.where(v < 0, BLUE, GRAY))); ax.axvline(P["diff_all"], color=INK, ls=":", lw=1.6); top = nv.max(); ax.set_ylim(0, top * 1.2)
    ax.text(P["diff_all"] + .012, top * 1.12, f"2,000語全部の差 +{P['diff_all']:.3f}回", fontsize=9.5); X = max(abs(v)) / 30 + .03; ax.set_xlim(-X, X)
    ax.text(-X * .97, top * .8, f"{text(A[Q])}が少ない\n{P['other_less_pct']:.2f}%", fontsize=10); ax.text(X * .97, top * .8, f"{text(A[Q])}が多い\n{P['other_more_pct']:.2f}%", fontsize=10, ha="right")
    ax.set_xlabel(f"30日の平均の差（{text(A[Q])}−{text(A[B])}、回）"); ax.set_ylabel("選び方の数（10,000回のうち）"); ax.set_title("同じ30日でも、最初の語の差の向きは入れかわることがある"); save(fig, "a2888_paired.png", SRC + "。灰色は同じ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
