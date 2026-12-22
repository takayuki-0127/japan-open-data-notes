"""2924 難しさを文の長さだけで段に分けると、同じ300文字の問題の戻せる割合は、問題ごとにどれだけ振れるのか？

300文字の5,000問の戻せた割合の10%点・真ん中・90%点と標準偏差を数え、長さを変えたときの平均の差と並べる。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

t0 = time.time()


def R(x, nd=4):
    return round_half_up(x, nd)


def P(t, nd=4):
    """［値・下の端・上の端］を％にして丸める"""
    return [R(100 * z, nd) for z in t]


def S(x, nd=1):
    """図に書く値（四捨五入、桁をそろえる）"""
    return f"{R(x, nd):.{nd}f}"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def finish(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    print("秒", round(time.time() - t0, 1))


def start():
    f = make_field(); got = rounded(field_check(f)); ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return f, {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}


NO = 2924
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
N = 5000


def spread(v, g):
    """平均・標準偏差・分位点・90%点−10%点（問題を引き直した1,000回の幅）"""
    w = lambda z: q_inv(z, .9) - q_inv(z, .1); b = [w(v[g.integers(0, len(v), len(v))]) for _ in range(1000)]; s = [v[g.integers(0, len(v), len(v))].std() for _ in range(1000)]
    m, z = P(mean_band(v)), P(share_band(v == 0)); q = lambda x: [R(100 * np.quantile(x, p)) for p in (.025, .975)]
    return {"mean_%": m[0], "mean_low": m[1], "mean_high": m[2], "sd_points": R(100 * v.std(ddof=1)), "sd_low": q(s)[0], "sd_high": q(s)[1], "q10_%": R(100 * q_inv(v, .1)), "q50_%": R(100 * q_inv(v, .5)), "q90_%": R(100 * q_inv(v, .9)),
            "q90_minus_q10_points": R(100 * w(v)), "width_low": q(b)[0], "width_high": q(b)[1], "zero_%": z[0], "zero_low": z[1], "zero_high": z[2], "max_%": R(100 * v.max())}


def hist(v):
    e = np.arange(0, 104, 4) / 100; return e, np.histogram(np.minimum(v, .9999), e - 1e-9)[0]


def main():
    f, out = start(); r = f["rate"]; h = make_habit(N, NO); X = FOLD[make_texts(f["Q"], N, 2000, NO, habit=h)]
    A = {n: run_rank(X[:, :n], r, NO) for n in (100, 300, 1000, 2000)}; T = {n: a["token"] for n, a in A.items()}; g = np.random.default_rng([NO, 20])
    rows = [{"length": n, **spread(T[n], g)} for n in T]; write_csv(RES / "by_length.csv", rows); out["by_length"] = rows; m = rows[1]
    out["mean_gap_2000_minus_300_points"] = P(mean_band(T[2000] - T[300]))
    out["sd_if_letters_were_separate_points_formula"] = R(100 * np.sqrt(T[300].mean() * (1 - T[300].mean()) / 300))
    a = T[300]; out["300_beats_another_problem_%"] = {str(n): P(share_band(a > T[n][g.permutation(N)])) for n in (1000, 2000)}
    c = (A[300]["ok"] & (A[300]["count"] > 0)).sum(1); out["right_kinds_300"] = {"mean": R(c.mean()), "q10_q50_q90": [int(q_inv(c, q)) for q in (.1, .5, .9)]}
    out["corr_300_and_first_letters_of_1000"] = R(np.corrcoef(a, T[1000])[0, 1])
    # くせが同じ文を作り直す・くせなし
    v = run_rank(FOLD[make_texts(f["Q"], N, 300, 292401, habit=h)], r, 292401)["token"]; z = run_rank(FOLD[make_texts(f["Q"], N, 300, 292402, 0)], r, 292402)["token"]
    b = [np.corrcoef(a[i], v[i])[0, 1] for i in (g.integers(0, N, N) for _ in range(1000))]
    out["same_habit_new_text"] = {"corr": R(np.corrcoef(a, v)[0, 1]), "corr_band": [R(np.quantile(b, q)) for q in (.025, .975)], **spread(v, g)}; out["no_habit"] = spread(z, g)
    print("①", round(time.time() - t0, 1), flush=True)
    # 解き方②（揺さぶり30回）と、同じ1,000問の解き方①
    p = run_pair(X[:1000, :300], r, f["L"], NO)["token"]; out["pair_check"] = {"problems": 1000, "length": 300, "kicks": KICKS, "pair": spread(p, g), "rank_same_problems": spread(a[:1000], g), "corr_rank_and_pair": R(np.corrcoef(a[:1000], p)[0, 1])}
    e, h1 = hist(a[:1000]); _, h2 = hist(p); write_csv(DATA / "hist_rank_vs_pair_300.csv", [{"from_%": R(100 * x), "to_%": R(100 * y), "rank_problems": int(i), "pair_problems": int(j)} for x, y, i, j in zip(e[:-1], e[1:], h1, h2)])
    e3 = np.arange(0, 52, 2) / 100; h3 = np.histogram(a, e3 - 1e-9)[0]; assert h3.sum() == N and h1.sum() == h2.sum() == 1000
    write_csv(DATA / "hist_rank_300.csv", [{"from_%": R(100 * x), "to_%": R(100 * y), "problems": int(i)} for x, y, i in zip(e3[:-1], e3[1:], h3)])
    finish(out)

    # 図1：同じ300文字の5,000問の散らばり
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); ax.bar(100 * e3[:-1] + 1, h3, 1.85, color=ORANGE, label="解き方①（出る回数の順）の5,000問"); top = h3.max()
    for k, nm in (("q10_%", "10%点"), ("q50_%", "真ん中"), ("q90_%", "90%点")):
        ax.axvline(m[k], color=INK, ls=":", lw=1.5, label="10%点・真ん中・90%点" if k == "q10_%" else None); ax.text(m[k] + .4, top * 1.09, f"{nm} {S(m[k])}%", fontsize=10.5)
    ax.set_xlim(0, 50); ax.set_ylim(0, top * 1.18); ax.set_xlabel("1問の中で戻せた割合（％）"); ax.set_ylabel("問題の数（5,000問のうち）"); ax.legend(frameon=False, loc="center right")
    ax.set_title(f"同じ300文字でも、10%点と90%点で{S(m['q90_minus_q10_points'])}ポイント開く")
    save(fig, f"a{NO}_spread_300.png", SRC + "。300文字、5,000問")

    # 図2：長さごとの幅と平均
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(4)
    ax.bar(x, [z["q90_%"] - z["q10_%"] for z in rows], .42, bottom=[z["q10_%"] for z in rows], color=[ORANGE if z["length"] == 300 else GRAY for z in rows], alpha=.45)
    ax.bar(0, 0, color=ORANGE, alpha=.45, label="10%点〜90%点（300文字）"); ax.bar(0, 0, color=GRAY, alpha=.45, label="10%点〜90%点（ほかの長さ）"); ax.plot(x, [z["mean_%"] for z in rows], "o-", color=INK, lw=1.3, label="平均")
    for i, z in enumerate(rows):
        ax.text(i + .06, z["mean_%"] + .9, S(z["mean_%"]), fontsize=10.5); ax.text(i, z["q90_%"] + .5, S(z["q90_%"]), ha="center", fontsize=10); ax.text(i, z["q10_%"] - .5, S(z["q10_%"]), ha="center", va="top", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{z['length']:,}文字" for z in rows]); ax.set_ylim(-4, 41); ax.set_xlim(-.5, 3.5); ax.set_xlabel("文の長さ"); ax.set_ylabel("戻せた割合（％）"); ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("平均は長いほど上がるが、同じ長さの中の開きの方が大きい")
    save(fig, f"a{NO}_spread_by_length.png", SRC + "。解き方①（出る回数の順）、5,000問")

    # 図3：解き方①と②
    fig, axs = plt.subplots(2, 1, figsize=(8.8, 5.2), sharex=True, sharey=True); u = out["pair_check"]
    for ax, y, col, nm, k in zip(axs, (h1, h2), (ORANGE, BLUE), ("解き方①（出る回数の順）", "解き方②（2文字の組も使う、揺さぶり30回）"), ("rank_same_problems", "pair")):
        ax.bar(100 * e[:-1] + 2, y, 3.7, color=col, label=nm); ax.axvline(u[k]["mean_%"], color=INK, ls=":", lw=1.5, label=f"平均 {S(u[k]['mean_%'])}%"); ax.legend(frameon=False, loc="upper right"); ax.set_ylabel("問題の数")
    axs[0].set_xlim(0, 100); axs[1].set_xlabel("1問の中で戻せた割合（％）"); axs[0].set_title("2文字の組も使うと平均は上がるが、開きはさらに大きい"); fig.tight_layout()
    save(fig, f"a{NO}_rank_vs_pair.png", SRC + "。同じ300文字の1,000問")


if __name__ == "__main__":
    main()
