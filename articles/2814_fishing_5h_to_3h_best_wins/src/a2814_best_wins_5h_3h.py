"""2814 大会の時間を5時間から3時間に縮めると、腕前のいちばん上の選手が合計で1位になる割合は何ポイント下がるのか？（釣り大会の重さ）

主な値は、100人それぞれの合計の重さの分布から出す式の値（乱数なし）。
確かめに、種281401〜281420 で1,000大会ずつ作り直した2万大会を数え、振れの幅を添える。
匹数を直に引く別の作り方（場面の種 2814、20万大会）でも、式の値を確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from math import lgamma
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2814）"
SKILLS = c.SKILL_LO + (c.SKILL_HI - c.SKILL_LO) * np.arange(c.N_ANG) / (c.N_ANG - 1)   # 小さい順。最後が1.3
HS = (2.0, 3.0, 5.0, 8.0)


def win_all(h):
    """100人それぞれが、合計でほかの99人の全員より重い割合（%、式）。腕前の小さい順"""
    size = 1 << 16
    P = np.array([c.total_pmf(c.RATE * h * s, size=size) for s in SKILLS])
    L = np.cumsum(P, axis=1) - P                          # 合計がその g より軽い割合
    pre = np.ones(size); before = []
    for i in range(100):
        before.append(pre); pre = pre * L[i]
    suf = np.ones(size); out = np.zeros(100)
    for i in range(99, -1, -1):
        out[i] = (P[i] * before[i] * suf).sum() * 100
        suf = suf * L[i]
    return out


def top10_exact(h):
    """腕前1.3の選手より重い人が9人以下の割合（%、式）。同じ重さの人は上に数えない"""
    best = c.total_pmf(c.RATE * h * SKILLS[-1])
    dp = np.zeros((10, len(best))); dp[0] = 1.0           # dp[j]：自分より重い人が j 人の割合
    for s in SKILLS[:-1]:
        up = np.clip(1 - np.cumsum(c.total_pmf(c.RATE * h * s)), 0, 1)
        new = dp * (1 - up); new[1:] += dp[:-1] * up
        dp = new
    return float((best * dp.sum(axis=0)).sum() * 100)


def count_win_exact(h):
    """匹数の1位になる割合（%、式）。並べば人数で割る。t の積分は50点の重み付きの和（99次の式まで正確）"""
    n = np.arange(0, 80); lg = np.array([lgamma(k + 1) for k in n])
    P = np.array([np.exp(-c.RATE * h * s + n * np.log(c.RATE * h * s) - lg) for s in SKILLS])
    L = np.cumsum(P, axis=1) - P
    x, w = np.polynomial.legendre.leggauss(50); x, w = (x + 1) / 2, w / 2
    v = sum(wi * np.prod(L[:-1] + xi * P[:-1], axis=0) for xi, wi in zip(x, w))
    return float((P[-1] * v).sum() * 100)


def other_way(n_chunk=20, n=10000):
    """別の作り方の確かめ（場面の種 2814）：匹数をでたらめに起きる回数の分布から直に引き、5時間の魚を1匹ずつ 3÷5 の割合で3時間の分に残す。
    腕前の小さい順に並べたまま（番号へは当てない）。最後の人が腕前1.3。10,000大会ずつ20回＝20万大会"""
    acc = {(q, h): [] for q in ("total", "count", "max") for h in (5, 3)}
    for k in range(n_chunk):
        g = np.random.default_rng([2814, k])
        cnt = g.poisson(c.RATE * 5 * SKILLS, size=(n, 100)).ravel()
        who = np.repeat(np.arange(n * 100), cnt)
        w = c.weights(g.standard_normal(len(who))); late = g.random(len(who)) >= 0.6
        for h in (5, 3):
            v = np.where(late, 0, w) if h == 3 else w
            first = np.cumsum(cnt) - cnt
            mx = np.where(cnt > 0, np.maximum.reduceat(np.append(v, 0), first), 0)
            X = {"total": np.bincount(who, weights=v, minlength=n * 100), "count": np.bincount(who, weights=(v > 0), minlength=n * 100), "max": mx}
            for q, x in X.items():
                x = x.reshape(n, 100); m = x == x.max(axis=1, keepdims=True)
                acc[(q, h)].append(m[:, -1] / m.sum(axis=1))
    out = {"n_tour": n_chunk * n}
    for q in ("total", "count", "max"):
        a, b = np.concatenate(acc[(q, 5)]), np.concatenate(acc[(q, 3)])
        out[q] = {"5h": pse(a), "3h": pse(b), "drop_5to3": drop(a, b)}
    return out


def pse(x):
    """割合（%）と標準誤差（ポイント）"""
    x = np.asarray(x, dtype=float) * 100
    return {"pct": float(x.mean()), "se": float(x.std(ddof=1) / len(x) ** 0.5)}


def drop(a, b):
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * 100
    se = float(d.std(ddof=1) / len(d) ** 0.5)
    return {"drop": float(d.mean()), "se": se, "lo95": float(d.mean() - 1.96 * se), "hi95": float(d.mean() + 1.96 * se)}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as g:
        g.write(",".join(ks) + "\n")
        for x in rows:
            g.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

    # ---- 主な値：式 ----
    ex = {h: win_all(h) for h in HS}
    t10 = {h: top10_exact(h) for h in HS}
    cnt = {h: count_win_exact(h) for h in HS}
    out["formula"] = {f"{h:g}h": {"best_first_pct": float(ex[h][-1]), "lowest_skill_first_pct": float(ex[h][0]), "sum_100_pct": float(ex[h].sum()),
                                  "best_top10_pct": t10[h], "best_count_first_pct": cnt[h]} for h in HS}
    out["formula"]["best_max_first_pct_any_hours"] = float(100 * SKILLS[-1] / SKILLS.sum())
    out["formula"]["drop_5to3"] = float(ex[5.0][-1] - ex[3.0][-1])
    out["formula"]["ratio_3_over_5"] = float(ex[3.0][-1] / ex[5.0][-1])
    out["formula"]["drop_5to3_top10"] = t10[5.0] - t10[3.0]
    out["formula"]["drop_5to3_count"] = cnt[5.0] - cnt[3.0]
    print("formula", round(time.time() - t0, 1))

    # ---- 確かめ：2万大会 ----
    win = {h: [] for h in HS}; cw = {h: [] for h in (3.0, 5.0)}; mw = {h: [] for h in (3.0, 5.0)}; tt = {h: [] for h in HS}
    blocks = []

    def share_first(x, b):
        m = x == x.max(axis=1, keepdims=True)
        return m[:, b] / m.sum(axis=1)
    for k in range(1, 21):
        f = c.make_field(seed=281400 + k); b = int(f["skill"].argmax())
        for h in HS:
            w = c.catch(f, hours=h); T = w.sum(axis=2)
            win[h].append(share_first(T, b)); tt[h].append(c.top_k(T)[:, b])
            if h in cw:
                cw[h].append(share_first((w > 0).sum(axis=2), b)); mw[h].append(share_first(w.max(axis=2), b))
        blocks.append({"seed": 281400 + k, "first_5h_pct": float(win[5.0][-1].mean() * 100), "first_3h_pct": float(win[3.0][-1].mean() * 100),
                       "drop_points": float((win[5.0][-1].mean() - win[3.0][-1].mean()) * 100)})
        print(k, round(time.time() - t0, 1), flush=True)
    J = {n: {h: np.concatenate(v) for h, v in D.items()} for n, D in (("total", win), ("count", cw), ("max", mw), ("top10", tt))}
    sim = {n: {f"{h:g}h": pse(v) for h, v in D.items()} for n, D in J.items()}
    for n in J:
        sim[n]["drop_5to3"] = drop(J[n][5.0], J[n][3.0])
    d = np.array([b["drop_points"] for b in blocks])
    per_tour_sd = sim["total"]["drop_5to3"]["se"] * 20000 ** 0.5
    sim["blocks_1000"] = {"min": float(d.min()), "max": float(d.max()), "n_down": int((d > 1e-9).sum()), "n_same": int((abs(d) <= 1e-9).sum()), "n_up": int((d < -1e-9).sum()),
                          "se_of_1000": per_tour_sd / 1000 ** 0.5}
    sim["n_tour"] = 20000
    out["check_20000"] = sim
    out["check_other_way_200000"] = other_way()
    json.dump(out, open(RES / "a2814_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_hours.csv", [{"hours": h, "formula_first_pct": float(ex[h][-1]), "sim_first_pct": sim["total"][f"{h:g}h"]["pct"], "sim_first_se": sim["total"][f"{h:g}h"]["se"],
                                 "formula_top10_pct": t10[h], "sim_top10_pct": sim["top10"][f"{h:g}h"]["pct"], "sim_top10_se": sim["top10"][f"{h:g}h"]["se"],
                                 "formula_count_first_pct": cnt[h]} for h in HS])
    wcsv(DATA / "blocks_1000.csv", blocks)
    wcsv(DATA / "first_by_skill_formula.csv", [{"skill": float(SKILLS[i]), **{f"first_{h:g}h_pct": float(ex[h][i]) for h in HS}} for i in range(100)])

    R = c.round_half_up
    # 図1：腕前ごとの1位になる割合（式）
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(SKILLS, ex[5.0], color=BLUE, lw=2.4, label="5時間"); ax.plot(SKILLS, ex[3.0], color=ORANGE, lw=2.4, label="3時間")
    ax.axhline(1.0, color=GRAY, lw=1, ls="--"); ax.text(0.705, 1.04, "でたらめに1人を選ぶと1%", fontsize=9, color="#6b6a65")
    for h, col, dy in ((5.0, BLUE, 0.02), (3.0, ORANGE, -0.16)):
        ax.plot([1.3], [ex[h][-1]], "o", color=col, ms=7); ax.text(1.308, ex[h][-1] + dy, f"{R(ex[h][-1], 4)}%", fontsize=10, color=INK)
    ax.set_xlim(0.7, 1.38); ax.set_ylim(0, 3.4); ax.set_xticks([.7, .8, .9, 1.0, 1.1, 1.2, 1.3])
    ax.set_xlabel("腕前（釣れる速さの倍率）"); ax.set_ylabel("合計で1位になる割合（%、式）")
    ax.set_title("いちばん上の選手でも、5時間で1位になるのは3%ほど"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a2814_first_by_skill.png", SRC + "。乱数を使わない式の値")

    # 図2：1,000大会ごとの下がり方
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(range(1, 21), d, "o", color=LIGHT, ms=8, mec=BLUE, label="1,000大会ずつの値")
    s = sim["total"]["drop_5to3"]
    ax.errorbar([22.5], [s["drop"]], yerr=[[s["drop"] - s["lo95"]], [s["hi95"] - s["drop"]]], fmt="o", color=BLUE, ms=8, capsize=5, lw=2, label="2万大会の値と幅（標準誤差の1.96倍）")
    ax.axhline(out["formula"]["drop_5to3"], color=ORANGE, lw=2, label=f"式の値 {R(out['formula']['drop_5to3'], 4)}ポイント")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks([1, 5, 10, 15, 20, 22.5]); ax.set_xticklabels(["1", "5", "10", "15", "20", "2万大会"])
    ax.set_ylim(min(d.min(), 0) - 0.3, d.max() + 0.95); ax.set_xlabel("1,000大会ずつに分けた20回"); ax.set_ylabel("5時間−3時間（ポイント、正なら下がる）")
    ax.set_title("1,000大会では、下がるかどうかの向きも読めない"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a2814_blocks.png", SRC + "。乱数の種 281401〜281420")

    # 図3：時間ごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)); x = np.arange(4)
    for ax, e, q, tt_ in ((axes[0], [ex[h][-1] for h in HS], "total", "合計で1位になる割合"), (axes[1], [t10[h] for h in HS], "top10", "合計で上位10人に入る割合")):
        ax.bar(x, e, color=[LIGHT, ORANGE, BLUE, LIGHT], width=0.6)
        ax.errorbar(x, [sim[q][f"{h:g}h"]["pct"] for h in HS], yerr=[1.96 * sim[q][f"{h:g}h"]["se"] for h in HS], fmt="o", color=INK, ms=4, capsize=4, lw=1.2, label="2万大会の値と幅")
        for i, v in enumerate(e):
            ax.text(i, v * 0.5, f"式\n{R(v, 4)}%", ha="center", va="center", fontsize=9, color="white" if i in (1, 2) else INK)
        ax.set_xticks(x); ax.set_xticklabels([f"{h:g}時間" for h in HS]); ax.set_ylim(0, max(e) * 1.32); ax.set_ylabel("割合（%）"); ax.set_title(tt_); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, "a2814_by_hours.png", SRC + "。腕前1.3の選手。棒は式の値、点は乱数の種 281401〜281420 の2万大会。左右で縦軸の目盛りが違う")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
