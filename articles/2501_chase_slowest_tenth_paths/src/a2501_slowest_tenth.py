"""2501 1,000通りの逃げ道で、追いつく時間がいちばん長い1割の道は、平均の何倍かかるのか？（追いかける敵）

企画142の共通の場（場の種2493）のまま、1,000通りの追いついた時刻を長い順に並べ、
長い100本の平均を1,000本の平均で割る。90%点・中央値（q_inv、補間しない）と、長い1割の形の内訳も数える。
確かめ：速さの比1.2・2、曲がれる速さ15度/秒、場を作り直す（make_field(seed=250101〜250105)）。
場面の乱数は使わない（場を作り直す確かめだけ、企画の詳しい決まり の決まりどおり seed＝記事番号×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, chase, field_check, q_inv, FIELD_EXPECTED, KINDS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2501）。企画142の共通の場（乱数 seed 2493）"
TOP = 0.1


def summarize(T, kind, D):
    """T：追いついた時刻（nan は追いつかない）。追いついた道で数える"""
    ok = ~np.isnan(T)
    Tc, kc, Dc = T[ok], kind[ok], D[ok]
    n = len(Tc)
    k = int(round(n * TOP))
    order = np.argsort(Tc, kind="stable")
    top = order[-k:]
    mean_all = float(Tc.mean()); mean_top = float(Tc[top].mean())
    rest = order[:-k]
    return {
        "n_paths": int(len(T)), "n_caught": int(n), "not_caught": int((~ok).sum()), "n_top": k,
        "mean": mean_all, "top_mean": mean_top, "ratio_top_over_mean": mean_top / mean_all,
        "rest_mean": float(Tc[rest].mean()),
        "q90": float(q_inv(Tc, 0.9)), "median": float(q_inv(Tc, 0.5)), "q90_over_mean": float(q_inv(Tc, 0.9)) / mean_all,
        "max": float(Tc.max()), "top_min": float(Tc[top].min()),
        "top_share_of_total_time_pct": 100 * float(Tc[top].sum() / Tc.sum()),
        "top_kinds": [int((kc[top] == j).sum()) for j in range(3)],
        "all_kinds": [int((kc == j).sum()) for j in range(3)],
        "top_D_mean": float(Dc[top].mean()), "all_D_mean": float(Dc.mean()),
        "top_D_min": float(Dc[top].min()),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    r = chase(P)
    T = r["T"]
    main_s = summarize(T, P["kind"], P["D"])
    # 形ごとの長い1割の入り方（形ごとの本数に占める割合）
    main_s["top_rate_by_kind_pct"] = [100 * a / b for a, b in zip(main_s["top_kinds"], main_s["all_kinds"])]
    main_s["mean_by_kind"] = [float(T[P["kind"] == j].mean()) for j in range(3)]
    # 道ごとの時間÷始めの距離（1あたりの秒）
    tpd = T / P["D"]
    order = np.argsort(T, kind="stable"); top = order[-main_s["n_top"]:]
    main_s["T_per_D_all_mean"] = float(tpd.mean()); main_s["T_per_D_top_mean"] = float(tpd[top].mean())
    out["main"] = main_s
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [dict(variant="共通の場（速さ1.5・曲がり放題）", seed=2493, v=1.5, turn="なし", **{k: main_s[k] for k in
               ["n_caught", "not_caught", "mean", "top_mean", "ratio_top_over_mean", "q90", "median", "q90_over_mean"]},
               top_straight=main_s["top_kinds"][0], top_circle=main_s["top_kinds"][1], top_zigzag=main_s["top_kinds"][2])]
    def add(name, seed, v, turn, PP):
        rr = chase(PP, v=v, turn=turn)
        s = summarize(rr["T"], PP["kind"], PP["D"])
        rob.append(dict(variant=name, seed=seed, v=v, turn="なし" if turn is None else turn,
                        **{k: s[k] for k in ["n_caught", "not_caught", "mean", "top_mean", "ratio_top_over_mean", "q90",
                                             "median", "q90_over_mean"]},
                        top_straight=s["top_kinds"][0], top_circle=s["top_kinds"][1], top_zigzag=s["top_kinds"][2]))
        print(name, round(time.time() - t0, 1))
    add("速さの比1.2", 2493, 1.2, None, P)
    add("速さの比2", 2493, 2.0, None, P)
    add("曲がれる速さ15度/秒", 2493, 1.5, 15.0, P)
    for k in range(1, 6):
        sd = 2501 * 100 + k
        add(f"場を作り直す（seed {sd}）", sd, 1.5, None, make_field(seed=sd))
    out["robust"] = rob
    re = [x["ratio_top_over_mean"] for x in rob if x["variant"].startswith("場を作り直す")]
    out["robust_reseed_ratio_min_max"] = [min(re), max(re)]

    # ---- 書き出し ----
    with open(RES / "a2501_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    rank = np.empty(len(T), dtype=int); rank[np.argsort(-T, kind="stable")] = np.arange(1, len(T) + 1)
    with open(DATA / "paths_time.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T,rank_long,top10\n")
        for i in range(len(T)):
            f.write(f"{i + 1},{int(P['kind'][i])},{P['D'][i]:.6f},{T[i]:.2f},{rank[i]},{int(rank[i] <= main_s['n_top'])}\n")

    # ---- 図1：追いついた時刻の分かれ方と長い1割 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, 102, 2)
    thr = main_s["top_min"]
    h1 = ax.hist(T[T < thr], bins=bins, color=LIGHT, label="残りの900本")[0]
    ax.hist(T[T >= thr], bins=bins, color=ORANGE, label="長い1割（100本）")
    ax.set_ylim(0, h1.max() * 1.25)
    for x, c, lab in [(main_s["median"], GRAY, "中央値"), (main_s["mean"], BLUE, "平均"), (main_s["top_mean"], ORANGE, "長い1割の平均")]:
        ax.axvline(x, color=c, lw=1.4, ls="--")
        left = lab == "中央値"
        ax.text(x + (-0.8 if left else 0.8), ax.get_ylim()[1] * 0.99, f"{lab}\n{x:.2f}秒", color=c, fontsize=8.5, va="top",
                ha="right" if left else "left")
    ax.set_xlim(0, 100)
    ax.set_xlabel("追いついた時刻（秒）"); ax.set_ylabel("道の数（1,000本のうち）")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("長い1割の平均は、1,000本の平均の約2.5倍")
    save(fig, "a2501_hist_top10.png", SRC + "。速さの比1.5・曲がり放題・相手の方を向く")

    # ---- 図2：始めの距離と追いついた時刻（形ごと） ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    for j, ax in enumerate(axes):
        m = P["kind"] == j
        tp = m & (rank <= main_s["n_top"])
        ax.scatter(P["D"][m & ~tp], T[m & ~tp], s=6, color=LIGHT, label="残り")
        ax.scatter(P["D"][tp], T[tp], s=9, color=ORANGE, label="長い1割")
        xx = np.array([5, 50])
        ax.plot(xx, (xx - 1) / 0.5, color=GRAY, lw=1, ls=":", label="（D−1）÷0.5")
        ax.set_title(f"{KINDS[j]}（{int(m.sum())}本、長い1割 {main_s['top_kinds'][j]}本）", fontsize=10.5)
        ax.set_xlabel("始めの距離 D"); ax.set_xlim(0, 52); ax.set_ylim(0, 100)
    axes[0].set_ylabel("追いついた時刻（秒）")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("長い1割は、始めの距離が長い道と、まっすぐの道に多い", y=1.02)
    save(fig, "a2501_distance_vs_time.png", SRC + "。点線は真後ろから追うときの式（D−1）÷（1.5−1）")

    # ---- 図3：置き方を変えた確かめの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    names = ["共通の場", "速さの比\n1.2", "速さの比\n2", "曲がれる速さ\n15度/秒"] + [f"場\n{x['seed']}" for x in rob[4:]]
    vals = [x["ratio_top_over_mean"] for x in rob]
    cols = [BLUE] + [GREEN] * 3 + [LIGHT] * 5
    ax.bar(np.arange(len(vals)), vals, color=cols, width=0.6)
    for i, vv in enumerate(vals):
        ax.text(i, vv + 0.04, f"{vv:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.15); ax.set_ylabel("長い1割の平均 ÷ 全体の平均（倍）")
    ax.set_title("置き方を変えると、長い1割は平均の2.2〜3.0倍")
    save(fig, "a2501_ratio_variants.png", SRC + "。場を作り直した5通りは make_field(seed=250101〜250105)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
