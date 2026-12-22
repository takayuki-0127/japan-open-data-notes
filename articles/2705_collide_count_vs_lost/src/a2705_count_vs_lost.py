"""2705 ぶつかった回数と消えた知らせの数は同じなのか、3台以上が重なるとどれだけ食い違うのか？（送信のぶつかり）

企画159の共通の場（場の種2697、1,000台・1分に1回・20時間、好きな時に送る、送り直しなし）。
「ぶつかりの回数」を3通りで数える：①重なりのつながった塊の数（clusters、2つ以上）②重なった2つの組の数
（送り始めの差10ms 未満の組）③台ごとの失敗（消えた知らせを台ごとに数えた合計）。「消えた知らせ」＝塊の中の知らせの合計。
確かめ：2,000台（make_field(seed=2705, runs=5, n_dev=2000)）、500台（seed=270501, runs=5）、
1,000台の場の作り直し（seed=270502〜270504, runs=5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, clusters, collide, field_check, FIELD_EXPECTED, round_half_up, MSG_MS, HOUR_MS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2705
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の、たくさんの機器が1つの通り道へ短い知らせを送る場（企画159の共通の場、場の種2697）"
R = round_half_up


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def count_pairs(t):
    """送り始めの差が10ms 未満の組の数（t は並べたもの）"""
    x = np.asarray(t)
    j = np.searchsorted(x, x + MSG_MS, side="left")
    return int((j - np.arange(len(x)) - 1).sum())


def measure(F):
    cs = np.concatenate([clusters(r["t"]) for r in F])
    n_msg = int(sum(len(r["t"]) for r in F))
    pairs = int(sum(count_pairs(r["t"]) for r in F))
    lost_dev = 0                       # 台ごとの失敗を足した数（消えた知らせと同じになるはず）
    for r in F:
        h = collide(r["t"])
        lost_dev += int(np.bincount(r["dev"][h], minlength=len(r["cnt"])).sum())
    G = n_msg * MSG_MS / (len(F) * HOUR_MS)          # 通り道を使う割合（数えた値）
    p = 1 - np.exp(-G)                                 # 次の知らせが10ms 未満に来る見込み（目安）
    sizes, counts = np.unique(cs, return_counts=True)
    return {
        "n_dev": int(len(F[0]["cnt"])), "hours": len(F), "n_msg": n_msg, "use_pct": G * 100,
        "clusters": int(len(cs)), "lost": int(cs.sum()), "lost_by_device_sum": lost_dev, "pairs": pairs,
        "lost_pct": cs.sum() / n_msg * 100,
        "lost_per_cluster": cs.sum() / len(cs), "pairs_per_cluster": pairs / len(cs), "lost_per_pair": cs.sum() / pairs,
        "share_3plus_clusters_pct": (cs >= 3).mean() * 100, "share_3plus_lost_pct": cs[cs >= 3].sum() / cs.sum() * 100,
        "clusters_3plus": int((cs >= 3).sum()), "lost_3plus": int(cs[cs >= 3].sum()),
        "under_by_x2_pct": (1 - 2 * len(cs) / cs.sum()) * 100,        # 「回数×2」で見込むと消えた数より何%少ないか
        "max_size": int(cs.max()), "size_counts": {int(k): int(v) for k, v in zip(sizes, counts)},
        "formula_lost_per_cluster": 1 + np.exp(G), "formula_share_3plus_clusters_pct": p * 100,
        "formula_pairs_per_msg": G, "pairs_per_msg": pairs / n_msg,
    }, cs


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    main_m, cs = measure(F)
    # 1時間ごと
    per_hour = []
    for i, r in enumerate(F):
        c = clusters(r["t"])
        per_hour.append({"hour": i + 1, "n_msg": len(r["t"]), "clusters": int(len(c)), "lost": int(c.sum()),
                         "pairs": count_pairs(r["t"]), "lost_per_cluster": float(c.sum() / len(c)),
                         "share_3plus_lost_pct": float(c[c >= 3].sum() / c.sum() * 100)})
    lpc = np.array([h["lost_per_cluster"] for h in per_hour])
    main_m["hour_lost_per_cluster_min"] = float(lpc.min()); main_m["hour_lost_per_cluster_max"] = float(lpc.max())
    # 塊の大きさごとの数と、消えた知らせのうちの割合（目安：大きさ n の塊の割合 (1−p) p^(n−2)）
    G = main_m["use_pct"] / 100; p = 1 - np.exp(-G)
    size_rows = []
    for k, v in main_m["size_counts"].items():
        size_rows.append({"size": k, "clusters": v, "share_clusters_pct": v / main_m["clusters"] * 100,
                          "lost": k * v, "share_lost_pct": k * v / main_m["lost"] * 100,
                          "formula_share_clusters_pct": (1 - p) * p ** (k - 2) * 100})
    out["main"] = main_m

    # 確かめ：台数を変える・場を作り直す
    rob = []
    for nd, seed in [(500, NO * 100 + 1), (2000, NO)]:
        m, _ = measure(make_field(seed=seed, runs=5, n_dev=nd))
        m["seed"] = seed; rob.append(m)
    for k in [2, 3, 4]:
        m, _ = measure(make_field(seed=NO * 100 + k, runs=5, n_dev=1000))
        m["seed"] = NO * 100 + k; rob.append(m)
    out["robust"] = rob

    # ---- 書き出し ----
    keys = ["n_dev", "seed", "hours", "n_msg", "use_pct", "clusters", "lost", "pairs", "lost_pct", "lost_per_cluster",
            "formula_lost_per_cluster", "pairs_per_cluster", "share_3plus_clusters_pct", "formula_share_3plus_clusters_pct",
            "share_3plus_lost_pct", "under_by_x2_pct", "max_size"]
    main_row = dict(main_m); main_row["seed"] = 2697
    wcsv(RES / "by_devices.csv", [{k: x[k] for k in keys} for x in [main_row] + rob])
    wcsv(RES / "cluster_sizes.csv", size_rows)
    wcsv(RES / "per_hour.csv", per_hour)
    wcsv(DATA / "cluster_sizes_20h.csv", [{"size": r["size"], "clusters": r["clusters"], "lost": r["lost"]} for r in size_rows])

    # ---- 図1：3通りの数え方 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lab = ["ぶつかりの回数\n（重なりの塊）", "重なった2つの組", "消えた知らせ\n（台ごとの失敗の合計）"]
    val = [main_m["clusters"], main_m["pairs"], main_m["lost"]]
    b = ax.bar(lab, val, color=[BLUE, GRAY, ORANGE], width=0.55)
    for bb, v in zip(b, val):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 5000, f"{v:,}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylim(0, max(val) * 1.15); ax.set_ylabel("20時間の数")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(f"同じ20時間でも、数え方で1.0倍・{main_m['pairs_per_cluster']:.2f}倍・{main_m['lost_per_cluster']:.2f}倍")
    save(fig, f"a{NO}_three_counts.png", SRC + "。1,000台・1分に1回・20時間、送り直しなし")

    # ---- 図2：塊の大きさごと ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ks = [r["size"] for r in size_rows]; x = np.arange(len(ks))
    w = 0.38
    ax.bar(x - w / 2, [r["share_clusters_pct"] for r in size_rows], w, color=BLUE, label="ぶつかりの回数のうち")
    ax.bar(x + w / 2, [r["share_lost_pct"] for r in size_rows], w, color=ORANGE, label="消えた知らせのうち")
    ax.plot(x, [r["formula_share_clusters_pct"] for r in size_rows], "o", color=INK, ms=4, label="回数のうち（でたらめに送る場の目安）")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}つ" for k in ks])
    ax.set_yscale("log"); ax.set_ylim(1e-4, 200)
    ax.set_ylabel("割合（%、対数の目盛り）"); ax.set_xlabel("1つの塊に重なった知らせの数")
    ax.set_title("3つ以上の塊は回数の15.4%、消えた知らせの22.5%")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_cluster_sizes.png", SRC + "。20時間")

    # ---- 図3：台数を変える ----
    rows = sorted([main_row] + rob[:2], key=lambda r: r["n_dev"])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = [r["use_pct"] for r in rows]
    ax.plot(xs, [r["lost_per_cluster"] for r in rows], "o-", color=ORANGE, label="数えた値")
    gg = np.linspace(0.05, 0.36, 100)
    ax.plot(gg * 100, 1 + np.exp(gg), "--", color=GRAY, label="目安 1＋e^G（でたらめに送る場の式）")
    ax.axhline(2.0, color=BLUE, lw=1, ls=":"); ax.text(22, 2.01, "全部が2つの重なりなら2.0", color=BLUE, fontsize=9, va="bottom")
    for r in rows:
        ax.annotate(f"{r['n_dev']:,}台\n{r['lost_per_cluster']:.4f}", (r["use_pct"], r["lost_per_cluster"]),
                    textcoords="offset points", xytext=(8, -26), fontsize=9)
    ax.set_xlim(5, 37); ax.set_ylim(1.95, 2.5)
    ax.set_xlabel("通り道を使う割合（%）"); ax.set_ylabel("ぶつかり1回あたりの消えた知らせ")
    ax.set_title("混むほど、1回のぶつかりで消える知らせが増える")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_per_cluster_by_load.png", SRC + "。500台・2,000台は場を作り直して5時間")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({"all_equal": out["field_check"]["all_equal"], "clusters": main_m["clusters"], "lost": main_m["lost"],
                      "ratio": R(main_m["lost_per_cluster"], 4), "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
