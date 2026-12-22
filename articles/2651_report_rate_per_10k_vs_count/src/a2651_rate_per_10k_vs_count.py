"""2651 通報の件数でなく、見られた数1万回あたりの通報の数で隠すと、誤って隠す数と見逃す数はどう入れかわるのか？（通報の数）

企画155の共通の場（場の種2649）。割合の線：通報が来るたびに、その投稿の通報の件数 k ÷ その通報が来た見られ j ×10,000 を確かめ、
10件以上なら隠す（通報1件から確かめる）。比べは通報3件の線。見られる数の帯（〜1,000・1,000〜1万・1万超）ごとに分ける。
確かめ：1万回あたり5・20・30件、通報2件以上・3件以上で確かめる置き方（この置き方で向きが変わる）、場の作り直し。
この場面は場面の乱数を使わない。場を作り直す確かめは seed 265101〜265105（決まりどおり記事番号2651×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, hide_rate, tally, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2651
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（投稿100,000件、乱数 seed 2649）"
BANDS = [(0, 1_000, "1,000以下"), (1_000, 10_000, "1,000超〜1万"), (10_000, 10**7, "1万超")]
PERS = (5, 10, 20, 30)
MINKS = (1, 2, 3)


def k_at_hide(F, per10k, min_k):
    """割合の線で隠したときの、その投稿の通報の件数 k（隠さないなら0）"""
    R = F["R"]
    hit = (R["k"] * 10_000 >= per10k * R["j"]) & (R["k"] >= min_k)
    idx = np.flatnonzero(hit)
    pst, first = np.unique(R["post"][idx], return_index=True)
    k = np.zeros(len(F["V"]), np.int64); k[pst] = R["k"][idx[first]]
    return k


def bands(F, h):
    V, bad = F["V"], F["bad"]
    out = []
    for lo, hi, lab in BANDS:
        m = (V > lo) & (V <= hi)
        out.append({"band": lab, "good_posts": int((~bad & m).sum()), "bad_posts": int((bad & m).sum()),
                    "false_hide": int((h & ~bad & m).sum()), "miss": int((~h & bad & m).sum())})
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    bad = F["bad"]
    h3 = hide_count(F, 3)[0]
    hr = hide_rate(F, 10)[0]
    T3, TR = tally(F, h3), tally(F, hr)
    b3, bR = bands(F, h3), bands(F, hr)
    kr = k_at_hide(F, 10, 1)
    out["main"] = {
        "count3": T3, "rate10_from1": TR,
        "false_hide_change": TR["false_hide"] - T3["false_hide"], "miss_change": TR["miss"] - T3["miss"],
        "bands": [{"band": a["band"], "good_posts": a["good_posts"], "bad_posts": a["bad_posts"],
                   "count3_false_hide": a["false_hide"], "rate10_false_hide": b["false_hide"],
                   "count3_miss": a["miss"], "rate10_miss": b["miss"]} for a, b in zip(b3, bR)],
        "rate10_false_hide_by_k_at_hide": {str(k): int((hr & ~bad & (kr == k)).sum()) for k in (1, 2)} |
                                          {"3以上": int((hr & ~bad & (kr >= 3)).sum())},
        "rate10_false_hide_with_1report_pct": float((hr & ~bad & (kr == 1)).sum() / TR["false_hide"] * 100),
    }

    # 確かめ：1万回あたり 5・10・20・30 件 × 通報 1・2・3 件以上から確かめる
    grid = []
    for per in PERS:
        for mk in MINKS:
            h = hide_rate(F, per, min_k=mk)[0]
            T = tally(F, h)
            grid.append({"per10k": per, "min_k": mk, "false_hide": T["false_hide"], "miss": T["miss"], "prec_pct": T["prec_pct"],
                         "hidden": T["hidden"], "false_hide_vs_count3": T["false_hide"] - T3["false_hide"],
                         "miss_vs_count3": T["miss"] - T3["miss"]})
    out["grid"] = grid
    # 通報3件の線で隠した外れる投稿の、3件目が来たときの見られた数1万回あたりの通報の数（3×10,000÷j）
    j3 = hide_count(F, 3)[1]
    hb3 = h3 & bad
    r3 = 3 * 10_000 / j3[hb3]
    out["count3_bad_rate_at_3rd"] = {"hidden_bad": int(hb3.sum()),
                                     **{f"ge{per}_n": int((r3 >= per).sum()) for per in PERS},
                                     **{f"ge{per}_pct": float((r3 >= per).mean() * 100) for per in PERS}}
    # 件数の線 1〜30
    count_lines = []
    for n in range(1, 31):
        T = tally(F, hide_count(F, n)[0])
        count_lines.append({"line": n, "false_hide": T["false_hide"], "miss": T["miss"], "prec_pct": T["prec_pct"]})
    out["count_lines"] = count_lines

    # 確かめ：場を作り直す（1万回あたり10件、通報1・2・3件以上から）
    reseed = []
    for sd in [2649] + [NO * 100 + k for k in range(1, 6)]:
        G = F if sd == 2649 else make_field(seed=sd)
        a = tally(G, hide_count(G, 3)[0])
        row = {"seed": sd, "count3_false_hide": a["false_hide"], "count3_miss": a["miss"]}
        for mk in MINKS:
            T = tally(G, hide_rate(G, 10, min_k=mk)[0])
            row[f"rate10_mk{mk}_false_hide"] = T["false_hide"]; row[f"rate10_mk{mk}_miss"] = T["miss"]
        hb = bands(G, hide_count(G, 3)[0]); rb = bands(G, hide_rate(G, 10)[0])
        row["band_le1k_fh"] = [hb[0]["false_hide"], rb[0]["false_hide"]]
        row["band_gt10k_fh"] = [hb[2]["false_hide"], rb[2]["false_hide"]]
        reseed.append(row)
    out["reseed"] = reseed
    out["reseed_direction"] = {f"mk{mk}": {"false_hide_up": sum(r[f"rate10_mk{mk}_false_hide"] > r["count3_false_hide"] for r in reseed),
                                           "false_hide_down": sum(r[f"rate10_mk{mk}_false_hide"] < r["count3_false_hide"] for r in reseed),
                                           "miss_up": sum(r[f"rate10_mk{mk}_miss"] > r["count3_miss"] for r in reseed),
                                           "miss_down": sum(r[f"rate10_mk{mk}_miss"] < r["count3_miss"] for r in reseed),
                                           "miss_same": sum(r[f"rate10_mk{mk}_miss"] == r["count3_miss"] for r in reseed)}
                               for mk in MINKS}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else
                                 ("/".join(map(str, x[k])) if isinstance(x[k], list) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "grid.csv", grid)
    wcsv(RES / "bands.csv", out["main"]["bands"])
    wcsv(RES / "reseed.csv", reseed)
    wcsv(DATA / "count_lines_1_30.csv", count_lines)

    # ---- 図1：帯ごとの誤って隠す数と見逃す数 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    x = np.arange(3); w = 0.36
    for ax, key, tt in [(axes[0], "false_hide", "誤って隠した数"), (axes[1], "miss", "見逃した数")]:
        a = [r[f"count3_{key}"] for r in out["main"]["bands"]]; b = [r[f"rate10_{key}"] for r in out["main"]["bands"]]
        ax.bar(x - w / 2, a, width=w, color=GRAY, label="通報3件の線")
        ax.bar(x + w / 2, b, width=w, color=BLUE, label="1万回あたり10件の線")
        top = max(a + b)
        for xi, v in zip(x - w / 2, a):
            ax.text(xi, v + top * 0.02, f"{v:,}", ha="center", fontsize=8)
        for xi, v in zip(x + w / 2, b):
            ax.text(xi, v + top * 0.02, f"{v:,}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([r["band"] for r in out["main"]["bands"]], fontsize=9)
        ax.set_ylim(0, top * 1.15); ax.set_title(tt, fontsize=11); ax.set_ylabel("件")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("30日に見られる数の帯", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("割合の線（通報1件から確かめる）では、誤って隠す投稿が見られる数の少ない帯へ移る", y=1.03, fontsize=12)
    save(fig, f"a{NO}_bands.png", SRC, y=-0.04)

    # ---- 図2：誤って隠す数と見逃す数の平面 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    cf = [r["false_hide"] for r in count_lines]; cm = [r["miss"] for r in count_lines]
    ax.plot(cf, cm, "-", color=GRAY, lw=1.4, label="件数の線（1〜30件）")
    for r in count_lines:
        if r["line"] in (1, 2, 3, 5, 10, 30):
            ax.plot(r["false_hide"], r["miss"], "o", color=GRAY, ms=4)
            ax.annotate(f"{r['line']}件", (r["false_hide"], r["miss"]), textcoords="offset points", xytext=(5, 4),
                        fontsize=8, color=GRAY)
    mk_col = {1: BLUE, 2: ORANGE, 3: GREEN}
    for mk in MINKS:
        g = [r for r in grid if r["min_k"] == mk]
        ax.plot([r["false_hide"] for r in g], [r["miss"] for r in g], "s--", color=mk_col[mk], ms=5, lw=1,
                label=f"1万回あたりの線（通報{mk}件以上から確かめる）")
        for r in g:
            ax.annotate(f"{r['per10k']}", (r["false_hide"], r["miss"]), textcoords="offset points", xytext=(4, -10),
                        fontsize=7.5, color=mk_col[mk])
    ax.set_xscale("log")
    ax.set_xlabel("誤って隠した数（件、目盛りは対数）"); ax.set_ylabel("見逃した数（件）")
    ax.set_ylim(0, 900)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("確かめを何件目から始めるかで、割合の線の位置が大きく変わる")
    save(fig, f"a{NO}_tradeoff.png", SRC + "。四角の横の数字は1万回あたりの件数（5・10・20・30）")

    # ---- 図3：通報3件の線からの変わり方（1万回あたり10件、確かめの始め方ごと、場の作り直し） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, key, tt in [(axes[0], "false_hide", "誤って隠す数の変わり方"), (axes[1], "miss", "見逃す数の変わり方")]:
        for i, mk in enumerate(MINKS):
            d = [r[f"rate10_mk{mk}_{key}"] - r[f"count3_{key}"] for r in reseed]
            ax.bar(i, d[0], color=mk_col[mk], width=0.55)
            ax.plot([i] * (len(d) - 1), d[1:], "_", color=INK, ms=14, mew=1.2)
            ax.text(i + 0.31, d[0] / 2 if d[0] else 15, f"{d[0]:+,}", ha="left", va="center", fontsize=8.5)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"通報{mk}件\n以上から" for mk in MINKS], fontsize=9)
        ax.set_title(tt, fontsize=11); ax.set_ylabel("通報3件の線との差（件）")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+,.0f}"))
    axes[0].set_ylim(-5800, 2600); axes[1].set_ylim(-260, 60)
    for ax in axes: ax.set_xlim(-0.5, 2.9)
    fig.suptitle("1万回あたり10件の線：確かめを始める件数で、誤って隠す数の増減の向きが変わる", y=1.03, fontsize=12)
    save(fig, f"a{NO}_direction.png", SRC + "。棒は共通の場、横線は場を作り直した5通り（seed 265101〜265105）", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
