"""2491 向かいの車が見えたら入口で待つ決まりと、すれ違える場所まで進んで待つ決まりとで、待ち時間は何秒違うのか？（狭い通路）

企画141の共通の場（場の種2481）：120m の通路・1時間20往復・先に待ち始めた方が先・30日。
すれ違える場所を2か所、等間隔（40・80m）に置く。
「進んで待つ」＝共通の場の決まり（区間の手前で、向かいの車がいなければ次の区間に入る）。
「入口で待つ」＝simulate_day(wait_at_entrance=True)：入口の行きの車だけ、通路の中に帰りの車が1台でもいる間は入らない。
1回あたりの待ち時間の平均の差（秒）と、行き・帰りに分けた平均を数える。
確かめ：すれ違える場所1か所（60m）、40往復、両端で待つ決まり（wait_at_end=True）、場の種を変える（249101〜249105）。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, DAYS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2491）。架空の倉庫の通路、企画141の共通の場（乱数 seed 2481）"
BAYS2 = [40, 80]


def stats(r):
    w = r["wait"]; d = r["dir"]
    g, b = d == 1, d == -1
    return {"mean": float(w.mean()), "mean_go": float(w[g].mean()), "mean_back": float(w[b].mean()),
            "share_wait_go": float((w[g] > 0).mean()), "share_wait_back": float((w[b] > 0).mean()),
            "p99_go": int(q_inv(w[g], 0.99)), "p99_back": int(q_inv(w[b], 0.99)),
            "max": int(w.max()), "stops_mean_go": float(r["stops"][g].mean()), "stops_mean_back": float(r["stops"][b].mean()),
            "day_total_min": float(w.sum() / DAYS / 60), "n_go": int(g.sum()), "n_back": int(b.sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    adv = run(F, bays=BAYS2)
    ent = run(F, bays=BAYS2, wait_at_entrance=True)
    sa, se = stats(adv), stats(ent)
    out["main"] = {"advance": sa, "entrance": se, "diff_mean": se["mean"] - sa["mean"],
                   "diff_go": se["mean_go"] - sa["mean_go"], "diff_back": se["mean_back"] - sa["mean_back"],
                   "diff_day_total_min": se["day_total_min"] - sa["day_total_min"],
                   "same_cars": bool(np.array_equal(adv["arr"], ent["arr"]) and np.array_equal(adv["dir"], ent["dir"]))}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    variants = [("すれ違える場所2か所（40・80m）・20往復（主な比べ）", F, dict(bays=BAYS2), 20),
                ("すれ違える場所1か所（60m）", F, dict(bays=[60]), 20),
                ("すれ違える場所2か所・40往復", F, dict(bays=BAYS2), 40)]
    variants += [(f"場の種 {2491 * 100 + k}", make_field(2491 * 100 + k), dict(bays=BAYS2), 20) for k in range(1, 6)]
    for name, fld, kw, l in variants:
        if fld is F and l == 20 and kw["bays"] == BAYS2:
            a, e = sa, se
        else:
            a, e = stats(run(fld, l, **kw)), stats(run(fld, l, wait_at_entrance=True, **kw))
        rob.append({"variant": name, "advance": a["mean"], "entrance": e["mean"], "diff": e["mean"] - a["mean"],
                    "advance_go": a["mean_go"], "entrance_go": e["mean_go"],
                    "advance_back": a["mean_back"], "entrance_back": e["mean_back"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob
    # 両端で待つ決まり（すれ違える場所を使わない）。すれ違える場所なしの共通の場と同じになる（作りどおり）
    both = run(F, bays=BAYS2, wait_at_end=True)
    none = run(F)
    out["both_ends"] = {"mean": float(both["wait"].mean()), "mean_no_bays": float(none["wait"].mean()),
                        "identical_wait": bool(np.array_equal(both["wait"], none["wait"]))}
    seeds = [x for x in rob if x["variant"].startswith("場の種")]
    out["seed_range"] = {"diff_min": min(x["diff"] for x in seeds), "diff_max": max(x["diff"] for x in seeds)}

    # ---- 書き出し ----
    with open(RES / "a2491_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    edges = np.arange(0, 241, 10)
    rows = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        row = {"from_s": int(lo), "to_s": int(hi)}
        for nm, r in (("advance", adv), ("entrance", ent)):
            w = r["wait"]
            for dn, dv in (("go", 1), ("back", -1)):
                ww = w[r["dir"] == dv]
                row[f"{nm}_{dn}"] = int(((ww >= lo) & (ww < hi)).sum())
        rows.append(row)
    wcsv(DATA / "wait_hist_by_rule_dir.csv", rows)

    # ---- 図1：決まりごと・向きごとの平均の待ち ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(3); wd = 0.36
    va = [sa["mean_go"], sa["mean_back"], sa["mean"]]; ve = [se["mean_go"], se["mean_back"], se["mean"]]
    ax.bar(x - wd / 2, va, wd, color=BLUE, label="すれ違える場所まで進んで待つ")
    ax.bar(x + wd / 2, ve, wd, color=ORANGE, label="入口の行きは、通路に帰りの車がいれば入口で待つ")
    for xi, a, e in zip(x, va, ve):
        ax.text(xi - wd / 2, a + 0.3, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(xi + wd / 2, e + 0.3, f"{e:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["行き（荷あり）", "帰り（空）", "全部の車"])
    ax.set_ylabel("1回あたりの待ち時間の平均（秒）"); ax.set_ylim(0, max(ve + va) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("入口で待つと、行きの待ちが延び、帰りの待ちが縮む")
    save(fig, "a2491_by_dir.png", SRC + "。すれ違える場所2か所（40・80m）、1時間20往復、30日")

    # ---- 図2：行きの待ち時間の分かれ方（多い方から見た割合） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for r, c, lab in ((adv, BLUE, "進んで待つ"), (ent, ORANGE, "入口で待つ")):
        for dv, ls, dn in ((1, "-", "行き"), (-1, "--", "帰り")):
            ww = np.sort(r["wait"][r["dir"] == dv])
            t = np.arange(0, ww.max() + 1)
            share = 1 - np.searchsorted(ww, t, side="right") / len(ww)
            ax.step(t, share, where="post", color=c, ls=ls, lw=1.5, label=f"{lab}・{dn}")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
    ax.set_xlim(0, None)
    ax.set_xlabel("待ち時間（秒）"); ax.set_ylabel("その秒より長く待った車の割合（目盛りは10倍ごと）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("入口で待つ行きの車は、長く待つ車が増える")
    save(fig, "a2491_tail.png", SRC + "。すれ違える場所2か所（40・80m）、1時間20往復")

    # ---- 図3：確かめ（差） ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(rob))[::-1]
    ax.barh(y, [x["diff"] for x in rob], color=[ORANGE] + [LIGHT] * (len(rob) - 1), height=0.6)
    for yi, x in zip(y, rob):
        ax.text(max(x["diff"], 0) + 0.3, yi, f"{x['diff']:+.3f}秒（{x['advance']:.3f}→{x['entrance']:.3f}秒）",
                va="center", fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([x["variant"] for x in rob], fontsize=9)
    ax.set_xlim(min(0, min(x["diff"] for x in rob)) - 0.5, max(x["diff"] for x in rob) * 1.9)
    ax.set_xlabel("入口で待つ決まり − 進んで待つ決まり（1回あたりの待ち時間の平均、秒）")
    ax.set_title("数えた8通りとも、入口で待つ方が全体の待ちは長い")
    save(fig, "a2491_robust.png", SRC + "。場の種を変えた5通りは場を作り直した")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
