"""2660 30日の中で、決まりに外れる投稿が隠されるまでに見られた回数の合計は、線を3件にしたときと30件にしたときで何倍違うのか？（通報の数）

企画155の共通の場（場の種2649）のまま。外れる投稿1,008件の「隠されるまでに見られた回数」
（隠した投稿は隠した通報が来た見られ j まで、隠さない投稿は30日の V 全部）の合計を、線3件と30件で比べる。
この場面は新しい乱数を使わない（場面の種2660 は場の作り直し 266001〜266005 にだけ使う）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, views_until_hidden, field_check, FIELD_EXPECTED, round_half_up, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2660
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（乱数 seed 2649）"
LINES = (3, 10, 30)


def r4(x):
    return round_half_up(x, 4)


def bad_views(F, n):
    hid, j, t = hide_count(F, n)
    bad = F["bad"]
    vu = views_until_hidden(F, j)
    hb = hid & bad; ub = ~hid & bad
    return {"line": n, "bad_posts": int(bad.sum()), "hidden_bad": int(hb.sum()), "unhidden_bad": int(ub.sum()),
            "views_sum": int(vu[bad].sum()), "views_hidden_part": int(vu[hb].sum()), "views_unhidden_part": int(vu[ub].sum()),
            "views_mean_per_bad": r4(vu[bad].mean()), "views_median_per_bad": float(q_inv(vu[bad], 0.5)),
            "views_mean_hidden": r4(vu[hb].mean()) if hb.any() else None,
            "share_of_bad_V_pct": r4(vu[bad].sum() / F["V"][bad].sum() * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]
    rows = {n: bad_views(F, n) for n in range(1, 31)}
    main = {f"line{n}": rows[n] for n in LINES}
    main["ratio_30_over_3"] = r4(rows[30]["views_sum"] / rows[3]["views_sum"])
    main["ratio_10_over_3"] = r4(rows[10]["views_sum"] / rows[3]["views_sum"])
    main["ratio_30_over_10"] = r4(rows[30]["views_sum"] / rows[10]["views_sum"])
    main["bad_V_sum"] = int(V[bad].sum())
    main["increase_3_to_30"] = rows[30]["views_sum"] - rows[3]["views_sum"]
    main["increase_from_unhidden_pct"] = r4((rows[30]["views_unhidden_part"] - rows[3]["views_unhidden_part"])
                                            / main["increase_3_to_30"] * 100)
    # 線3件でも線30件でも隠した外れる投稿だけで見た比（同じ投稿どうし）
    h3, j3, _ = hide_count(F, 3); h30, j30, _ = hide_count(F, 30)
    both = h3 & h30 & bad
    main["both_hidden_posts"] = int(both.sum())
    main["both_hidden_views_3"] = int(j3[both].sum()); main["both_hidden_views_30"] = int(j30[both].sum())
    main["both_hidden_ratio"] = r4(j30[both].sum() / j3[both].sum())
    out["main"] = main

    # 外れる投稿の通報の割合を変える（同じ場の種2649、通報だけ割合を変える）
    pb = []
    for p_bad in (0.0025, 0.005, 0.01):
        Fp = make_field(p_bad=p_bad)
        a, b = bad_views(Fp, 3), bad_views(Fp, 30)
        pb.append({"p_bad_pct": p_bad * 100, "views_line3": a["views_sum"], "views_line30": b["views_sum"],
                   "ratio": r4(b["views_sum"] / a["views_sum"]), "miss_line3": a["unhidden_bad"], "miss_line30": b["unhidden_bad"]})
    out["p_bad"] = pb

    # 場を作り直す（266001〜266005）と、企画の詳しい決まり に書かれた例（264901〜264905）
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        a, b, c = bad_views(Fk, 3), bad_views(Fk, 10), bad_views(Fk, 30)
        ref.append({"seed": NO * 100 + k, "bad_posts": a["bad_posts"], "views_line3": a["views_sum"], "views_line10": b["views_sum"],
                    "views_line30": c["views_sum"], "ratio_30_over_3": r4(c["views_sum"] / a["views_sum"])})
    out["refield"] = ref
    out["refield_range"] = [min(x["ratio_30_over_3"] for x in ref), max(x["ratio_30_over_3"] for x in ref)]
    kb = []
    for k in range(1, 6):
        Fk = make_field(seed=2649 * 100 + k)
        kb.append(r4(bad_views(Fk, 30)["views_sum"] / bad_views(Fk, 3)["views_sum"]))
    out["refield_kbrief_seeds_264901_5"] = [min(kb), max(kb)]

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "by_line.csv", [rows[n] for n in LINES])
    wcsv(RES / "p_bad.csv", pb)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "curve_line1_30.csv", [rows[n] for n in rows])

    # 図1：線3・10・30件の合計（隠した投稿の分・隠さなかった投稿の分）
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(LINES))
    hp = [rows[n]["views_hidden_part"] for n in LINES]; up = [rows[n]["views_unhidden_part"] for n in LINES]
    ax.bar(x, hp, 0.55, color=BLUE, label="隠した投稿が隠されるまで")
    ax.bar(x, up, 0.55, bottom=hp, color=ORANGE, label="隠さなかった投稿（30日の全部）")
    for i, n in enumerate(LINES):
        tot = rows[n]["views_sum"]
        ax.text(i, tot + 40_000, f"{tot:,}回" + ("" if n == 3 else f"\n（3件の{rows[n]['views_sum'] / rows[3]['views_sum']:.3f}倍）"),
                ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"線{n}件" for n in LINES])
    ax.set_ylabel("隠されるまでに見られた回数の合計")
    ax.set_ylim(0, rows[30]["views_sum"] * 1.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v / 10000:.0f}万"))
    ax.set_title("外れる投稿1,008件が隠されるまでに見られた回数")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_views_by_line.png", SRC)

    # 図2：線1〜30件の合計
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ns = list(rows)
    ax.plot(ns, [rows[n]["views_sum"] for n in ns], color=INK, marker="o", ms=3, label="合計")
    ax.plot(ns, [rows[n]["views_unhidden_part"] for n in ns], color=ORANGE, marker="o", ms=3, label="そのうち隠さなかった投稿の分")
    ax.plot(ns, [rows[n]["views_hidden_part"] for n in ns], color=BLUE, marker="o", ms=3, label="そのうち隠した投稿の分")
    ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("見られた回数")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v / 10000:.0f}万"))
    ax.set_ylim(0, None)
    ax.set_title("線を上げると、隠さなかった投稿の分が増える")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_curve_line1_30.png", SRC + "。もとの数は data/curve_line1_30.csv")

    # 図3：確かめ（外れる投稿の通報の割合・場の作り直し）での比
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labels = [f"外れる投稿の\n通報の割合\n{x['p_bad_pct']:g}%" for x in pb] + [f"作り直し\n{x['seed']}" for x in ref]
    vals = [x["views_line30"] / x["views_line3"] for x in pb + ref]   # 丸める前の比で表示
    cols = [GREEN if x["p_bad_pct"] != 0.5 else BLUE for x in pb] + [GRAY] * len(ref)
    ax.bar(np.arange(len(vals)), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("線30件÷線3件"); ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("置き方を変えたときの、線30件と線3件の比（青が共通の場）")
    save(fig, f"a{NO}_ratio_checks.png", SRC + "。場の作り直しは種 266001〜266005")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print(json.dumps(pb), out["refield_range"], out["refield_kbrief_seeds_264901_5"])
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
