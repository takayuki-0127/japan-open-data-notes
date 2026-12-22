"""2659 線を見られた数で段にする（1,000回までは3件、それより上は見られた数の0.3%）と、誤って隠す数と見逃す数の合計は、
1本の線のどれよりどれだけ少なくなるのか？（通報の数）

企画155の共通の場（場の種2649）のまま。段の線：通報が来るたびに、その通報が来た見られ j が1,000回以下なら3件、
1,000回を超えるなら j×0.3% 件以上で隠す（j＝1,000 で3件になり段がつながる）。
比べは1本の線3・10・30件と、1〜60件で合計がいちばん少ない1本の線。合計は誤って隠す数と見逃す数を同じ重さで足した数。
この場面は新しい乱数を使わない（場面の種2659 は場の作り直し 265901〜265905 にだけ使う）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, hide_tiered, tally, field_check, FIELD_EXPECTED, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2659
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（乱数 seed 2649）"
LINES = (3, 10, 30)
TIERS = [  # (名前, 段の境, 境より上の割合)
    ("段の線（1,000回まで3件・上は0.3%）", 1_000, 0.003),
    ("企画案の段の線（1万回まで3件・上は0.03%）", 10_000, 0.0003),
    ("段の境2,000回（上は0.15%）", 2_000, 0.0015),
    ("段の境3,000回（上は0.1%）", 3_000, 0.001),
]
WEIGHTS = (0.2, 0.5, 1, 2, 5)
BANDS = [("〜1,000回", 0, 1_000), ("1,000〜1万回", 1_000, 10_000), ("1万〜10万回", 10_000, 100_000), ("10万回超", 100_000, 10**7)]


def r4(x):
    return round_half_up(x, 4)


def fm(T):
    return {"false_hide": T["false_hide"], "miss": T["miss"], "total": T["false_hide"] + T["miss"], "prec_pct": r4(T["prec_pct"])}


def singles(F, nmax=60):
    return {n: fm(tally(F, hide_count(F, n)[0])) for n in range(1, nmax + 1)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]
    S = singles(F)
    best_n = min(S, key=lambda n: (S[n]["total"], n))
    tiers = []
    for name, edge, fr in TIERS:
        h = hide_tiered(F, v_edge=edge, frac_high=fr)[0]
        tiers.append({"name": name, "v_edge": edge, "frac_high_pct": fr * 100, **fm(tally(F, h))})
    tier = tiers[0]
    main = {"tiered": tier,
            **{f"single{n}": S[n] for n in LINES},
            "best_single_n": best_n, "best_single": S[best_n],
            "less_than": {f"single{n}": S[n]["total"] - tier["total"] for n in LINES},
            "times_fewer": {f"single{n}": r4(S[n]["total"] / tier["total"]) for n in LINES},
            "less_than_best": S[best_n]["total"] - tier["total"],
            "times_fewer_best": r4(S[best_n]["total"] / tier["total"])}
    out["main"] = main
    out["tier_variants"] = tiers

    # 見られる数の帯ごと（段の線と線30件・線3件）
    h_t = hide_tiered(F)[0]; h3 = hide_count(F, 3)[0]; h30 = hide_count(F, 30)[0]
    band_rows = []
    for name, lo, hi in BANDS:
        mm = (V > lo) & (V <= hi) if lo else (V <= hi)
        band_rows.append({"band": name, "posts": int(mm.sum()), "bad_posts": int((mm & bad).sum()),
                          "false_tiered": int((h_t & ~bad & mm).sum()), "miss_tiered": int((~h_t & bad & mm).sum()),
                          "false_single3": int((h3 & ~bad & mm).sum()), "miss_single3": int((~h3 & bad & mm).sum()),
                          "false_single30": int((h30 & ~bad & mm).sum()), "miss_single30": int((~h30 & bad & mm).sum())})
    out["by_view_band"] = band_rows

    # 重さを変える（見逃す数に重さ w を掛けて足す）
    wrows = []
    S200 = {**S, **{n: fm(tally(F, hide_count(F, n)[0])) for n in range(61, 201)}}   # 重さを変える確かめだけ、1〜200件で探す
    for w in WEIGHTS:
        cost = {n: S[n]["false_hide"] + w * S[n]["miss"] for n in S}
        bn = min(cost, key=lambda n: (cost[n], n))
        ct = tier["false_hide"] + w * tier["miss"]
        cplan = tiers[1]["false_hide"] + w * tiers[1]["miss"]
        wrows.append({"miss_weight": w, "tiered_cost": r4(ct), "best_single_n": bn, "best_single_cost": r4(cost[bn]),
                      "single3_cost": r4(cost[3]), "single10_cost": r4(cost[10]), "single30_cost": r4(cost[30]),
                      "plan_tiered_cost": r4(cplan), "tiered_minus_best": r4(ct - cost[bn])})
        c200 = {n: S200[n]["false_hide"] + w * S200[n]["miss"] for n in S200}
        b200 = min(c200, key=lambda n: (c200[n], n))
        wrows[-1].update({"best_single_n_upto200": b200, "best_single_cost_upto200": r4(c200[b200])})
    out["miss_weight"] = wrows

    # 場を作り直す
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        Sk = {n: fm(tally(Fk, hide_count(Fk, n)[0])) for n in LINES}
        tk = fm(tally(Fk, hide_tiered(Fk)[0]))
        mn = min(LINES, key=lambda n: (Sk[n]["total"], n))
        ref.append({"seed": NO * 100 + k, "tiered_false": tk["false_hide"], "tiered_miss": tk["miss"], "tiered_total": tk["total"],
                    **{f"single{n}_total": Sk[n]["total"] for n in LINES}, "min_single_n": mn, "min_single_total": Sk[mn]["total"],
                    "less_than_min": Sk[mn]["total"] - tk["total"]})
    out["refield"] = ref
    # 企画の詳しい決まり に書かれた作り直しの例（264901〜264905）と照らす
    kb = []
    for k in range(1, 6):
        Fk = make_field(seed=2649 * 100 + k)
        tk = fm(tally(Fk, hide_tiered(Fk)[0]))["total"]
        mk = min(fm(tally(Fk, hide_count(Fk, n)[0]))["total"] for n in LINES)
        kb.append([tk, mk])
    out["refield_kbrief_seeds_264901_5"] = {"tiered_total": [min(a for a, b in kb), max(a for a, b in kb)],
                                            "min_single_total": [min(b for a, b in kb), max(b for a, b in kb)]}
    out["refield_range"] = {"tiered_total": [min(x["tiered_total"] for x in ref), max(x["tiered_total"] for x in ref)],
                            "min_single_total": [min(x["min_single_total"] for x in ref), max(x["min_single_total"] for x in ref)],
                            "less_than_min": [min(x["less_than_min"] for x in ref), max(x["less_than_min"] for x in ref)]}

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "tier_variants.csv", tiers)
    wcsv(RES / "by_view_band.csv", band_rows)
    wcsv(RES / "miss_weight.csv", wrows)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "single_line1_60.csv", [{"line": n, **S[n]} for n in S])

    # 図1：段の線と1本の線の合計（誤って隠す＋見逃す）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labels = ["段の線\n（1,000回まで3件\n・上は0.3%）", "1本の線\n3件", "1本の線\n10件", "1本の線\n30件", f"1本の線\n{best_n}件\n（いちばん少ない）",
              "企画案の段の線\n（1万回まで3件\n・上は0.03%）"]
    items = [tier, S[3], S[10], S[30], S[best_n], tiers[1]]
    x = np.arange(len(items))
    fh = [it["false_hide"] for it in items]; ms = [it["miss"] for it in items]
    ax.bar(x, fh, 0.6, color=BLUE, label="誤って隠した数")
    ax.bar(x, ms, 0.6, bottom=fh, color=ORANGE, label="見逃した数")
    for i, it in enumerate(items):
        ax.text(i, it["total"] + 70, f"{it['total']:,}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("件"); ax.set_ylim(0, max(it["total"] for it in items) * 1.12)
    ax.set_title("誤って隠す数と見逃す数の合計（同じ重さで足した数）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_total_bars.png", SRC)

    # 図2：1本の線1〜60件の合計と、段の線
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ns = list(S)
    ax.plot(ns, [S[n]["total"] for n in ns], color=GRAY, marker="o", ms=2.5, label="1本の線（合計）")
    ax.axhline(tier["total"], color=GREEN, lw=1.6, label=f"段の線（合計{tier['total']:,}）")
    ax.annotate(f"{best_n}件で{S[best_n]['total']:,}", (best_n, S[best_n]["total"]), textcoords="offset points",
                xytext=(-10, 30), fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_yscale("log")
    ax.set_xlabel("1本の線（通報の件数）"); ax.set_ylabel("誤って隠す数＋見逃す数（件、対数の目盛り）")
    ax.set_title("1本の線をどこに置いても、段の線の合計まで下がらない")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_single_curve.png", SRC + "。もとの数は data/single_line1_60.csv")

    # 図3：見られる数の帯ごとの誤って隠す数・見逃す数（段の線・線30件）
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=False)
    x = np.arange(len(band_rows)); w = 0.36
    for ax, key, title in ((axs[0], "false", "誤って隠した数"), (axs[1], "miss", "見逃した数")):
        a = [b[f"{key}_tiered"] for b in band_rows]; c = [b[f"{key}_single30"] for b in band_rows]
        ax.bar(x - w / 2, a, w, color=GREEN, label="段の線")
        ax.bar(x + w / 2, c, w, color=GRAY, label="1本の線30件")
        top = max(a + c)
        for i in range(len(x)):
            ax.text(i - w / 2, a[i] + top * 0.02, f"{a[i]}", ha="center", fontsize=8)
            ax.text(i + w / 2, c[i] + top * 0.02, f"{c[i]}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([b["band"] for b in band_rows], fontsize=8.5, rotation=15)
        ax.set_title(title, fontsize=11); ax.set_ylim(0, top * 1.15)
    axs[0].set_ylabel("件"); axs[1].legend(frameon=False, loc="upper right", fontsize=9)
    for ax in axs:
        ax.set_xlabel("見られる数の帯", fontsize=10)
    fig.suptitle("見られる数の帯ごと：段の線と1本の線30件", fontsize=12, y=1.03)
    save(fig, f"a{NO}_by_view_band.png", SRC, y=-0.06)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print(json.dumps(out["refield_range"]), "all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
