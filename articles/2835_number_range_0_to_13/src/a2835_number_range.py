"""2835 数の範囲を1〜9から0〜13に広げると、組の数は何倍になり、10を作れる組の割合は上がるのか下がるのか？（数を作るパズル）

1〜9 の495組と0〜13 の2,380組を全部数え上げ、10を作れる組の数と割合を比べる。
下がる分を、0 の入る組と10以上の数の入る組に分ける。乱数は共通の場の確かめ（field_check）のほかには使わない。
"""
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (groups, makes, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2835）。4つの数の組を全部数え上げた"
TS = (6, 10, 12, 20, 24)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def rate(gs, t=10):
    n = sum(makes(g, t) for g in gs)
    return {"groups": len(gs), "makes": n, "pct": 100 * n / len(gs)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    base, wide = groups(1, 9), groups(0, 13)
    b, w = rate(base), rate(wide)
    out["main"] = {"base": b, "wide": w, "groups_ratio": w["groups"] / b["groups"], "makes_ratio": w["makes"] / b["makes"],
                   "pct_diff": w["pct"] - b["pct"], "formula_groups": [comb(9 + 3, 4), comb(14 + 3, 4)],
                   "cannot_base": b["groups"] - b["makes"], "cannot_wide": w["groups"] - w["makes"]}
    out["main"]["cannot_ratio"] = out["main"]["cannot_wide"] / out["main"]["cannot_base"]

    # ---- 広げ方を分ける ----
    out["ranges"] = [{"range": f"{lo}〜{hi}", **rate(groups(lo, hi))} for lo, hi in ((1, 9), (0, 9), (1, 13), (0, 13))]
    grow = [{"hi": h, **{f"from1_{k}": v for k, v in rate(groups(1, h)).items()}, **{f"from0_{k}": v for k, v in rate(groups(0, h)).items()}} for h in range(9, 14)]
    out["grow"] = grow

    # ---- 0〜13 の組を中身で分け、下がった分を分ける ----
    parts = {"もとの組（1〜9だけ）": [g for g in wide if 0 not in g and max(g) <= 9], "0が入る組": [g for g in wide if 0 in g],
             "0がなく10以上が入る組": [g for g in wide if 0 not in g and max(g) >= 10]}
    out["parts"] = [{"part": k, **rate(gs), "share_pct": 100 * len(gs) / len(wide),
                     "contribution_points": len(gs) / len(wide) * (rate(gs)["pct"] - b["pct"])} for k, gs in parts.items()]
    out["parts_sum_points"] = sum(p["contribution_points"] for p in out["parts"])
    added = [g for g in wide if 0 in g or max(g) >= 10]
    out["added"] = rate(added)
    out["zero_split"] = {"0が入り、10以上がない組": rate([g for g in wide if 0 in g and max(g) <= 9]), "0も10以上も入る組": rate([g for g in wide if 0 in g and max(g) >= 10])}
    zeros = [{"zeros": k, **rate([g for g in wide if g.count(0) == k])} for k in range(5)]
    out["by_zeros"] = zeros
    out["two_or_more_zeros"] = rate([g for g in wide if g.count(0) >= 2])
    big = [{"big_numbers": k, **rate([g for g in wide if 0 not in g and sum(v >= 10 for v in g) == k])} for k in range(5)]
    out["by_big_no_zero"] = big
    out["by_target"] = [{"target": t, "base_makes": rate(base, t)["makes"], "base_pct": rate(base, t)["pct"], "wide_makes": rate(wide, t)["makes"], "wide_pct": rate(wide, t)["pct"],
                         "diff_points": rate(wide, t)["pct"] - rate(base, t)["pct"], "makes_ratio": rate(wide, t)["makes"] / rate(base, t)["makes"],
                         "zero_pct": rate(parts["0が入る組"], t)["pct"], "big_no_zero_pct": rate(parts["0がなく10以上が入る組"], t)["pct"]} for t in TS]
    print("main", round(time.time() - t0, 1))

    # ---- 書き出し ----
    (RES / "a2835_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "parts.csv", out["parts"]); wcsv(RES / "by_target.csv", out["by_target"]); wcsv(RES / "grow.csv", grow)
    wcsv(DATA / "groups_0_13.csv", [{"group": "-".join(map(str, g)), "zeros": g.count(0), "numbers_10_or_more": sum(v >= 10 for v in g), "makes10": int(makes(g))} for g in wide])

    # ---- 図1：組の数と割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    ax = axes[0]; lab = ["1〜9", "0〜13"]
    ok = [b["makes"], w["makes"]]; ng = [out["main"]["cannot_base"], out["main"]["cannot_wide"]]
    ax.bar([0, 1], ok, color=BLUE, width=0.55, label="10を作れる組"); ax.bar([0, 1], ng, bottom=ok, color=LIGHT, width=0.55, label="作れない組")
    for i, r in enumerate((b, w)):
        ax.text(i, r["groups"] + 40, f"{r['groups']:,}組（作れる{r['makes']:,}組）", ha="center", fontsize=9)
    ax.set_ylim(0, 2850); ax.set_ylabel("組の数"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("作れる組の数は増える")
    ax = axes[1]
    ax.bar([0, 1], [b["pct"], w["pct"]], color=[GRAY, ORANGE], width=0.55)
    for i, r in enumerate((b, w)):
        ax.text(i, r["pct"] + 1.5, f"{r['pct']:.4f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 105); ax.set_ylabel("10を作れる組の割合（%）"); ax.set_title("作れる割合は下がる")
    for ax in axes:
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_xlabel("数の範囲")
    fig.tight_layout()
    save(fig, "a2835_count_and_share.png", SRC)

    # ---- 図2：中身ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    rows = [("もとの組\n（1〜9だけ）", out["parts"][0], GRAY), ("0がなく\n10以上が入る", out["parts"][2], BLUE), ("0が入る\n（全部）", out["parts"][1], ORANGE),
            ("うち0が\n1つ", zeros[1], "#f3b08f"), ("うち0が\n2つ以上", out["two_or_more_zeros"], "#f3b08f")]
    for i, (l, r, c) in enumerate(rows):
        ax.bar(i, r["pct"], color=c, width=0.62)
        ax.text(i, r["pct"] + 1.5, f"{r['pct']:.4f}%\n（{r['groups']:,}組中{r['makes']:,}組）", ha="center", fontsize=9)
    ax.axhline(w["pct"], color=INK, lw=1, ls=":"); ax.text(4.45, w["pct"] + 2, f"0〜13全体 {w['pct']:.4f}%", ha="right", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 108); ax.set_ylabel("10を作れる組の割合（%）")
    ax.set_title("0〜13の組を中身で分けた、作れる割合")
    save(fig, "a2835_by_part.png", SRC + "。0〜13の2,380組")

    # ---- 図3：目標ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(len(TS))
    for dx, k, c, l in ((-0.2, "base_pct", GRAY, "1〜9（495組）"), (0.2, "wide_pct", ORANGE, "0〜13（2,380組）")):
        y = [r[k] for r in out["by_target"]]
        ax.bar(x + dx, y, width=0.38, color=c, label=l)
        for xi, yi in zip(x + dx, y):
            ax.text(xi, yi + 1, f"{yi:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"目標{t}" for t in TS]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("作れる組の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax.set_title("5つの目標のどれでも、0〜13に広げると割合は下がる")
    save(fig, "a2835_by_target.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
