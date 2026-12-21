"""2551 作物ごとの収穫を最初の10日だけで比べると、育つ日数12日の作物が1回も取れていない分で、
30日の順位はいくつ入れかわるのか？（畑の回し方）

企画146の共通の場（場の種2541）。作物ごとに、その作物だけの24マス（毎日来る、1日に植えられる上限8）を回し、
1〜10日目の累計と30日の合計で順位をつけて比べる。順位は多い順、同じ値は同じ順位（上の数＋1）。
「入れかわる」は、順位が変わった作物の数と、上下が逆になった組（どちらかで同じ値の組は数えない）の2つで数える。
作物1種の畑は乱数を使わない（作りどおりに1通りに決まる）。遊ぶ人100人（確かめ）は場の種2541。
場面の種（2551）は使っていない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, grow, make_players, visits, field_check, FIELD_EXPECTED, GROW, YIELD, CROPS,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2551）。架空の畑のゲーム（企画146の共通の場）"
COLORS = ["#a3a29c", "#3aa07a", "#2a78d6", "#7b5cc4", "#c9a227", "#eb6834"]


def rank(v):
    v = np.asarray(v, float)
    return [int((v > x).sum()) + 1 for x in v]


def inverted(a, b):
    """a と b で上下が逆になった組（どちらかで同じ値の組は数えない）"""
    return [(CROPS[i], CROPS[j]) for i in range(len(a)) for j in range(i + 1, len(a)) if (a[i] - a[j]) * (b[i] - b[j]) < 0]


def compare(a, b):
    ra, rb = rank(a), rank(b)
    inv = inverted(a, b)
    return {"values_short": [float(x) for x in a], "values_30": [float(x) for x in b], "rank_short": ra, "rank_30": rb,
            "n_rank_changed": int(sum(x != y for x, y in zip(ra, rb))),
            "rank_changed": [CROPS[i] for i in range(len(a)) if ra[i] != rb[i]],
            "n_inverted_pairs": len(inv), "inverted_pairs": ["・".join(p) for p in inv]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    cum = np.zeros((6, DAYS))
    info = []
    for c in range(6):
        x = base_field(np.array([c] * 24))
        cum[c] = x["cum"][0]
        first = int(np.argmax(x["cum"][0] > 0)) + 1
        info.append({"crop": CROPS[c], "grow_days": int(GROW[c]), "yield": int(YIELD[c]), "first_harvest_day": first,
                     "day10": int(cum[c, 9]), "day30": int(cum[c, -1]), "plantings_30": int(x["plantings"][0].sum()),
                     "harvests_by_day10": int((x["daily"][0, :10] > 0).sum())})
    t10, t30 = cum[:, 9], cum[:, -1]
    out["main"] = compare(t10, t30)
    out["main"]["F_day10"] = float(t10[5]); out["main"]["F_first_harvest_day"] = info[5]["first_harvest_day"]
    out["crops"] = info

    # ---- 比べる日を1〜29日目まで動かす（新しく数えた） ----
    by_day = []
    for d in range(1, DAYS):
        cp = compare(cum[:, d - 1], t30)
        by_day.append({"day": d, "n_rank_changed": cp["n_rank_changed"], "n_inverted_pairs": cp["n_inverted_pairs"],
                       "inverted_pairs": " ".join(cp["inverted_pairs"]), "rank_short": "-".join(map(str, cp["rank_short"]))})
    out["by_compare_day"] = by_day
    out["robust_15"] = compare(cum[:, 14], t30)
    out["robust_20"] = compare(cum[:, 19], t30)

    # ---- 確かめ：遊ぶ人100人（作物ごとの収穫の合計） ----
    P = make_players(); V = visits(P["vtype"], P["offset"])
    R10 = grow(P["choice"], V, days=10)
    R30 = grow(P["choice"], V)
    p10 = R10["by_crop"][:, :6].sum(0); p30 = R30["by_crop"][:, :6].sum(0)
    out["players"] = compare(p10, p30)
    out["players"]["planters_30"] = [int(x) for x in (R30["plantings"][:, :6] > 0).sum(0)]
    out["players"]["day10_equals_cum_of_30day_run"] = bool(np.array_equal(R10["daily"], R30["daily"][:, :10]))
    print("calc", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2551_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_compare_day.csv", by_day)
    rows = []
    for c in range(6):
        rows.append({**info[c], "rank_day10": out["main"]["rank_short"][c], "rank_day30": out["main"]["rank_30"][c],
                     "rank_day15": out["robust_15"]["rank_short"][c], "rank_day20": out["robust_20"]["rank_short"][c],
                     "players_day10": int(p10[c]), "players_day30": int(p30[c])})
    wcsv(RES / "by_crop.csv", rows)
    wcsv(DATA / "cum_by_day.csv", [{"day": d + 1, **{CROPS[c]: int(cum[c, d]) for c in range(6)}} for d in range(DAYS)])

    # ---- 図1：累計の伸び ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    days = np.arange(1, DAYS + 1)
    ax.axvspan(0.5, 10.5, color="#eef3fa", zorder=0)
    ax.text(5.5, 690, "最初の10日", ha="center", fontsize=10, color=BLUE)
    for c in range(6):
        ax.step(days, cum[c], where="post", color=COLORS[c], lw=2)
        ly = {0: 224, 1: 425, 2: 640, 3: 458, 4: 540, 5: 499}[c]
        ax.text(30.6, ly, f"{CROPS[c]}（{GROW[c]}日）{int(t30[c])}", fontsize=9, color=COLORS[c], va="center")
    ax.set_xlim(0.5, 35.5); ax.set_ylim(0, 720)
    ax.set_xlabel("日"); ax.set_ylabel("収穫の累計（個）")
    ax.set_title("作物1種だけの24マスの収穫の累計")
    save(fig, "a2551_cum_by_day.png", SRC + "。作物1種の24マス、毎日来る、上限8。（ ）は育つ日数")

    # ---- 図2：10日の順位と30日の順位 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    r10, r30 = out["main"]["rank_short"], out["main"]["rank_30"]
    for c in range(6):
        ax.plot([0, 1], [r10[c], r30[c]], "o-", color=COLORS[c], lw=2.2, ms=8)
        same = [k for k in range(6) if r10[k] == r10[c]]
        if c == same[0]:
            ax.text(-0.06, r10[c], "・".join(CROPS[k] for k in same) + f" {int(t10[c])}個", ha="right", va="center", fontsize=9.5,
                    color=COLORS[c] if len(same) == 1 else INK)
        ax.text(1.06, r30[c] + (0.18 if c == 3 else (-0.18 if c == 5 else 0)), f"{CROPS[c]} {int(t30[c])}個", ha="left", va="center", fontsize=9.5, color=COLORS[c])
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(6.6, 0.4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["1〜10日目の累計", "30日の合計"])
    ax.set_yticks(range(1, 7)); ax.set_yticklabels([f"{k}位" for k in range(1, 7)])
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title(f"順位が変わった作物 {out['main']['n_rank_changed']}種、上下が逆の組 {out['main']['n_inverted_pairs']}組", fontsize=12)
    save(fig, "a2551_rank_10_vs_30.png", SRC + "。同じ値は同じ順位")

    # ---- 図3：比べる日を動かす ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    dd = [r["day"] for r in by_day]
    ax.step(dd, [r["n_inverted_pairs"] for r in by_day], where="mid", color=BLUE, lw=2, label="上下が逆の組（30日の合計と比べて）")
    ax.step(dd, [r["n_rank_changed"] for r in by_day], where="mid", color=ORANGE, lw=1.6, ls="--", label="順位が変わった作物の数")
    ax.axvline(10, color=GRAY, lw=0.8, ls=":")
    ax.text(10.3, 8.6, "10日目", fontsize=9, color=GRAY)
    ax.set_xlabel("この日までの累計で比べる（日目）"); ax.set_ylabel("数")
    ax.set_xlim(0.5, 29.5); ax.set_ylim(0, 9.5); ax.set_yticks(range(0, 10))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("比べる日を延ばしたときの入れかわり（作物6種、組は15）")
    save(fig, "a2551_by_compare_day.png", SRC + "。作物1種の24マス、毎日来る、上限8")
    print("sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
