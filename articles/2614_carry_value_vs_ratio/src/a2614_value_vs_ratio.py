"""2614 働きの大きい順に取る決め方は、軽さあたりの順より最良から何%離れ、重さと働きの関係3通りでどちらが良いかは入れかわるのか？（持ち物の重さ）

企画152の共通の場（場の種2613）の10,000組。働きの大きい順と軽さあたりの順（どちらも初めて入らない物が
出たらそこでやめる）を、重さごとの表を作って調べた最良と比べる。関係ごとの平均の差と、組ごとに働きの順の
方が多かった割合を数える。確かめに、飛ばして詰める決め方・上限100・物の組の作り直し（seed 2614×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, order_ratio, order_value, greedy, gap_pct, field_check, q_inv,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2614
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（物20種・10,000組、乱数 seed 2613）"


def compare(F, cap=W_CAP, skip=False):
    b = best_set(F, cap)["value"]
    gr = greedy(F, order_ratio(F), cap, skip=skip)["value"]
    gv = greedy(F, order_value(F), cap, skip=skip)["value"]
    pr, pv = gap_pct(b, gr), gap_pct(b, gv)

    def part(m):
        return {"n_sets": int(m.sum()),
                "value_gap_mean_pct": float(pv[m].mean()), "ratio_gap_mean_pct": float(pr[m].mean()),
                "value_gap_of_means_pct": float((1 - gv[m].mean() / b[m].mean()) * 100),
                "ratio_gap_of_means_pct": float((1 - gr[m].mean() / b[m].mean()) * 100),
                "value_better_share_pct": float((gv[m] > gr[m]).mean() * 100),
                "tie_share_pct": float((gv[m] == gr[m]).mean() * 100),
                "ratio_better_share_pct": float((gr[m] > gv[m]).mean() * 100),
                "value_gap_max_pct": float(pv[m].max()), "ratio_gap_max_pct": float(pr[m].max())}
    allm = np.ones(len(b), bool)
    res = {"all": part(allm), "by_rel": [dict(rel=r, rel_name=RELS[r], **part(F["rel"] == r)) for r in range(3)]}
    return res, pr, pv, gr, gv


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    stop, pr, pv, gr, gv = compare(F)
    skip, prs, pvs, grs, gvs = compare(F, skip=True)
    out["main"] = {"stop": stop, "skip": skip}
    # 働きの順が勝った組の例（比例の関係で差がいちばん大きい組）
    m1 = (F["rel"] == 1) & (gv > gr)
    k = int(np.argmax(np.where(m1, gv - gr, -1)))
    out["main"]["example_value_wins_rel1"] = {
        "set_no": k + 1, "w": F["w"][k].astype(int).tolist(), "v": F["v"][k].tolist(),
        "ratio_got": float(gr[k]), "value_got": float(gv[k]), "best": float(best_set(F)["value"][k])}
    print("main", round(time.time() - t0, 1))

    robust = []

    def row(name, r):
        a = r["all"]
        return {"variant": name, "value_gap_mean_pct": a["value_gap_mean_pct"], "ratio_gap_mean_pct": a["ratio_gap_mean_pct"],
                **{f"value_gap_rel{q}": r["by_rel"][q]["value_gap_mean_pct"] for q in range(3)},
                **{f"ratio_gap_rel{q}": r["by_rel"][q]["ratio_gap_mean_pct"] for q in range(3)},
                "value_better_share_pct": a["value_better_share_pct"],
                **{f"value_better_rel{q}": r["by_rel"][q]["value_better_share_pct"] for q in range(3)}}
    robust.append(row("共通の場（上限50・やめる）", stop))
    robust.append(row("飛ばして詰める", skip))
    robust.append(row("上限100（やめる）", compare(F, 100)[0]))
    robust.append(row("上限100（飛ばして詰める）", compare(F, 100, skip=True)[0]))
    for kk in range(1, 6):
        robust.append(row(f"物の組を作り直す（seed {NO * 100 + kk}）", compare(make_field(seed=NO * 100 + kk))[0]))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    rows = []
    for name, r in (("やめる", stop), ("飛ばして詰める", skip)):
        for q in range(3):
            rows.append({"rule": name, **r["by_rel"][q]})
    wcsv(RES / "by_rel.csv", rows)
    wcsv(RES / "robust.csv", robust)
    # 組ごとの差（働きの順の差−軽さあたりの順の差、ポイント）の分かれ方
    d = pv - pr
    edges = np.arange(-60, 101, 10)
    hrows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (d >= lo) & (d < hi)
        hrows.append({"diff_from_pt": float(lo), "diff_to_pt": float(hi),
                      **{f"sets_rel{q}": int((inb & (F["rel"] == q)).sum()) for q in range(3)}})
    wcsv(DATA / "diff_hist.csv", hrows)

    # ---- 図1：関係ごとの差（やめる・飛ばして詰める） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    x = np.arange(3)
    for ax, r, tt in [(axes[0], stop, "初めて入らない物でやめる"), (axes[1], skip, "入らない物を飛ばして詰める")]:
        a = [r["by_rel"][q]["value_gap_mean_pct"] for q in range(3)]
        c = [r["by_rel"][q]["ratio_gap_mean_pct"] for q in range(3)]
        ax.bar(x - 0.18, a, width=0.36, color=ORANGE, label="働きの順")
        ax.bar(x + 0.18, c, width=0.36, color=BLUE, label="軽さあたりの順")
        for xi, (aa, cc) in enumerate(zip(a, c)):
            ax.text(xi - 0.18, aa + 0.8, f"{aa:.3f}", ha="center", fontsize=8)
            ax.text(xi + 0.18, cc + 0.8, f"{cc:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(RELS, fontsize=9.5); ax.set_title(tt, fontsize=11.5)
    axes[0].set_ylabel("最良より少ない割合の平均（%）"); axes[0].set_ylim(0, 66)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("どの関係でも、平均では軽さあたりの順のほうが最良に近い（上限50）", y=1.02)
    save(fig, f"a{NO}_by_rel.png", SRC)

    # ---- 図2：組ごとに働きの順のほうが多かった割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    a = [stop["by_rel"][q]["value_better_share_pct"] for q in range(3)]
    c = [skip["by_rel"][q]["value_better_share_pct"] for q in range(3)]
    ax.bar(x - 0.18, a, width=0.36, color=ORANGE, label="やめる決め方どうし")
    ax.bar(x + 0.18, c, width=0.36, color=LIGHT, label="飛ばして詰める決め方どうし")
    for xi, (aa, cc) in enumerate(zip(a, c)):
        ax.text(xi - 0.18, aa + 0.3, f"{aa:.3f}%", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, cc + 0.3, f"{cc:.3f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{RELS[q]}\n（{stop['by_rel'][q]['n_sets']:,}組）" for q in range(3)], fontsize=9.5)
    ax.set_ylabel("働きの順のほうが多かった組（%）"); ax.set_ylim(0, max(a + c) * 1.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("組ごとに見ると、比例の関係では1割ほどの組で働きの順が勝つ")
    save(fig, f"a{NO}_value_wins_share.png", SRC)

    # ---- 図3：組ごとの差の差 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    cen = (edges[:-1] + edges[1:]) / 2
    bottom = np.zeros(len(cen))
    for q, col in zip(range(3), [BLUE, ORANGE, GREEN]):
        h = np.array([r[f"sets_rel{q}"] for r in hrows])
        ax.bar(cen, h, width=9.2, bottom=bottom, color=col, label=RELS[q])
        bottom += h
    ax.axvline(0, color=INK, lw=1)
    ax.text(-2, bottom.max() * 1.12, "← 働きの順のほうが\n　 最良に近い", ha="right", fontsize=9)
    ax.text(2, bottom.max() * 1.12, "軽さあたりの順のほうが →\n最良に近い", ha="left", fontsize=9)
    ax.set_xlabel("組ごとの差の差：働きの順の差−軽さあたりの順の差（ポイント、10刻み）")
    ax.set_ylabel("組の数（10,000組のうち）"); ax.set_ylim(0, bottom.max() * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("2つの決め方の差を組ごとに引く（上限50・やめる）")
    save(fig, f"a{NO}_diff_hist.png", SRC + "。差0の組は0〜10の棒に入る")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
