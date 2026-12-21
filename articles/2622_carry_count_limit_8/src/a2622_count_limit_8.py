"""2622 重さの上限だけを見て選んだ最良は、持てる個数の上限8個も加えると、働きの合計が何%下がるのか？（持ち物の重さ）

企画152の共通の場（場の種2613、物20種・各1個まで・10,000組）。重さの上限だけの最良（dp_best）と、
持てる個数8個までも加えた最良（dp_best_count(kmax=8)）を比べ、組ごとの (前−後)÷前×100 を10,000組で平均する。
主な値は重さの上限50。上限50 では8個を超える組が少ないので、上限100・120 も主な表に並べる。
確かめ：個数の上限6・10、関係ごと、物の組の作り直し（2622×100＋k）。
この場面は場面の乱数を使わない（場面の種2622は物の組の作り直しの種 2622×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, dp_best_count, gap_pct, q_inv, field_check, FIELD_EXPECTED, RELS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2622
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場、乱数 seed 2613"
CAPS = (50, 100, 120)
KMAX = 8


def compare(F, cap, kmax, b=None):
    b = best_set(F, cap) if b is None else b
    c = dp_best_count(F["wu"], F["v"], cap, kmax)
    g = gap_pct(b["value"], c)
    items = b["sel"].sum(1)
    down = g > 1e-9
    r = {"cap": cap, "kmax": kmax, "best_mean": float(b["value"].mean()), "count_best_mean": float(c.mean()),
         "gap_mean": float(g.mean()), "gap_of_means": float((b["value"].mean() - c.mean()) / b["value"].mean() * 100),
         "share_down": float(down.mean() * 100), "gap_mean_when_down": float(g[down].mean()) if down.any() else 0.0,
         "gap_max": float(g.max()), "gap_q90": float(q_inv(g, 0.9)), "gap_q99": float(q_inv(g, 0.99)),
         "items_mean": float(items.mean()), "items_max": int(items.max()),
         "over_k_share": float((items > kmax).mean() * 100),
         "by_rel_gap_mean": [float(g[F["rel"] == k].mean()) for k in range(3)],
         "by_rel_share_down": [float(down[F["rel"] == k].mean() * 100) for k in range(3)],
         "by_rel_items_mean": [float(items[F["rel"] == k].mean()) for k in range(3)]}
    return r, g, items, c


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    bs = {cap: best_set(F, cap) for cap in CAPS}

    main_rows, gaps, items = [], {}, {}
    for cap in CAPS:
        r, g, it, c = compare(F, cap, KMAX, bs[cap])
        if cap == 50:
            k = int(np.argmax(g))
            r["worst_set"] = int(k + 1)
            r["worst_best"] = float(bs[cap]["value"][k]); r["worst_count_best"] = float(c[k])
            r["worst_best_items"] = int(it[k])
            sel = bs[cap]["sel"][k]
            r["worst_best_w"] = [int(x) for x in F["w"][k][sel]]
            r["worst_best_v"] = [int(x) for x in F["v"][k][sel]]
        main_rows.append(r); gaps[cap] = g; items[cap] = it
        print("cap", cap, round(time.time() - t0, 1))
    out["main"] = main_rows

    # ---- 確かめ1：個数の上限6・10 ----
    rob = []
    for kmax in (6, 10):
        for cap in CAPS:
            r = compare(F, cap, kmax, bs[cap])[0]
            rob.append({"cap": cap, "kmax": kmax, "gap_mean": r["gap_mean"], "share_down": r["share_down"],
                        "gap_max": r["gap_max"], "over_k_share": r["over_k_share"]})
            print("k", kmax, cap, round(time.time() - t0, 1))
    for r in main_rows:
        rob.append({"cap": r["cap"], "kmax": KMAX, "gap_mean": r["gap_mean"], "share_down": r["share_down"],
                    "gap_max": r["gap_max"], "over_k_share": r["over_k_share"]})
    rob.sort(key=lambda x: (x["kmax"], x["cap"]))
    out["robust_kmax"] = rob

    # ---- 確かめ2：物の組を作り直す（2622×100＋k）、上限50・100 ----
    reb = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        row = {"seed": NO * 100 + k}
        for cap in (50, 100):
            r = compare(G, cap, KMAX)[0]
            row[f"gap_mean_cap{cap}"] = r["gap_mean"]; row[f"share_down_cap{cap}"] = r["share_down"]
            row[f"gap_max_cap{cap}"] = r["gap_max"]
        reb.append(row)
        print("rebuild", k, round(time.time() - t0, 1))
    out["rebuild"] = reb

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust_kmax.csv", rob)
    wcsv(RES / "robust_rebuild.csv", reb)
    with open(DATA / "sets_gap.csv", "w", encoding="utf-8") as f:
        f.write("set,rel," + ",".join(f"best_items_cap{c},gap_pct_cap{c}" for c in CAPS) + "\n")
        for i in range(len(F["rel"])):
            f.write(f"{i + 1},{F['rel'][i]}," + ",".join(f"{items[c][i]},{gaps[c][i]:.6f}" for c in CAPS) + "\n")

    # ---- 図1：上限ごとの平均の下がり方と下がった組 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    labs = [f"上限{c}" for c in CAPS]
    v1 = [r["gap_mean"] for r in main_rows]
    v2 = [r["share_down"] for r in main_rows]
    for ax, v, yl, tt, fmt in [(axes[0], v1, "働きの合計の下がり（組ごとの%の平均）", "平均で何%下がるか", "{:.3f}%"),
                               (axes[1], v2, "下がった組（%）", "下がった組の割合", "{:.2f}%")]:
        ax.bar(range(3), v, color=[BLUE, ORANGE, GREEN], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(labs)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("持てる個数8個までを加えたとき（10,000組）", y=1.02)
    save(fig, f"a{NO}_gap_by_cap.png", SRC)

    # ---- 図2：重さの上限だけの最良の物の数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    mx = max(int(items[c].max()) for c in CAPS)
    xs = np.arange(0, mx + 1)
    wd = 0.27
    for j, (c, col) in enumerate(zip(CAPS, [BLUE, ORANGE, GREEN])):
        cnt = np.bincount(items[c], minlength=mx + 1) / len(items[c]) * 100
        ax.bar(xs + (j - 1) * wd, cnt, wd, color=col, label=f"上限{c}")
    ax.axvline(KMAX + 0.5, color=INK, lw=1, ls="--")
    ax.text(KMAX + 0.7, ax.get_ylim()[1] * 0.97, "ここより右が8個を超える", fontsize=9, ha="left", va="top")
    ax.set_xticks(xs); ax.set_xlabel("重さの上限だけを見た最良の物の数（個）")
    ax.set_ylabel("組の割合（%）"); ax.set_title("最良の物の数の分かれ方")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.85))
    save(fig, f"a{NO}_items_hist.png", SRC)

    # ---- 図3：個数の上限6・8・10 と重さの上限 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for kmax, col in zip((6, 8, 10), [ORANGE, BLUE, GREEN]):
        ys = [r["gap_mean"] for r in rob if r["kmax"] == kmax]
        ax.plot(CAPS, ys, "-o", color=col, label=f"個数の上限{kmax}個")
        for xx, yy in zip(CAPS, ys):
            if xx == 50 and kmax != 6:
                ax.text(xx + 2, yy + (2.0 if kmax == 8 else 0.9), f"{yy:.3f}", ha="left", fontsize=8, color=col)
            elif xx == 100 and kmax != 10:
                ax.text(xx + 2, yy - 0.3, f"{yy:.3f}", ha="left", va="top", fontsize=8, color=col)
            else:
                ax.text(xx, yy + 0.4, f"{yy:.3f}", ha="center", fontsize=8, color=col)
    ax.set_xticks(CAPS); ax.set_xlabel("重さの上限")
    ax.set_ylim(0, max(r["gap_mean"] for r in rob) * 1.15)
    ax.set_ylabel("働きの合計の下がり（組ごとの%の平均）")
    ax.set_title("個数の上限と重さの上限ごとの下がり方")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_gap_by_kmax.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
