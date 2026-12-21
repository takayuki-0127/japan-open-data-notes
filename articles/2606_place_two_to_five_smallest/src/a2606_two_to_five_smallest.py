"""2606 売り場を2つから5つに増やすと、交互に動かしたあとの取り分のいちばん少ない売り場は何%で、等しく分けた割合からどれだけ外れるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。売り場 n＝2〜5 を init_positions(n) から交互に動かす（400回まで）。
数える量：落ち着いたら最後の形のいちばん少ない取り分、落ち着かなければ最後の100回（各回のあと）のいちばん少ない取り分の平均。
外れ＝数える量−100/n（ポイント）。
確かめ：800回まで、最後の50回、最後の100回のいちばん多い取り分の平均、場を作り直す（seed 260601〜260605）。
この場面は場面の乱数を使わない（場面の種2606は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dynamics, init_positions, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2606。企画151の共通の場、乱数 seed 2601）"
NS = [2, 3, 4, 5]
COLS = [BLUE, ORANGE, GREEN, GRAY, INK]


def measure(x, n, moves=400, last=100):
    d = dynamics(x, init_positions(n), moves=moves)
    sh = d["share"]
    if d["settled"]:
        low = float(sh[-1].min()); high = float(sh[-1].max())
    else:
        low = float(sh[-last:].min(axis=1).mean()); high = float(sh[-last:].max(axis=1).mean())
    return d, {"n": n, "settled": bool(d["settled"]), "moves": int(d["moves"]), "equal_pct": 100.0 / n,
               "smallest_pct": 100 * low, "gap_pt": 100 * low - 100.0 / n, "largest_mean_pct": 100 * high,
               "last_smallest_pct": float(100 * sh[-1].min()),
               "smallest_min_pct": float(100 * sh[-last:].min()) if not d["settled"] else float(100 * sh[-1].min()),
               "final_pos": " ".join(f"{v:.0f}" for v in d["pos"][-1]),
               "last_sorted_mean_pct": " ".join(f"{v:.4f}" for v in (-np.sort(-100 * (sh[-1:] if d["settled"] else sh[-last:]), axis=1)).mean(axis=0)),
               "min_span_m": float((d["pos"].max(axis=1) - d["pos"].min(axis=1)).min()),
               "min_span_move": int(np.argmin(d["pos"].max(axis=1) - d["pos"].min(axis=1))),
               "last_span_m": float(d["pos"][-last:].max() - d["pos"][-last:].min()) if not d["settled"] else
               float(d["pos"][-1].max() - d["pos"][-1].min())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    x = make_field()["x"]

    main_rows, dyn = [], {}
    for n in NS:
        d, m = measure(x, n)
        main_rows.append(m); dyn[n] = d
    out["main"] = main_rows
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：800回まで、最後の50回 ----
    rob = []
    for n in NS:
        _, a = measure(x, n, moves=800)
        _, b = measure(x, n, moves=400, last=50)
        rob.append({"n": n, "moves800_smallest_pct": a["smallest_pct"], "moves800_gap_pt": a["gap_pt"], "moves800_settled": a["settled"],
                    "moves800_largest_mean_pct": a["largest_mean_pct"],
                    "last50_smallest_pct": b["smallest_pct"], "last50_gap_pt": b["gap_pt"], "last50_largest_mean_pct": b["largest_mean_pct"]})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す ----
    ref = []
    for k in range(1, 6):
        xk = make_field(seed=2606 * 100 + k)["x"]
        row = {"seed": 2606 * 100 + k}
        for n in NS:
            _, m = measure(xk, n)
            row[f"n{n}_settled"] = m["settled"]; row[f"n{n}_smallest_pct"] = m["smallest_pct"]; row[f"n{n}_gap_pt"] = m["gap_pt"]
        ref.append(row)
    out["refield"] = ref
    out["refield_range"] = {f"n{n}": [min(r[f"n{n}_smallest_pct"] for r in ref), max(r[f"n{n}_smallest_pct"] for r in ref)] for n in NS}
    print("refield", round(time.time() - t0, 1))

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    wcsv(RES / "by_n.csv", main_rows)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "refield.csv", ref)
    for n in (3, 5):
        d = dyn[n]
        rows = []
        for t in range(len(d["pos"])):
            r = {"move": t}
            for i in range(n):
                r[f"pos{i + 1}"] = float(d["pos"][t][i])
            for i in range(n):
                r[f"share{i + 1}"] = float(d["share"][t][i])
            rows.append(r)
        wcsv(DATA / f"moves_n{n}.csv", rows)
    with open(RES / "a2606_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：いちばん少ない取り分と等分 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xx = np.arange(len(NS))
    eq = [r["equal_pct"] for r in main_rows]; sm = [r["smallest_pct"] for r in main_rows]
    ax.bar(xx - 0.2, eq, width=0.38, color=LIGHT, label="等しく分けた割合（100÷数）")
    ax.bar(xx + 0.2, sm, width=0.38, color=BLUE, label="いちばん少ない売り場の取り分")
    for xi, v, r in zip(xx, sm, main_rows):
        ax.text(xi + 0.2, v + 1.0, f"{v:.3f}%" if v < 1 else f"{v:.2f}%", ha="center", fontsize=8.5)
        ax.text(xi - 0.2, r["equal_pct"] + 1.0, f"{r['equal_pct']:.2f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{r['n']}つ\n（{'落ち着いた' if r['settled'] else '落ち着かない'}）" for r in main_rows], fontsize=9.5)
    ax.set_ylabel("取り分（%）"); ax.set_ylim(0, 58)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("3つ以上では、いちばん少ない売り場の取り分はほぼ0%")
    save(fig, "a2606_smallest_vs_equal.png", SRC + "。落ち着かない場合は最後の100回のいちばん少ない取り分の平均", y=-0.05)

    # ---- 図2：5つの位置の動き ----
    d = dyn[5]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i in range(5):
        ax.plot(np.arange(len(d["pos"])), d["pos"][:, i], color=COLS[i], lw=1.1, label=f"売り場{i + 1}")
    ax.set_xlabel("動かした回数"); ax.set_ylabel("位置（m）"); ax.set_ylim(0, 1000); ax.set_xlim(0, len(d["pos"]) - 1)
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("5つは早いうちに1か所に集まって左へ動き、そのあと2つの群れに分かれて広がる", fontsize=11.5)
    save(fig, "a2606_positions_n5.png", SRC, y=-0.1)

    # ---- 図3：5つの取り分を、多い順に並べて（最後の100回） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    t = np.arange(len(d["share"]))[-100:]
    srt = -np.sort(-100 * d["share"][-100:], axis=1)
    names = ["いちばん多い", "2番目", "3番目", "4番目", "いちばん少ない"]
    for i in range(5):
        ax.plot(t, srt[:, i], color=COLS[i], lw=1.4, label=names[i])
    ax.axhline(20, color=GRAY, lw=1, ls="--")
    ax.text(t[-1], 21, "等分 20%", fontsize=9, color=INK, ha="right")
    ax.set_xlabel("動かした回数（最後の100回）"); ax.set_ylabel("取り分（%）"); ax.set_ylim(0, 60); ax.set_xlim(t[0], t[-1])
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("5つの取り分を多い順に並べると、いちばん少ない売り場はいつもほぼ0%", fontsize=11.5)
    save(fig, "a2606_shares_n5_last100.png", SRC + "。各回のあとの5つの取り分を多い順に並べた", y=-0.1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
