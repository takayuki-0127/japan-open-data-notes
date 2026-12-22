"""2632 ロックを1件ずつにすると取る・外す手間（1回0.01ms）が件数分かかるので、1秒100件のときは
表全体に1つのロックより、1件が終わるまでの時間が長くなるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。開いた形・1時間。1件が触るデータ5件（番号の小さい順に1つずつ取る）。
表全体に1つ：取る・外すで0.02ms を持つ時間に足す（来た順に並んで待つ）。
1件ずつ：取る・外すで 0.01ms×2×ロックの数 を仕事の時間に足す。
1件が終わるまでの時間＝終わった時刻−来た時刻 の平均。主な値は1秒100件。
確かめに、1秒10・20・50・200件、触るデータ1件。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, locksets, lock_count, sim_locks, fifo_single, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2632
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（乱数 seed 2625）"
OH = 0.01                     # 取る・外す手間（1回 ms）
RATES = (10, 20, 50, 100, 200)
R_MAIN = 100


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    rows = []
    for rate in RATES:
        F = make_field(rate)
        t, S = F["t"], F["S"]
        a = fifo_single(t, S + 2 * OH)
        row = {"rate": rate, "n_tx": int(len(t)),
               "table_resp": float((a["end"] - t).mean()), "table_wait": float(a["wait"].mean()),
               "table_waited_pct": float((a["wait"] > 0).mean() * 100), "table_overhead": 2 * OH}
        for K in (5, 1):
            L = locksets(F["item"], K, "sorted")
            b = sim_locks(S, L, t=t, overhead=OH, deadlock=False)
            row[f"row{K}_resp"] = float((b["end"] - t).mean())
            row[f"row{K}_wait"] = float(b["wait"].mean())
            row[f"row{K}_waited_pct"] = float(b["waited"].mean() * 100)
            row[f"row{K}_overhead"] = float((OH * 2 * lock_count(L)).mean())
            print(rate, K, round(time.time() - t0, 1), flush=True)
        row["diff_table_minus_row5"] = row["table_resp"] - row["row5_resp"]
        row["diff_table_minus_row1"] = row["table_resp"] - row["row1_resp"]
        row["S_mean"] = float(S.mean())
        rows.append(row)
        del F, t, S, a
    main_row = [r for r in rows if r["rate"] == R_MAIN][0]
    # 入れかわる所（表全体−1件ずつ（5件）の差の符号が変わる2つの件数）
    cross = None
    for a, b in zip(rows[:-1], rows[1:]):
        if a["diff_table_minus_row5"] < 0 <= b["diff_table_minus_row5"]:
            cross = [a["rate"], b["rate"]]
    out["main"] = {**main_row, "row5_longer": main_row["row5_resp"] > main_row["table_resp"], "cross_between": cross,
                   "overhead_gap_row5_minus_table": main_row["row5_overhead"] - main_row["table_overhead"]}
    out["by_rate"] = rows

    def wcsv(path, rws, keys=None):
        with open(path, "w", encoding="utf-8") as f:
            ks = keys or list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rate.csv", rows)
    wcsv(DATA / "resp_by_rate.csv", rows, ["rate", "table_resp", "row5_resp", "row1_resp", "table_wait", "row5_wait",
                                           "row5_overhead"])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    r4 = lambda v: round_half_up(v, 4)
    x = np.arange(len(RATES))
    # ---- 図1：1秒の件数ごとの、1件が終わるまでの時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x, [r["table_resp"] for r in rows], color=ORANGE, marker="o", lw=2, label="表全体に1つ（手間0.02ms）")
    ax.plot(x, [r["row5_resp"] for r in rows], color=BLUE, marker="s", lw=2, label="1件ずつ・触るデータ5件（手間 平均約0.1ms）")
    ax.plot(x, [r["row1_resp"] for r in rows], color=GRAY, marker="^", ls="--", label="1件ずつ・触るデータ1件（手間0.02ms）")
    txt = "1件が終わるまでの時間の平均（ms）\n" + "\n".join(
        f"1秒{r['rate']}件：表全体 {r4(r['table_resp'])}／1件ずつ5件 {r4(r['row5_resp'])}／1件ずつ1件 {r4(r['row1_resp'])}"
        for r in rows)
    ax.text(0.02, 0.78, txt, transform=ax.transAxes, fontsize=7.8, va="top", ha="left", color=INK, linespacing=1.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}件" for r in RATES])
    ax.set_xlabel("1秒に来る件数")
    ax.set_ylabel("1件が終わるまでの時間の平均（ms）")
    ax.set_ylim(1.9, max(r["table_resp"] for r in rows) * 1.08)
    ax.set_title("1件が終わるまでの時間（1時間）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_resp_by_rate.png", SRC + "。縦軸は1.9ms から")

    # ---- 図2：1秒100件の内わけ（持つ時間・手間・待ち） ----
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labs = ["表全体に1つ", "1件ずつ（触るデータ5件）"]
    sm = main_row["S_mean"]
    ovs = [main_row["table_overhead"], main_row["row5_overhead"]]
    wts = [main_row["table_wait"], main_row["row5_wait"]]
    y = np.arange(2)[::-1]
    ax.barh(y, [sm, sm], color=GRAY, height=0.5, label="仕事の時間")
    ax.barh(y, ovs, left=[sm, sm], color=GREEN, height=0.5, label="取る・外す手間")
    ax.barh(y, wts, left=[sm + ovs[0], sm + ovs[1]], color=ORANGE, height=0.5, label="待ち")
    for yy, o, w in zip(y, ovs, wts):
        ax.text(sm + o + w + 0.03, yy, f"計 {r4(sm + o + w)}ms（手間 {r4(o)}・待ち {r4(w)}）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.set_xlim(0, 3.6); ax.set_xlabel("ms（平均）")
    ax.set_title("1秒100件での、1件が終わるまでの時間の内わけ")
    ax.legend(fontsize=8.5, loc="center right", frameon=False)
    save(fig, f"a{NO}_breakdown_100.png", SRC + "。1秒100件・1時間", y=-0.07)

    # ---- 図3：差（表全体−1件ずつ） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    d5 = [r["diff_table_minus_row5"] for r in rows]
    ax.bar(x, d5, color=[BLUE if v >= 0 else ORANGE for v in d5], width=0.55)
    for i, v in enumerate(d5):
        ax.text(i, v + (0.03 if v >= 0 else -0.03), f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}件" for r in RATES])
    ax.set_xlabel("1秒に来る件数")
    ax.set_ylabel("表全体に1つ − 1件ずつ（ms）")
    lo, hi = min(d5), max(d5)
    ax.set_ylim(lo - 0.15, hi + 0.15)
    ax.set_title("正なら1件ずつ（触るデータ5件）の方が短い")
    save(fig, f"a{NO}_diff.png", SRC + "。1件が終わるまでの時間の平均の差")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
