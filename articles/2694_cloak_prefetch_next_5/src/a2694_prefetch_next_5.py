"""2694 列の前の5人の札を先に読み、棚から出しておく決まりにすると、窓口4つのままで受け取りの列が消えるまでの時間はどれだけ縮むのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・預ける3割・窓口4つ・空いた近い棚）で、返し方だけを変える。
まとめて出す決まり：窓口が空いたら、そのとき着いている列の前の5人（少なくとも1人）の札を読み（1人5秒ずつ）、
いちばん遠い場所まで1回の往復でまとめて出し、順に渡す（手の時間は1人ずつ）。
1人ずつ返す既定（batch=1）と、同じ人・同じ乱数で比べる。場面の乱数は使わない（場面の種2694は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, fifo, fifo_batch, field_check, q_inv, FIELD_EXPECTED, END_S, RET_BASE,
                    WALK_MPS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2694
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場、乱数 seed 2685、100日"
BATCHES = (1, 2, 3, 5, 10)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def rounds_mean_size(B):
    """まとめて出した1回の人数の平均（待った人の回だけ）。同じ回の人は列を離れた時刻が同じ"""
    r = np.argsort(B["t_out"], kind="stable")
    st = B["ret_start"][r]; waited = (B["ret_wait"][r] > 0)
    brk = np.flatnonzero(np.diff(st) != 0) + 1
    groups = np.split(np.arange(len(st)), brk)
    sz = [len(g) for g in groups if waited[g].any()]
    return float(np.mean(sz)) if sz else 0.0


def day_stats(B):
    return {"clear_min": B["clear_s"] / 60, "wait_min": float(B["ret_wait"].mean() / 60),
            "wait_max_min": float(B["ret_wait"].max() / 60),
            "done_min": float((B["ret_end"] - B["t_out"]).mean() / 60),
            "waited_pct": float(100 * np.mean(B["ret_wait"] > 0)), "line_max": B["ret_line_max"]}


def line_curve(B, grid):
    """終わってからの時刻 grid（分）ごとの受け取りの列の人数（着いて、まだ窓口を離れていない人）"""
    t = END_S + grid * 60
    a = np.sort(B["t_out"]); s = np.sort(B["ret_start"])
    return np.searchsorted(a, t, side="right") - np.searchsorted(s, t, side="right")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    days = list(iter_field())
    res = {}
    for b in BATCHES:
        res[b] = [build_day(D, batch=b) for D in days]
    res0 = {b: [build_day(D, batch=b, look=0.0) for D in days] for b in (1, 5)}

    # 確かめ：まとめて出す作りで1人ずつ（batch=1）にすると、1人ずつ返す既定の作りと同じになるか
    max_abs = 0.0
    for D, B in zip(days, res[1]):
        r = np.argsort(B["t_out"], kind="stable")
        hand = RET_BASE * D["h_out"][B["idx"]][r]
        look = np.full(B["n"], 5.0); dist = B["dist"][r]
        s_, e_ = fifo_batch(B["t_out"][r], hand, look, dist, 4, 1)
        max_abs = max(max_abs, float(np.abs(e_ - B["ret_end"][r]).max()))
    out["check_batch1_same_as_one_by_one_max_abs_s"] = max_abs

    tab = []
    for b in BATCHES:
        st = [day_stats(B) for B in res[b]]
        row = {"batch": b, "look_s": 5.0}
        for k in ("clear_min", "wait_min", "wait_max_min", "done_min", "waited_pct", "line_max"):
            row[k] = float(np.mean([s[k] for s in st]))
        row["clear_q10"] = float(q_inv([s["clear_min"] for s in st], 0.1))
        row["clear_q90"] = float(q_inv([s["clear_min"] for s in st], 0.9))
        row["round_size_mean"] = float(np.mean([rounds_mean_size(B) for B in res[b]]))
        tab.append(row)
    for b in (1, 5):
        st = [day_stats(B) for B in res0[b]]
        row = {"batch": b, "look_s": 0.0}
        for k in ("clear_min", "wait_min", "wait_max_min", "done_min", "waited_pct", "line_max"):
            row[k] = float(np.mean([s[k] for s in st]))
        row["clear_q10"] = float(q_inv([s["clear_min"] for s in st], 0.1))
        row["clear_q90"] = float(q_inv([s["clear_min"] for s in st], 0.9))
        row["round_size_mean"] = float(np.mean([rounds_mean_size(B) for B in res0[b]]))
        tab.append(row)
    for row in tab:
        ref = tab[0] if row["look_s"] == 5.0 else tab[len(BATCHES)]
        row["clear_cut_from_one_by_one_min"] = ref["clear_min"] - row["clear_min"]
    base = tab[0]; b5 = tab[BATCHES.index(5)]
    c1 = np.array([B["clear_s"] / 60 for B in res[1]]); c5 = np.array([B["clear_s"] / 60 for B in res[5]])
    out["main"] = {"one_by_one": base, "batch5": b5,
                   "clear_cut_min": base["clear_min"] - b5["clear_min"],
                   "clear_ratio": b5["clear_min"] / base["clear_min"],
                   "clear_cut_per_day": summ(c1 - c5),
                   "days_batch5_shorter_pct": float(100 * np.mean(c5 < c1)),
                   "wait_cut_min": base["wait_min"] - b5["wait_min"],
                   "ret_svc_one_by_one_mean_s": float(np.mean([B["ret_svc"].mean() for B in res[1]])),
                   "walk_one_by_one_mean_s": float(np.mean([(2 * B["dist"] / WALK_MPS).mean() for B in res[1]]))}
    look0_1 = tab[len(BATCHES)]; look0_5 = tab[len(BATCHES) + 1]
    out["look0"] = {"one_by_one": look0_1, "batch5": look0_5, "clear_cut_min": look0_1["clear_min"] - look0_5["clear_min"]}
    out["by_batch"] = tab

    # ---- 書き出し ----
    with open(RES / "by_batch.csv", "w", encoding="utf-8") as f:
        ks = list(tab[0].keys()); f.write(",".join(ks) + "\n")
        for x in tab:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "days_clear.csv", "w", encoding="utf-8") as f:
        f.write("day,clear_min_one_by_one,clear_min_batch5,wait_min_one_by_one,wait_min_batch5\n")
        for d in range(len(days)):
            f.write(f"{d + 1},{c1[d]:.6f},{c5[d]:.6f},{res[1][d]['ret_wait'].mean() / 60:.6f},{res[5][d]['ret_wait'].mean() / 60:.6f}\n")
    grid = np.arange(0, 141, 1.0)
    l1 = line_curve(res[1][0], grid); l5 = line_curve(res[5][0], grid)
    with open(DATA / "day1_line.csv", "w", encoding="utf-8") as f:
        f.write("min_after_end,line_one_by_one,line_batch5\n")
        for g, a, b in zip(grid, l1, l5):
            f.write(f"{int(g)},{int(a)},{int(b)}\n")

    # ---- 図1：まとめる人数と列が消えるまで ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    xs = np.arange(len(BATCHES)); v = [r["clear_min"] for r in tab[:len(BATCHES)]]
    cols = [GRAY if b != 5 else ORANGE for b in BATCHES]; cols[0] = BLUE
    ax.bar(xs, v, color=cols, width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 2, f"{vv:.3f}分", ha="center", fontsize=9.5)
    ax.axhline(base["clear_min"], color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels(["1人ずつ\n（既定）", "前の2人", "前の3人", "前の5人", "前の10人"])
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("列が消えるまで（終わってからの分、100日の平均）")
    ax.set_title("列の前の何人をまとめて出すか（窓口4つ・見る時間1人5秒）", fontsize=12)
    save(fig, "a2694_clear_by_batch.png", SRC)

    # ---- 図2：1日目の列の人数 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    ax.plot(grid, l1, color=BLUE, lw=1.8, label="1人ずつ返す")
    ax.plot(grid, l5, color=ORANGE, lw=1.8, label="前の5人をまとめて出す")
    ax.axvline(30, color=GRAY, lw=0.8, ls="--"); ax.text(31, max(l1) * 0.06, "終わってから30分", fontsize=8.5, color=GRAY)
    ax.set_xlabel("終わってからの分"); ax.set_ylabel("受け取りの列の人数")
    ax.set_ylim(0, None); ax.set_xlim(0, 140)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("1日目の受け取りの列の人数（1分ごと）", fontsize=12)
    save(fig, "a2694_day1_line.png", SRC + "の1日目")

    # ---- 図3：日ごとの列が消えるまで ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    bins = np.arange(np.floor(min(c5.min(), c1.min())) - 1, np.ceil(max(c1.max(), c5.max())) + 2, 1.0)
    ax.hist(c1, bins=bins, color=BLUE, alpha=0.8, label="1人ずつ返す")
    ax.hist(c5, bins=bins, color=ORANGE, alpha=0.8, label="前の5人をまとめて出す")
    ax.set_xlabel("列が消えるまで（終わってからの分）"); ax.set_ylabel("日数（100日のうち）")
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("日ごとの列が消えるまでの時間", fontsize=12)
    save(fig, "a2694_days_hist.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
