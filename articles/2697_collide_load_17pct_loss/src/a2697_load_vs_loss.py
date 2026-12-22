"""2697 1,000台が1分に1回ずつ好きな時に送ると、通り道を使う割合は16.7%なのに、ぶつかって消える知らせは何%なのか？（送信のぶつかり）

企画159の共通の場（場の種2697、1,000台・1分に1回・20時間、送り直しなし）の知らせをそのまま使い、
好きな時に送ったときに消える知らせの割合を、通り道を使う割合・式の目安と並べる。
確かめ：1時間ごとのばらつき、台数を変えた場（make_field(seed=269701, runs=5, n_dev=…)）、
場の作り直し（make_field(seed=2697×100＋k)、k＝1〜5、1,000台・20時間）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, collide, field_check, FIELD_EXPECTED, q_inv, MSG_MS, HOUR_MS, N_DEV, RATE_PER_MIN,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2697
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。たくさんの機器が1つの通り道へ送る架空の場、共通の場の乱数 seed 2697"
DEV_LIST = [250, 500, 750, 1000, 1500, 2000]


def side_split(t, msg=MSG_MS):
    """消えた知らせを、前の知らせだけ・後ろの知らせだけ・両方と重なったかで分ける（t は時刻の順）"""
    g = np.diff(t) < msg
    prev = np.r_[False, g]; nxt = np.r_[g, False]
    return int((prev & ~nxt).sum()), int((~prev & nxt).sum()), int((prev & nxt).sum())


def per_run(F):
    rows = []
    for i, r in enumerate(F):
        n = len(r["t"]); lost = int(collide(r["t"]).sum())
        p, q, b = side_split(r["t"])
        rows.append({"hour": i + 1, "n_msg": n, "use_pct": n * MSG_MS / HOUR_MS * 100, "lost": lost,
                     "lost_pct": lost / n * 100, "formula_lost_pct_from_n": (1 - np.exp(-2 * n * MSG_MS / HOUR_MS)) * 100,
                     "lost_prev_only": p, "lost_next_only": q, "lost_both": b})
    return rows


def summary(F, n_dev):
    rows = per_run(F)
    n = sum(x["n_msg"] for x in rows); lost = sum(x["lost"] for x in rows)
    G = n_dev * RATE_PER_MIN / 60000 * MSG_MS
    lp = np.array([x["lost_pct"] for x in rows])
    return {"n_dev": n_dev, "hours": len(rows), "use_pct_set": G * 100,
            "use_pct_meas": float(np.mean([x["use_pct"] for x in rows])),
            "n_msg": int(n), "lost": int(lost), "lost_pct": lost / n * 100, "delivered_pct": 100 - lost / n * 100,
            "formula_lost_pct": (1 - np.exp(-2 * G)) * 100, "lost_over_use_set": lost / n * 100 / (G * 100),
            "run_lost_pct_mean": float(lp.mean()), "run_lost_pct_min": float(lp.min()), "run_lost_pct_max": float(lp.max())}, rows


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値：共通の場（1,000台・20時間） ----
    m, rows = summary(F, N_DEV)
    p = sum(x["lost_prev_only"] for x in rows); q = sum(x["lost_next_only"] for x in rows); b = sum(x["lost_both"] for x in rows)
    m["lost_prev_only"] = int(p); m["lost_next_only"] = int(q); m["lost_both"] = int(b)
    m["lost_prev_only_pct_of_lost"] = p / m["lost"] * 100
    m["lost_next_only_pct_of_lost"] = q / m["lost"] * 100
    m["lost_both_pct_of_lost"] = b / m["lost"] * 100
    # 片側（前だけ）の10ms の幅で数えたら：前の知らせとの差が10ms 未満の割合
    tprev = sum(int((np.diff(r["t"]) < MSG_MS).sum()) for r in F)
    m["share_prev_within_10ms_pct"] = tprev / m["n_msg"] * 100
    G = m["use_pct_set"] / 100
    m["formula_one_side_pct"] = (1 - np.exp(-G)) * 100
    # 1,000台の送る量（件/秒、置いた値）と、好きな時に送る決まりで届く数の山の目安（3,000台、50/e 件/秒）
    m["send_per_s_set"] = N_DEV * RATE_PER_MIN / 60
    m["formula_peak_pure_per_s"] = 50 / np.e
    m["send_over_formula_peak_pct"] = m["send_per_s_set"] / m["formula_peak_pure_per_s"] * 100
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：台数を変える（seed 269701、5時間） ----
    by_dev = []
    for nd in DEV_LIST:
        Fx = F if nd == N_DEV else make_field(seed=NO * 100 + 1, runs=5, n_dev=nd)
        s, _ = summary(Fx, nd)
        s["field"] = "共通の場（20時間）" if nd == N_DEV else "seed 269701・5時間"
        by_dev.append(s)
    out["by_devices"] = by_dev
    print("dev", round(time.time() - t0, 1))

    # ---- 確かめ：場の作り直し（1,000台・20時間） ----
    ref = []
    for k in range(1, 6):
        s, _ = summary(make_field(seed=NO * 100 + k), N_DEV)
        s["seed"] = NO * 100 + k
        ref.append(s)
    out["refield"] = ref
    print("ref", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_devices.csv", by_dev)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "per_hour.csv", rows)

    # ---- 図1：使う割合と消える割合 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["通り道を使う割合\n（置いた値）", "消える知らせ\n（式の目安）", "消える知らせ\n（20時間で数えた）"]
    vals = [m["use_pct_set"], m["formula_lost_pct"], m["lost_pct"]]
    ax.bar(range(3), vals, color=[GRAY, LIGHT, ORANGE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, f"{v:.3f}%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=10)
    ax.set_ylim(0, 35); ax.set_ylabel("割合（%）")
    ax.set_title(f"1,000台・1分に1回：使う割合の{m['lost_over_use_set']:.3f}倍が消える", fontsize=12)
    save(fig, f"a{NO}_use_vs_lost.png", SRC + "。好きな時に送る、送り直しなし、20時間")

    # ---- 図2：1時間ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    h = [x["hour"] for x in rows]; lp = [x["lost_pct"] for x in rows]
    ax.plot(h, lp, "o-", color=ORANGE, label="消えた知らせ（1時間ごと）")
    ax.axhline(m["formula_lost_pct"], color=BLUE, ls="--", lw=1.2, label=f"式の目安 {m['formula_lost_pct']:.3f}%")
    ax.set_xticks(h); ax.set_xlabel("何時間目"); ax.set_ylabel("消えた知らせの割合（%）")
    ax.set_ylim(27.8, 28.9); ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.set_title("1時間ごとの消える割合（1,000台）", fontsize=12)
    save(fig, f"a{NO}_per_hour.png", SRC + "。1時間ごとの割合、縦軸は27.8%から")

    # ---- 図3：台数を変えると ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    gx = np.linspace(0, 0.36, 200)
    ax.plot(gx * 100, gx * 100, color=GRAY, ls=":", lw=1.2, label="使う割合と同じ値（比べのための線）")
    ax.plot(gx * 100, (1 - np.exp(-2 * gx)) * 100, color=BLUE, lw=1.4, label="式の目安 1−e^(−2G)")
    ax.plot([x["use_pct_set"] for x in by_dev], [x["lost_pct"] for x in by_dev], "o", color=ORANGE, ms=7,
            label="数えた値（250〜2,000台）")
    for x in by_dev:
        ax.annotate(f"{x['n_dev']:,}台", (x["use_pct_set"], x["lost_pct"]), textcoords="offset points", xytext=(-6, 8),
                    fontsize=8.5, ha="right")
    ax.set_xlim(0, 36); ax.set_ylim(0, 55)
    ax.set_xlabel("通り道を使う割合 G（%）"); ax.set_ylabel("消えた知らせの割合（%）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title("使う割合が小さいうちは、消える割合はその約2倍", fontsize=12)
    save(fig, f"a{NO}_by_devices.png", SRC + "。1,000台は共通の場20時間、ほかは seed 269701 の5時間")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
