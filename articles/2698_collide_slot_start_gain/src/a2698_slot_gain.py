"""2698 送る時刻を10msの枠の初めにそろえると、届く割合は何ポイント上がるのか？（送信のぶつかり）

企画159の共通の場（場の種2697、1,000台・1分に1回・20時間、送り直しなし）の同じ知らせを、
好きな時に送る決まりと、次の枠の初め（10ms の倍数）にそろえて送る決まりで数え、届く割合の差を出す。
確かめ：1時間ごとの差、台数を変えた場（make_field(seed=269801, runs=5, n_dev=…)）、
場の作り直し（make_field(seed=2698×100＋k)、k＝1〜5、1,000台・20時間）、枠を待つ時間。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, collide, slot_collide, slot_start, field_check, FIELD_EXPECTED, q_inv, MSG_MS, HOUR_MS,
                    N_DEV, RATE_PER_MIN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2698
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。たくさんの機器が1つの通り道へ送る架空の場、共通の場の乱数 seed 2697"
DEV_LIST = [250, 500, 750, 1000, 1500, 2000]


def summary(F, n_dev):
    n = 0; okP = 0; okS = 0; rows = []
    for i, r in enumerate(F):
        a = int((~collide(r["t"])).sum()); b = int((~slot_collide(r["t"])).sum()); k = len(r["t"])
        rows.append({"hour": i + 1, "n_msg": k, "delivered_pure_pct": a / k * 100, "delivered_slot_pct": b / k * 100,
                     "gain_pt": (b - a) / k * 100})
        n += k; okP += a; okS += b
    G = n_dev * RATE_PER_MIN / 60000 * MSG_MS
    dp, ds = okP / n * 100, okS / n * 100
    g = np.array([x["gain_pt"] for x in rows])
    return {"n_dev": n_dev, "hours": len(rows), "use_pct_set": G * 100, "n_msg": int(n),
            "delivered_pure_pct": dp, "delivered_slot_pct": ds, "gain_pt": ds - dp, "gain_rel_pct": (ds / dp - 1) * 100,
            "lost_pure_pct": 100 - dp, "lost_slot_pct": 100 - ds, "lost_cut_rel_pct": (1 - (100 - ds) / (100 - dp)) * 100,
            "formula_pure_pct": np.exp(-2 * G) * 100, "formula_slot_pct": np.exp(-G) * 100,
            "formula_gain_pt": (np.exp(-G) - np.exp(-2 * G)) * 100,
            "run_gain_pt_min": float(g.min()), "run_gain_pt_max": float(g.max())}, rows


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

    m, rows = summary(F, N_DEV)
    wait = np.concatenate([slot_start(r["t"]) - r["t"] for r in F])
    m["slot_wait_mean_ms"] = float(wait.mean()); m["slot_wait_max_ms"] = float(wait.max())
    m["slot_wait_q90_ms"] = float(q_inv(wait, 0.9))
    # 枠にそろえたときの1枠の中の知らせの数（2つ以上の枠の内わけ）
    sizes = []
    for r in F:
        k = np.ceil(r["t"] / MSG_MS).astype(np.int64)
        _, c = np.unique(k, return_counts=True)
        sizes.append(c)
    c = np.concatenate(sizes)
    m["slots_with_1"] = int((c == 1).sum()); m["slots_with_2plus"] = int((c >= 2).sum())
    m["msgs_in_2plus_slots"] = int(c[c >= 2].sum())
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    by_dev = []
    for nd in DEV_LIST:
        Fx = F if nd == N_DEV else make_field(seed=NO * 100 + 1, runs=5, n_dev=nd)
        s, _ = summary(Fx, nd)
        s["field"] = "共通の場（20時間）" if nd == N_DEV else "seed 269801・5時間"
        by_dev.append(s)
    out["by_devices"] = by_dev
    ref = []
    for k in range(1, 6):
        s, _ = summary(make_field(seed=NO * 100 + k), N_DEV)
        s["seed"] = NO * 100 + k
        ref.append(s)
    out["refield"] = ref
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_devices.csv", by_dev)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "per_hour.csv", rows)

    # ---- 図1：届く割合 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(2)
    sim = [m["delivered_pure_pct"], m["delivered_slot_pct"]]
    fml = [m["formula_pure_pct"], m["formula_slot_pct"]]
    ax.bar(x - 0.17, sim, 0.32, color=[BLUE, ORANGE], label="数えた値（20時間）")
    ax.bar(x + 0.17, fml, 0.32, color=LIGHT, label="式の目安")
    for i in range(2):
        ax.text(i - 0.17, sim[i] + 1, f"{sim[i]:.3f}%", ha="center", fontsize=9.5)
        ax.text(i + 0.17, fml[i] + 1, f"{fml[i]:.3f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["好きな時に送る", "枠の初めにそろえる"])
    ax.set_ylim(0, 100); ax.set_ylabel("届いた知らせの割合（%）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title(f"枠にそろえると +{m['gain_pt']:.3f}ポイント（1,000台・1分に1回）", fontsize=12)
    save(fig, f"a{NO}_delivered.png", SRC + "。送り直しなし、20時間")

    # ---- 図2：台数を変えたときの差 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    gx = np.linspace(0, 0.36, 200)
    ax.plot(gx * 100, (np.exp(-gx) - np.exp(-2 * gx)) * 100, color=BLUE, lw=1.4, label="式の目安 e^(−G)−e^(−2G)")
    ax.plot([s["use_pct_set"] for s in by_dev], [s["gain_pt"] for s in by_dev], "o", color=ORANGE, ms=7,
            label="数えた値（250〜2,000台）")
    for s in by_dev:
        ax.annotate(f"{s['n_dev']:,}台", (s["use_pct_set"], s["gain_pt"]), textcoords="offset points", xytext=(6, -12),
                    fontsize=8.5)
    ax.set_xlim(0, 36); ax.set_ylim(0, 25)
    ax.set_xlabel("通り道を使う割合 G（%）"); ax.set_ylabel("届く割合の差（ポイント）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title("枠にそろえて上がるポイントは、使う割合とともに大きくなる", fontsize=12)
    save(fig, f"a{NO}_gain_by_devices.png", SRC + "。1,000台は共通の場20時間、ほかは seed 269801 の5時間")

    # ---- 図3：1時間ごとの差 ----
    fig, ax = plt.subplots(figsize=(8, 4.0))
    h = [r_["hour"] for r_ in rows]
    ax.plot(h, [r_["gain_pt"] for r_ in rows], "o-", color=ORANGE, label="数えた差（1時間ごと）")
    ax.axhline(m["formula_gain_pt"], color=BLUE, ls="--", lw=1.2, label=f"式の目安 {m['formula_gain_pt']:.3f}ポイント")
    ax.set_xticks(h); ax.set_xlabel("何時間目"); ax.set_ylabel("届く割合の差（ポイント）")
    ax.set_ylim(12.0, 14.0); ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.set_title("1時間ごとの差（1,000台）", fontsize=12)
    save(fig, f"a{NO}_gain_per_hour.png", SRC + "。縦軸は12ポイントから")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
