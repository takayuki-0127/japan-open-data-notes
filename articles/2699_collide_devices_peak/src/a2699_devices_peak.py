"""2699 台数を増やしていくと、1秒に届く知らせの数はどこで頭打ちになり、何台から下がりはじめるのか？（送信のぶつかり）

企画159の共通の場の決まり（1分に1回・知らせ10ms・重なると全部消える、送り直しなし）のまま、台数を250〜8,000台
（250刻み、32通り）に変える。rng＝np.random.default_rng(2699) から台数の小さい順に make_run(rng, 台数) を5時間ずつ引く。
1秒に届く数＝届いた知らせ÷(5×3,600)。同じ知らせで、好きな時に送る決まりと枠の初めにそろえる決まりを数える。
確かめ：1分に2回（default_rng(269901)、250〜4,000台、5時間）、10時間（default_rng(269902)、32通り）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_run, collide, slot_collide, field_check, FIELD_EXPECTED, MSG_MS, HOUR_MS, N_DEV,
                    RATE_PER_MIN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2699
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。たくさんの機器が1つの通り道へ送る架空の場、台数の場の乱数 seed 2699"
NS = np.arange(250, 8001, 250)


def sweep(rng, ns, hours, rate=RATE_PER_MIN):
    rows = []
    for nd in ns:
        n = okP = okS = 0
        for _ in range(hours):
            r = make_run(rng, int(nd), rate)
            n += len(r["t"]); okP += int((~collide(r["t"])).sum()); okS += int((~slot_collide(r["t"])).sum())
        G = nd * rate / 60000 * MSG_MS
        sec = hours * 3600
        rows.append({"n_dev": int(nd), "G": G, "send_per_s": n / sec, "thr_pure_per_s": okP / sec, "thr_slot_per_s": okS / sec,
                     "delivered_pure_pct": okP / n * 100, "delivered_slot_pct": okS / n * 100,
                     "formula_thr_pure_per_s": nd * rate / 60 * np.exp(-2 * G),
                     "formula_thr_slot_per_s": nd * rate / 60 * np.exp(-G)})
    return rows


def peaks(rows):
    N = np.array([r["n_dev"] for r in rows])
    P = np.array([r["thr_pure_per_s"] for r in rows]); S = np.array([r["thr_slot_per_s"] for r in rows])
    dP = np.diff(P); dS = np.diff(S)
    iP, iS = int(P.argmax()), int(S.argmax())
    out = {"peak_pure_n": int(N[iP]), "peak_pure_per_s": float(P[iP]), "peak_slot_n": int(N[iS]), "peak_slot_per_s": float(S[iS]),
           "first_drop_pure_n": int(N[1:][dP < 0][0]) if (dP < 0).any() else None,
           "first_drop_slot_n": int(N[1:][dS < 0][0]) if (dS < 0).any() else None}
    # 山の前後で「山の1%以内」に入る台数の幅（頭打ちの幅）
    inP = N[P >= 0.99 * P.max()]; inS = N[S >= 0.99 * S.max()]
    out["pure_within1pct_n"] = [int(inP.min()), int(inP.max())]
    out["slot_within1pct_n"] = [int(inS.min()), int(inS.max())]
    return out


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def at(rows, nd, k):
    return [r[k] for r in rows if r["n_dev"] == nd][0]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows = sweep(np.random.default_rng(NO), NS, 5)
    pk = peaks(rows)
    m = dict(pk)
    m["formula_peak_pure_n"] = 3000; m["formula_peak_pure_per_s"] = 50 / np.e
    m["formula_peak_slot_n"] = 6000; m["formula_peak_slot_per_s"] = 100 / np.e
    for nd in [1000, 2000, 3000, 3250, 6000, 6250, 8000]:
        m[f"pure_{nd}"] = at(rows, nd, "thr_pure_per_s"); m[f"slot_{nd}"] = at(rows, nd, "thr_slot_per_s")
        m[f"send_{nd}"] = at(rows, nd, "send_per_s")
    m["delivered_pure_pct_3000"] = at(rows, 3000, "delivered_pure_pct")
    m["delivered_slot_pct_6000"] = at(rows, 6000, "delivered_slot_pct")
    # 1,000台の送る量（置いた値）と、好きな時に送る決まりで届く数の山
    m["send_1000_set_per_s"] = 1000 / 60
    m["send_1000_over_peak_pure"] = (1000 / 60) / pk["peak_pure_per_s"]
    m["send_1000_over_formula_peak"] = (1000 / 60) / (50 / np.e)
    for key, f in [("pure", "formula_thr_pure_per_s"), ("slot", "formula_thr_slot_per_s")]:
        dif = np.array([r[f"thr_{key}_per_s"] - r[f] for r in rows])
        i = int(np.abs(dif).argmax())
        m[f"max_abs_diff_{key}_per_s"] = float(dif[i]); m[f"max_abs_diff_{key}_n"] = int(NS[i])
    out["main"] = m
    out["sweep_5h"] = rows
    print("main", round(time.time() - t0, 1))

    rows2 = sweep(np.random.default_rng(NO * 100 + 1), np.arange(250, 4001, 250), 5, rate=2.0)
    out["rate2"] = {"peaks": peaks(rows2), "formula_peak_pure_n": 1500, "formula_peak_slot_n": 3000}
    print("rate2", round(time.time() - t0, 1))
    rows3 = sweep(np.random.default_rng(NO * 100 + 2), NS, 10)
    out["hours10"] = {"peaks": peaks(rows3)}
    for nd in [1000, 2000, 3000, 3250, 6000, 8000]:
        out["hours10"][f"pure_{nd}"] = at(rows3, nd, "thr_pure_per_s"); out["hours10"][f"slot_{nd}"] = at(rows3, nd, "thr_slot_per_s")
    print("h10", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "sweep_5h.csv", rows)
    wcsv(RES / "rate2_5h.csv", rows2)
    wcsv(RES / "sweep_10h.csv", rows3)
    wcsv(DATA / "throughput_by_devices.csv",
         [{"n_dev": r["n_dev"], "thr_pure_per_s": r["thr_pure_per_s"], "thr_slot_per_s": r["thr_slot_per_s"],
           "formula_thr_pure_per_s": r["formula_thr_pure_per_s"], "formula_thr_slot_per_s": r["formula_thr_slot_per_s"]}
          for r in rows])

    # ---- 図1：1秒に届く数 ----
    N = NS
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    nx = np.linspace(0, 8000, 400)
    ax.plot(nx, nx / 60 * np.exp(-2 * nx / 6000), color=BLUE, lw=1, ls="--", alpha=0.8)
    ax.plot(nx, nx / 60 * np.exp(-nx / 6000), color=ORANGE, lw=1, ls="--", alpha=0.8)
    ax.plot(N, [r["thr_pure_per_s"] for r in rows], "o-", color=BLUE, ms=4, label="好きな時に送る（数えた値）")
    ax.plot(N, [r["thr_slot_per_s"] for r in rows], "s-", color=ORANGE, ms=4, label="枠の初めにそろえる（数えた値）")
    ax.plot([], [], color=GRAY, ls="--", label="式の目安（破線。数えた値とほぼ重なる）")
    ax.annotate(f"山 {pk['peak_pure_n']:,}台\n{pk['peak_pure_per_s']:.3f}件/秒", (pk["peak_pure_n"], pk["peak_pure_per_s"]),
                textcoords="offset points", xytext=(-10, 18), fontsize=9, ha="center", color=BLUE)
    ax.annotate(f"山 {pk['peak_slot_n']:,}台\n{pk['peak_slot_per_s']:.3f}件/秒", (pk["peak_slot_n"], pk["peak_slot_per_s"]),
                textcoords="offset points", xytext=(0, -38), fontsize=9, ha="center", color=ORANGE)
    ax.axvline(2000, color=GRAY, lw=0.8, ls=":")
    ax.text(2050, 1.5, "大枠の上限\n2,000台", fontsize=8.5, color=GRAY)
    ax.set_xlim(0, 8200); ax.set_ylim(0, 42)
    ax.set_xlabel("台数（1台が1分に1回）"); ax.set_ylabel("1秒に届く知らせ（件/秒）")
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.set_title("台数と1秒に届く数（5時間ずつ）", fontsize=12)
    save(fig, f"a{NO}_throughput.png", SRC + "。250台刻み、送り直しなし")

    # ---- 図2：届く割合 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.plot(N, [r["delivered_pure_pct"] for r in rows], "o-", color=BLUE, ms=4, label="好きな時に送る")
    ax.plot(N, [r["delivered_slot_pct"] for r in rows], "s-", color=ORANGE, ms=4, label="枠の初めにそろえる")
    ax.set_xlim(0, 8200); ax.set_ylim(0, 100)
    ax.set_xlabel("台数（1台が1分に1回）"); ax.set_ylabel("届いた知らせの割合（%）")
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.set_title("届く割合は台数とともに下がり続ける", fontsize=12)
    save(fig, f"a{NO}_delivered_pct.png", SRC + "。250台刻み、5時間ずつ")

    # ---- 図3：山のまわりを拡大、5時間と10時間 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    sel = (N >= 2000) & (N <= 4500)
    ax.plot(N[sel], np.array([r["thr_pure_per_s"] for r in rows])[sel], "o-", color=BLUE, ms=5, label="5時間（主な値）")
    ax.plot(N[sel], np.array([r["thr_pure_per_s"] for r in rows3])[sel], "^-", color=GREEN, ms=5, label="10時間（確かめ）")
    nx2 = np.linspace(2000, 4500, 200)
    ax.plot(nx2, nx2 / 60 * np.exp(-2 * nx2 / 6000), color=GRAY, ls="--", lw=1, label="式の目安")
    ax.set_xlabel("台数（1台が1分に1回）"); ax.set_ylabel("1秒に届く知らせ（件/秒）")
    ax.set_ylim(16.5, 19.0)
    ax.legend(fontsize=9, loc="lower center", frameon=False)
    ax.set_title("好きな時に送る決まりの山のまわり（2,000〜4,500台）", fontsize=12)
    save(fig, f"a{NO}_peak_zoom.png", SRC + "（10時間は seed 269902）。縦軸は16.5件/秒から")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
