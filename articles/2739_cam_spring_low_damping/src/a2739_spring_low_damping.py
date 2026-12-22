"""2739 ばねのように追う追いかけ方で止まり具合を弱くすると、急に止まった印を何単位行き過ぎ、何回行き来するのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。rec_run_stop()（1秒8単位で10秒走り、急に止まる）を、ばねのように追う追いかけ方
（強さ10）で、止まり具合1.0（既定）・0.7・0.5（主な比べ）・0.3・0.2 にして、1秒60コマで追う。
行き過ぎ＝止まったあと、カメラが印より先（走っていた向き）へ出た最大の横の距離。
行き来の回数＝止まったあと、印との横の差（0.01単位を超えるもの）の符号が入れかわった回数。
戻るまで＝止まったコマから、横の差が0.1単位以下に入ってその後出ないコマまでの秒。
確かめ：1秒30コマ、走る速さ4（歩く速さで止まる）、10通りの記録の中の走る→止まる30回の平均。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_run_stop, run, events, field_check, FIELD_EXPECTED, NEAR, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2739
T_STOP = 10.0
OMEGA = 10.0
ZETAS = [1.0, 0.7, 0.5, 0.3, 0.2]
SIGN_EPS = 0.01
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場（乱数 seed 2733）"


def spring(z, om=OMEGA):
    return {"kind": "spring", "omega": om, "zeta": z}


def after_stop(S, t_stop, row=0, direction=1.0, t_end=None):
    """止まったあとの横の差 e（印−カメラ、走っていた向きを＋）から、行き過ぎ・行き来の回数・戻るまでの秒・止まったコマの差"""
    T = S["T"][row]
    e = (S["P"][row, :, 0] - S["C"][row, :, 0]) * direction
    k0 = int(np.searchsorted(T, t_stop - 1e-9))
    kend = len(T) if t_end is None else int(np.searchsorted(T, t_end - 1e-9))
    ea = e[k0:kend]
    over = max(0.0, float(-ea.min()))
    sig = np.sign(np.where(np.abs(ea) > SIGN_EPS, ea, 0)); nz = sig[sig != 0]
    cross = int((np.diff(nz) != 0).sum())
    far = np.nonzero(np.abs(ea) > NEAR)[0]
    kk = (far[-1] + 1) if len(far) else 0
    settle = math.nan if k0 + kk >= kend else float(T[k0 + kk] - T[k0])
    return {"over": over, "cross": cross, "settle_sec": settle, "lag_at_stop": float(ea[0])}


def run_lag(S, t_from=5.0, t_to=T_STOP, row=0):
    """走っている間の横の遅れ（t_from〜t_to 秒のコマの平均）"""
    T = S["T"][row]; m = (T >= t_from) & (T < t_to - 1e-9)
    return float((S["P"][row, m, 0] - S["C"][row, m, 0]).mean())


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows, curves = [], []
    for z in ZETAS:
        for case, rec, mode in (("main", rec_run_stop(), "60"), ("fps30", rec_run_stop(), "30"), ("speed4", rec_run_stop(v=4.0), "60")):
            S = run(rec, mode, spring(z))
            r = after_stop(S, T_STOP)
            r.update({"damping": z, "case": case, "run_lag_5_10s": run_lag(S)})
            rows.append(r)
            if case == "main":
                T = S["T"][0]; m = (T >= T_STOP - 1e-9) & (T <= T_STOP + 2.0 + 1e-9)
                for t, e in zip(T[m], S["P"][0, m, 0] - S["C"][0, m, 0]):
                    curves.append({"damping": z, "t_after_stop": round(float(t - T_STOP), 6), "diff_x": float(e)})
    out["by_damping"] = rows
    mz = {r["damping"]: r for r in rows if r["case"] == "main"}
    out["main"] = {"damping1.0": mz[1.0], "damping0.5": mz[0.5],
                   "run_lag_drop_pct_1_to_05": (1 - mz[0.5]["run_lag_5_10s"] / mz[1.0]["run_lag_5_10s"]) * 100}

    # ---- 10通りの記録の中の走る→止まる ----
    recs = make_records()
    rec_rows = []
    for z in ZETAS:
        S = run(recs, "60", spring(z))
        for i, r in enumerate(recs):
            for te in events(r, "stop"):
                j = int(np.searchsorted(r["t0"], te - 1e-9))
                d = float(np.sign(r["vx"][j - 1]))
                a = after_stop(S, te, row=i, direction=d, t_end=r["t1"][j])
                a.update({"damping": z, "rec": i + 1, "t_stop": float(te), "stop_len_sec": float(r["t1"][j] - te)})
                rec_rows.append(a)
    rec_sum = []
    for z in ZETAS:
        rr = [r for r in rec_rows if r["damping"] == z]
        st = np.array([r["settle_sec"] for r in rr], float)
        rec_sum.append({"damping": z, "n": len(rr), "over_mean": float(np.mean([r["over"] for r in rr])),
                        "over_max": float(np.max([r["over"] for r in rr])),
                        "cross_mean": float(np.mean([r["cross"] for r in rr])),
                        "lag_at_stop_mean": float(np.mean([r["lag_at_stop"] for r in rr])),
                        "settle_mean_sec": float(np.nanmean(st)), "n_not_settled": int(np.isnan(st).sum())})
    out["records_stops"] = rec_sum

    # ---- 書き出し ----
    def wcsv(path, rows_):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader(); w.writerows(rows_)

    wcsv(RES / "by_damping.csv", rows)
    wcsv(RES / "records_stops_by_damping.csv", rec_sum)
    wcsv(RES / "records_stops_each.csv", rec_rows)
    wcsv(DATA / "diff_after_stop.csv", curves)

    cols = {1.0: INK, 0.7: GREEN, 0.5: BLUE, 0.3: ORANGE, 0.2: GRAY}
    # ---- 図1：止まったあとの横の差 ----
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for z in ZETAS:
        xs = [c["t_after_stop"] for c in curves if c["damping"] == z]; ys = [c["diff_x"] for c in curves if c["damping"] == z]
        ax.plot(xs, ys, color=cols[z], lw=2.2 if z == 0.5 else 1.3,
                label=f"止まり具合{z}（行き過ぎ{mz[z]['over']:.4f}・行き来{mz[z]['cross']}回）")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axhspan(-NEAR, NEAR, color=LIGHT, alpha=0.5, lw=0)
    ax.text(2.0, NEAR + 0.03, "±0.1単位", ha="right", fontsize=9, color=INK)
    ax.set_xlim(0, 2.0)
    ax.set_xlabel("止まってからの秒"); ax.set_ylabel("印−カメラ（横、単位）\n負はカメラが印より先へ出た")
    ax.set_title("ばねのように追う追いかけ方（強さ10）：止まったあとの横の差")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, f"a{NO}_diff_after_stop.png", SRC)

    # ---- 図2：走る間の遅れと行き過ぎ ----
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9))
    xl = [str(z) for z in ZETAS]
    v1 = [mz[z]["run_lag_5_10s"] for z in ZETAS]; v2 = [mz[z]["over"] for z in ZETAS]
    axs[0].bar(xl, v1, color=[cols[z] for z in ZETAS])
    axs[1].bar(xl, v2, color=[cols[z] for z in ZETAS])
    for i, (a_, b_) in enumerate(zip(v1, v2)):
        axs[0].text(i, a_ + 0.03, f"{a_:.4f}", ha="center", fontsize=8.5)
        axs[1].text(i, b_ + 0.015, f"{b_:.4f}", ha="center", fontsize=8.5)
    axs[0].set_title("走っている間の遅れ（5〜10秒の平均）", fontsize=11)
    axs[1].set_title("止まったあとの行き過ぎ（最大）", fontsize=11)
    axs[0].set_ylim(0, 1.8); axs[1].set_ylim(0, 0.65)
    for a in axs:
        a.set_xlabel("止まり具合"); a.set_ylabel("単位")
    fig.suptitle("止まり具合を弱くすると、走る間は近く、止まると行き過ぎる（1秒60コマ・走る8）", fontsize=12)
    fig.tight_layout()
    save(fig, f"a{NO}_tradeoff.png", SRC)

    # ---- 図3：置き方を変えた確かめ（行き過ぎ） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    cases = [("main", "1秒60コマ・走る8（主な比べ）", BLUE), ("fps30", "1秒30コマ", ORANGE), ("speed4", "速さ4で止まる", GREEN),
             ("records", "10通りの記録の30回の平均", GRAY)]
    w = 0.2
    for k, (cs, lb, c) in enumerate(cases):
        if cs == "records":
            vals = [next(r for r in rec_sum if r["damping"] == z)["over_mean"] for z in ZETAS]
        else:
            vals = [next(r for r in rows if r["damping"] == z and r["case"] == cs)["over"] for z in ZETAS]
        ax.bar(np.arange(len(ZETAS)) + (k - 1.5) * w, vals, width=w, color=c, label=lb)
    ax.set_xticks(np.arange(len(ZETAS))); ax.set_xticklabels([f"止まり具合{z}" for z in ZETAS])
    ax.set_ylabel("行き過ぎ（単位）"); ax.set_title("置き方を変えても、弱くするほど行き過ぎる")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, f"a{NO}_overshoot_variants.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
