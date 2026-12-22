"""2737 詰める割合をコマの時間に合わせて直すと、1秒30コマと60コマの遅れの差は何%に縮むのか？（カメラの遅れ）

企画162の共通の場（場の種2733）。まっすぐ走る印（1秒8単位）を、毎コマ10%を詰める追いかけ方で追う。
直さない置き方（30コマでも毎コマ10%）と、割合をコマの時間に合わせて直す置き方
（a(dt)＝1−0.9^(dt÷(1/60))、30コマでは19%）とで、30コマと60コマの落ち着いた遅れ（5秒以降の平均）の差を比べる。
差＝(60コマの遅れ−30コマの遅れ)÷60コマの遅れ×100（直さないときは (30コマ−60コマ)÷60コマ×100）。
確かめ：歩く印、10通りの記録、揺れるコマの時間（種2737、200回）、1秒15〜240コマ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_records, rec_run, rec_walk, positions, follow, run, lag, field_check, q_inv,
                    FIELD_EXPECTED, RUN, WALK, DT60, DT30, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2737
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画162の共通の場（乱数 seed 2733）"
NOFIX = {"kind": "lerp", "a": 0.1}
FIX = {"kind": "lerp", "a": 0.1, "fix": True}
JREPS = 200
FPS_LIST = [15, 20, 24, 30, 40, 48, 60, 90, 120, 144, 240]


def steady(S, t_from=5.0):
    """落ち着いた遅れ：t_from 秒以降（60秒以内）のコマの遅れの平均"""
    m = (S["T"] >= t_from) & S["mask"]
    return float(lag(S)[m].mean())


def formula_lag(v, dt, fix):
    """落ち着いた遅れの式：(1−a)×速さ×コマの時間÷a（a はそのコマの時間で詰める割合）"""
    a = 1 - 0.9 ** (dt / DT60) if fix else 0.1
    return (1 - a) * v * dt / a


def run_fps(rec, fps, method, sec=20.0):
    """1秒 fps コマの一定のコマの時間で sec 秒だけ追う"""
    K = int(round(sec * fps)) + 1
    T = (np.arange(K) / fps)[None, :]
    P = positions(rec, T[0])[None]
    C = follow(P, T, method)
    return {"P": P, "C": C, "T": T, "mask": np.ones_like(T, bool)}


def gap(l60, l30, fix):
    return (l60 - l30) / l60 * 100 if fix else (l30 - l60) / l60 * 100


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：まっすぐ走る印 ----
    S = {}
    for nm, md in (("nofix", NOFIX), ("fix", FIX)):
        for mode in ("60", "30"):
            S[(nm, mode)] = run(rec_run(), mode, md)
    L = {k: steady(v) for k, v in S.items()}
    a30 = 1 - 0.9 ** 2
    main = {
        "a30_fix": a30,
        "lag60_nofix": L[("nofix", "60")], "lag30_nofix": L[("nofix", "30")],
        "lag60_fix": L[("fix", "60")], "lag30_fix": L[("fix", "30")],
        "gap_pct_nofix": gap(L[("nofix", "60")], L[("nofix", "30")], False),
        "gap_pct_fix": gap(L[("fix", "60")], L[("fix", "30")], True),
        "formula_lag60": formula_lag(RUN, DT60, False), "formula_lag30_nofix": formula_lag(RUN, DT30, False),
        "formula_lag30_fix": formula_lag(RUN, DT30, True),
        "formula_gap_pct_fix": (formula_lag(RUN, DT60, True) - formula_lag(RUN, DT30, True)) / formula_lag(RUN, DT60, True) * 100,
        "limit_lag_dt0": RUN * DT60 / (-np.log(0.9)),
        "lag_sd_after5_fix60": float(lag(S[("fix", "60")])[:, S[("fix", "60")]["T"][0] >= 5].std()),
        "lag_sd_after5_fix30": float(lag(S[("fix", "30")])[:, S[("fix", "30")]["T"][0] >= 5].std()),
    }
    # 遅れの時間（秒）＝遅れ÷速さ
    for k in ("lag60_fix", "lag30_fix", "lag30_nofix", "limit_lag_dt0"):
        main[k.replace("lag", "sec", 1)] = main[k] / RUN
    out["main"] = main

    # ---- 確かめ ----
    robust = []
    # 歩く印
    W = {(nm, mode): steady(run(rec_walk(), mode, md)) for nm, md in (("nofix", NOFIX), ("fix", FIX)) for mode in ("60", "30")}
    robust.append({"case": "walk", "label": "まっすぐ歩く印（1秒4単位）",
                   "lag60_nofix": W[("nofix", "60")], "lag_other_nofix": W[("nofix", "30")], "gap_pct_nofix": gap(W[("nofix", "60")], W[("nofix", "30")], False),
                   "lag60_fix": W[("fix", "60")], "lag_other_fix": W[("fix", "30")], "gap_pct_fix": gap(W[("fix", "60")], W[("fix", "30")], True)})
    robust.insert(0, {"case": "run", "label": "まっすぐ走る印（1秒8単位、主な比べ）",
                      "lag60_nofix": L[("nofix", "60")], "lag_other_nofix": L[("nofix", "30")], "gap_pct_nofix": main["gap_pct_nofix"],
                      "lag60_fix": L[("fix", "60")], "lag_other_fix": L[("fix", "30")], "gap_pct_fix": main["gap_pct_fix"]})
    # 10通りの記録（60秒・全部のコマの遅れの平均）
    recs = make_records()
    R = {(nm, mode): float(lag(run(recs, mode, md)).mean()) for nm, md in (("nofix", NOFIX), ("fix", FIX)) for mode in ("60", "30")}
    robust.append({"case": "records", "label": "10通りの記録（60秒の遅れの平均）",
                   "lag60_nofix": R[("nofix", "60")], "lag_other_nofix": R[("nofix", "30")], "gap_pct_nofix": gap(R[("nofix", "60")], R[("nofix", "30")], False),
                   "lag60_fix": R[("fix", "60")], "lag_other_fix": R[("fix", "30")], "gap_pct_fix": gap(R[("fix", "60")], R[("fix", "30")], True)})
    # 揺れるコマの時間（14〜20ms、種2737、200回）と1秒60コマ一定
    jit = {}
    for nm, md in (("nofix", NOFIX), ("fix", FIX)):
        SJ = run(rec_run(), "jitter", md, reps=JREPS, seed=NO)
        m = (SJ["T"] >= 5) & SJ["mask"]
        Lj = lag(SJ)
        per = np.array([Lj[i][m[i]].mean() for i in range(JREPS)])
        jit[nm] = {"mean": float(Lj[m].mean()), "per_rep_q10": float(q_inv(per, 0.1)), "per_rep_q90": float(q_inv(per, 0.9)),
                   "frame_min": float(Lj[m].min()), "frame_max": float(Lj[m].max())}
    jit["gap_pct_nofix"] = (jit["nofix"]["mean"] - L[("nofix", "60")]) / L[("nofix", "60")] * 100
    jit["gap_pct_fix"] = (L[("fix", "60")] - jit["fix"]["mean"]) / L[("fix", "60")] * 100
    out["jitter"] = jit
    robust.append({"case": "jitter", "label": "揺れるコマの時間14〜20ms（200回）と1秒60コマ",
                   "lag60_nofix": L[("nofix", "60")], "lag_other_nofix": jit["nofix"]["mean"], "gap_pct_nofix": jit["gap_pct_nofix"],
                   "lag60_fix": L[("fix", "60")], "lag_other_fix": jit["fix"]["mean"], "gap_pct_fix": jit["gap_pct_fix"]})
    out["robust"] = robust

    # 1秒15〜240コマ（一定）
    sweep = []
    for fps in FPS_LIST:
        row = {"fps": fps}
        for nm, md in (("nofix", NOFIX), ("fix", FIX)):
            Sf = run_fps(rec_run(), fps, md)
            row[f"lag_{nm}"] = steady(Sf)
            row[f"formula_{nm}"] = formula_lag(RUN, 1 / fps, nm == "fix")
        row["gap_vs60_pct_nofix"] = (row["lag_nofix"] - main["lag60_nofix"]) / main["lag60_nofix"] * 100
        row["gap_vs60_pct_fix"] = (row["lag_fix"] - main["lag60_fix"]) / main["lag60_fix"] * 100
        sweep.append(row)
    out["fps_sweep"] = sweep
    out["fps_sweep_max_abs_sim_minus_formula"] = float(max(abs(r[f"lag_{k}"] - r[f"formula_{k}"]) for r in sweep for k in ("nofix", "fix")))

    # 走り出しから1.5秒の遅れ（図2のもと）
    ts_rows = []
    for (nm, mode), Sx in S.items():
        T = Sx["T"][0]; Lr = lag(Sx)[0]
        for t, l in zip(T[T <= 1.5 + 1e-9], Lr[T <= 1.5 + 1e-9]):
            ts_rows.append({"setting": f"{nm}_{mode}", "t": round(float(t), 6), "lag": float(l)})

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    wcsv(RES / "robust.csv", robust)
    wcsv(RES / "fps_sweep.csv", sweep)
    wcsv(DATA / "lag_first_1_5s.csv", ts_rows)
    wcsv(DATA / "gap_bars.csv", [{"label": r["label"], "gap_pct_nofix": r["gap_pct_nofix"], "gap_pct_fix": r["gap_pct_fix"]} for r in robust])

    # ---- 図1：コマの数と落ち着いた遅れ ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fx = np.array(FPS_LIST)
    ax.plot(fx, [r["lag_nofix"] for r in sweep], "o-", color=ORANGE, label="直さない（毎コマ10%のまま）")
    ax.plot(fx, [r["lag_fix"] for r in sweep], "o-", color=BLUE, label="コマの時間に合わせて直す")
    ax.axhline(main["limit_lag_dt0"], color=GRAY, ls="--", lw=1)
    ax.text(240, main["limit_lag_dt0"] + 0.12, f"コマの時間を限りなく短くしたとき {main['limit_lag_dt0']:.4f}", ha="right", fontsize=9, color=INK)
    ax.annotate(f"{L[('fix', '30')]:.4f}", (30, L[("fix", "30")]), textcoords="offset points", xytext=(4, -16), fontsize=9, color=BLUE)
    ax.annotate(f"{L[('nofix', '30')]:.4f}", (30, L[("nofix", "30")]), textcoords="offset points", xytext=(6, 4), fontsize=9, color=ORANGE)
    ax.annotate(f"{L[('fix', '60')]:.4f}（直す・直さない同じ）", (60, L[("fix", "60")]), xytext=(100, 0.95), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8})
    ax.set_xscale("log"); ax.set_xticks(FPS_LIST); ax.set_xticklabels([str(x) for x in FPS_LIST]); ax.minorticks_off()
    ax.set_ylim(0, 5.3)
    ax.set_xlabel("1秒のコマの数（一定）"); ax.set_ylabel("落ち着いた遅れ（単位、5秒以降の平均）")
    ax.set_title("走る印（1秒8単位）への遅れ：直すとコマの数でほとんど変わらない")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.88))
    save(fig, f"a{NO}_lag_by_fps.png", SRC)

    # ---- 図2：走り出しから1.5秒 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sty = {("nofix", "60"): (GRAY, "-", "60コマ（直す・直さない同じ）"), ("nofix", "30"): (ORANGE, "-", "30コマ・直さない（毎コマ10%）"),
           ("fix", "30"): (BLUE, "-", "30コマ・直す（毎コマ19%）")}
    for k, (c, ls, lb) in sty.items():
        Sx = S[k]; T = Sx["T"][0]; m = T <= 1.5 + 1e-9
        ax.step(T[m], lag(Sx)[0][m], where="post", color=c, ls=ls, label=lb, lw=1.6)
    ax.set_xlim(0, 1.5); ax.set_ylim(0, 2.6)
    ax.set_xlabel("走り出してからの秒"); ax.set_ylabel("遅れ（単位）")
    ax.set_title("走り出しから1.5秒の遅れ（まっすぐ走る印）")
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"a{NO}_lag_first_1_5s.png", SRC)

    # ---- 図3：差の割合（直さない・直す） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labels = ["走る印\n（主な比べ）", "歩く印", "10通りの記録\n（60秒の平均）", "揺れるコマの時間\n14〜20ms と60コマ"]
    y = np.arange(len(robust))
    gn = [r["gap_pct_nofix"] for r in robust]; gf = [r["gap_pct_fix"] for r in robust]
    ax.barh(y - 0.2, gn, height=0.38, color=ORANGE, label="直さない")
    ax.barh(y + 0.2, gf, height=0.38, color=BLUE, label="直す")
    for yy, a_, b_ in zip(y, gn, gf):
        ax.text(a_ + 1.5, yy - 0.2, f"{a_:.4f}%", va="center", fontsize=9)
        ax.text(b_ + 1.5, yy + 0.2, f"{b_:.4f}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlim(0, 118)
    ax.set_xlabel("60コマとの遅れの差（60コマの遅れに対する%）")
    ax.set_title("割合を直すと、差は1割未満に縮む")
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"a{NO}_gap_bars.png", SRC + "。揺れるコマの時間は乱数 seed 2737・200回")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
