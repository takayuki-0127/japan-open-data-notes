"""2685 5,000人のうち3割が預け、返す窓口が4つのとき、終わってから受け取りの列が消えるまで何分かかるのか？（荷物の預かり）

企画158の共通の場（場の種2685）の100日をそのまま使い、受け取りの列が消えるまで（返すときに待った人のうち、
最後に受け取り終わる人の時刻−終わり）を日ごとに数える。比べる式：人数×返す1件の平均÷窓口の数（日ごと）。
確かめ：場の作り直し（seed 268501〜268505）、返す手の時間8秒を6・10秒、歩く速さ1.0・1.5m/秒。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, END_S, COUNTERS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2685
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場（来る人5,000・預ける3割・窓口4つ・100日、乱数 seed 2685）"


def run(seed=C.FIELD_SEED, **kw):
    rows = []
    for k, D in enumerate(iter_field(seed=seed)):
        B = build_day(D, **kw)
        svc = float(B["ret_svc"].mean())
        rows.append({"day": k + 1, "n_dep": int(B["n"]), "clear_min": B["clear_s"] / 60, "ret_svc_mean_s": svc,
                     "formula_min": B["n"] * svc / COUNTERS / 60,
                     "last_arrival_min": float(B["t_out"].max() - END_S) / 60,
                     "ret_wait_mean_min": float(B["ret_wait"].mean()) / 60,
                     "ret_line_max": int(B["ret_line_max"]),
                     "waited_share": float((B["ret_wait"] > 0).mean())})
        if k == 0:
            day1 = B
    return rows, day1


def summ(rows):
    c = np.array([r["clear_min"] for r in rows])
    f = np.array([r["formula_min"] for r in rows])
    return {"clear_mean_min": float(c.mean()), "clear_q10_min": float(q_inv(c, 0.1)), "clear_q50_min": float(q_inv(c, 0.5)),
            "clear_q90_min": float(q_inv(c, 0.9)), "clear_min_min": float(c.min()), "clear_max_min": float(c.max()),
            "formula_mean_min": float(f.mean()), "sim_minus_formula_mean_min": float((c - f).mean()),
            "sim_minus_formula_absmax_min": float(np.abs(c - f).max()),
            "ret_svc_mean_s": float(np.mean([r["ret_svc_mean_s"] for r in rows])),
            "n_dep_mean": float(np.mean([r["n_dep"] for r in rows])),
            "last_arrival_mean_min": float(np.mean([r["last_arrival_min"] for r in rows])),
            "ret_wait_mean_min": float(np.mean([r["ret_wait_mean_min"] for r in rows])),
            "ret_line_max_mean": float(np.mean([r["ret_line_max"] for r in rows])),
            "waited_share_mean": float(np.mean([r["waited_share"] for r in rows]))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows, day1 = run()
    out["main"] = summ(rows)

    # ---- 確かめ ----
    robust = [{"variant": "共通の場", **summ(rows)}]
    for kk in range(1, 6):
        robust.append({"variant": f"場の作り直し seed {NO * 100 + kk}", **summ(run(seed=NO * 100 + kk)[0])})
    for rb in (6.0, 10.0):
        C.RET_BASE = rb
        robust.append({"variant": f"返す手の時間 {rb:g}秒", **summ(run()[0])})
    C.RET_BASE = 8.0
    for wv in (1.0, 1.5):
        C.WALK_MPS = wv
        robust.append({"variant": f"歩く速さ {wv:g}m/秒", **summ(run()[0])})
    C.WALK_MPS = 1.25
    out["robust"] = robust

    # ---- 1日目の受け取りの列の長さの動き（終わってから1分ごと） ----
    r = np.argsort(day1["t_out"], kind="stable")
    arr = day1["t_out"][r]; st = np.sort(day1["ret_start"])
    grid = END_S + 60.0 * np.arange(0, 131)
    line = np.searchsorted(arr, grid, side="right") - np.searchsorted(st, grid, side="right")
    arrived = np.searchsorted(arr, grid, side="right")
    done = np.searchsorted(np.sort(day1["ret_end"]), grid, side="right")
    curve = [{"min_after_end": int(m), "arrived": int(a), "in_line": int(l), "done": int(d)}
             for m, a, l, d in zip(range(131), arrived, line, done)]
    out["day1_curve_note"] = "1日目。終わってから m 分の時点で、受け取りに来た人・列にいる人・受け取り終わった人の数"
    out["day1"] = {"n_dep": int(day1["n"]), "clear_min": day1["clear_s"] / 60,
                   "last_arrival_min": float(day1["t_out"].max() - END_S) / 60,
                   "line_at_30min": int(line[30]), "done_at_30min": int(done[30])}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "days_clear.csv", rows)
    wcsv(DATA / "day1_curve.csv", curve)

    # ---- 図1：1日目の受け取りの動き ----
    mm = np.arange(131)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(mm, arrived, color=GRAY, lw=1.6, label="受け取りに来た人（累計）")
    ax.plot(mm, done, color=GREEN, lw=1.6, label="受け取り終わった人（累計）")
    ax.plot(mm, line, color=BLUE, lw=2.2, label="列にいる人")
    ax.axvline(30, color=INK, lw=0.8, ls=":")
    ax.text(30.8, day1["n"] * 0.04, "終わってから30分\n（来るのはここまで）", fontsize=8.5, color=INK)
    cm = day1["clear_s"] / 60
    ax.axvline(cm, color=ORANGE, lw=1.2, ls="--")
    ax.text(cm - 1, day1["n"] * 0.88, f"列が消える\n{cm:.1f}分", fontsize=9, color=ORANGE, ha="right")
    ax.set_xlim(0, 130); ax.set_ylim(0, day1["n"] * 1.05)
    ax.set_xlabel("終わってからの時間（分）"); ax.set_ylabel("人数")
    ax.set_title(f"1日目（預けた{day1['n']:,}人・返す窓口4つ）の受け取りの列")
    ax.legend(loc="center right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_day1_line.png", SRC)

    # ---- 図2：日ごとの列が消えるまでと式の目安 ----
    c = np.array([r["clear_min"] for r in rows]); fm = np.array([r["formula_min"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.scatter(fm, c, s=16, color=BLUE, alpha=0.8)
    lo, hi = min(c.min(), fm.min()) - 2, max(c.max(), fm.max()) + 2
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--")
    ax.text(hi - 0.5, lo + 2.0, "破線：式の目安と同じ値\n（点は線より上＝式より長い）", color=GRAY, fontsize=8.5, ha="right")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("式の目安：人数×返す1件の平均÷4（分）"); ax.set_ylabel("列が消えるまで（分）")
    ax.set_title(f"100日：平均{c.mean():.3f}分、式の目安{fm.mean():.3f}分")
    save(fig, f"a{NO}_formula_days.png", SRC + "。点は1日")

    # ---- 図3：確かめ ----
    names = ["共通の場"] + [f"作り直し{kk}" for kk in range(1, 6)] + ["手の時間\n6秒", "手の時間\n10秒", "歩く速さ\n1.0m/秒", "歩く速さ\n1.5m/秒"]
    vals = [x["clear_mean_min"] for x in robust]
    cols = [BLUE] + [GRAY] * 5 + [LIGHT] * 2 + [GREEN] * 2
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    xx = np.arange(len(vals))
    ax.bar(xx, vals, color=cols, width=0.62)
    for xi, vv in zip(xx, vals):
        ax.text(xi, vv + 1.5, f"{vv:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.2)
    ax.set_ylim(0, max(vals) * 1.15); ax.set_ylabel("列が消えるまでの平均（分、100日）")
    ax.set_title("場を作り直しても124〜125分、手の時間と歩く速さでは113〜138分に動く")
    save(fig, f"a{NO}_robust.png", SRC + f"。作り直しは場を seed {NO}01〜{NO}05 で作り直したもの")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
