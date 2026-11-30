"""1783 「60を守れた割合」を秒の数で数えるか、コマの数で数えるかで、2つの設定の良し悪しは入れかわるのか？（画面のコマ数）

企画82の共通の場（場の種1773）の1,000回の乱数（z・u・s）を使う。待たずに出す設定。
設定P＝共通の場の6区間（中央値10・11・12・13・14・18ms）、設定Q＝60秒とも中央値15ms（引っかかりあり）。
①秒で数える：60の窓（描き終わりの時刻で入れる）のうちコマ数が60以上の窓の割合
②コマで数える：描く時間が16,667µs 以下のコマの割合
この場面は場面の乱数を使わない（場面の種1783は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, frames_nowait, low1_fps, field_check, q_inv, FIELD_EXPECTED, MEDIANS, T_US,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場、乱数 seed 1773）"
LIM_US = 16_667            # 「60を守れた」コマ：描く時間が16,667µs 以下
P_MED = MEDIANS
Q_MED = (15.0,) * 6


def measure(z, u, s, medians, log_sd=0.15, heavy_p=0.005):
    st, en, d, sec, idx = frames_nowait(z, u, s, medians=medians, log_sd=log_sd, heavy_p=heavy_p)
    w = np.minimum(en // 1_000_000, 59)                    # 窓は始まりを含み終わりを含まない。ちょうど60秒は最後の窓
    cnt = np.bincount(w, minlength=60)
    ok = d <= LIM_US
    sec_ok = cnt >= 60
    heavy = u[idx] < heavy_p
    touched = np.zeros(60, dtype=bool)               # 重い処理のコマが描かれていた時間にかかる窓
    for a0, b0 in zip(st[heavy], en[heavy]):
        touched[min(a0 // 1_000_000, 59):min(b0 // 1_000_000, 59) + 1] = True
    n_fail = int((~sec_ok).sum()); n_fail_heavy = int((~sec_ok & touched).sum())
    # 区間ごと（区間は描き始めの時刻、窓は10秒ずつ：窓0〜9が区間1…）
    by_sec = []
    for k in range(6):
        m = sec == k
        by_sec.append((float(100 * sec_ok[10 * k:10 * k + 10].mean()), float(100 * ok[m].mean()), int(m.sum())))
    return {"sec_pct": float(100 * sec_ok.mean()), "frame_pct": float(100 * ok.mean()),
            "time_pct": float(100 * d[ok].sum() / d.sum()), "fps": len(d) / 60, "low1": float(low1_fps(d)),
            "n_frames": int(len(d)), "min_window": int(cnt.min()), "n_fail_sec": n_fail, "n_fail_sec_heavy": n_fail_heavy}, by_sec


def summarize(vals):
    x = np.asarray(vals, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def run_setting(field, medians, log_sd=0.15, heavy_p=0.005):
    rows, secs = [], []
    for z, u, s in field:
        m, b = measure(z, u, s, medians, log_sd, heavy_p)
        rows.append(m); secs.append(b)
    return rows, secs


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())

    P, Psec = run_setting(field, P_MED)
    Q, Qsec = run_setting(field, Q_MED)
    print("P/Q", round(time.time() - t0, 1))
    keys = ["sec_pct", "frame_pct", "time_pct", "fps", "low1", "min_window"]
    out["P"] = {k: summarize([r[k] for r in P]) for k in keys}
    out["Q"] = {k: summarize([r[k] for r in Q]) for k in keys}
    ps, qs = np.array([r["sec_pct"] for r in P]), np.array([r["sec_pct"] for r in Q])
    pf, qf = np.array([r["frame_pct"] for r in P]), np.array([r["frame_pct"] for r in Q])
    pt, qt = np.array([r["time_pct"] for r in P]), np.array([r["time_pct"] for r in Q])
    out["compare"] = {
        "runs_Q_better_by_sec_pct": float(100 * np.mean(qs > ps)), "runs_P_better_by_sec_pct": float(100 * np.mean(ps > qs)),
        "runs_sec_tie_pct": float(100 * np.mean(ps == qs)),
        "runs_P_better_by_frame_pct": float(100 * np.mean(pf > qf)), "runs_Q_better_by_frame_pct": float(100 * np.mean(qf > pf)),
        "runs_swapped_pct": float(100 * np.mean((qs > ps) & (pf > qf))),
        "runs_P_better_by_time_pct": float(100 * np.mean(pt > qt)),
        "gap_sec_Q_minus_P_mean": float((qs - ps).mean()), "gap_frame_P_minus_Q_mean": float((pf - qf).mean()),
        "runs_P_better_by_fps_pct": float(100 * np.mean(np.array([r["fps"] for r in P]) > np.array([r["fps"] for r in Q]))),
        "Q_frame_over_16667_pct_mean": float(100 - qf.mean()),
        "Q_fail_sec_with_heavy_pct": float(100 * sum(r["n_fail_sec_heavy"] for r in Q) / sum(r["n_fail_sec"] for r in Q)),
        "P_fail_sec_with_heavy_pct": float(100 * sum(r["n_fail_sec_heavy"] for r in P) / sum(r["n_fail_sec"] for r in P)),
        "runs_P_better_by_low1_pct": float(100 * np.mean(np.array([r["low1"] for r in P]) > np.array([r["low1"] for r in Q]))),
    }
    # 設定P の区間ごと
    arr = np.array(Psec)   # 回×区間×(秒の割合, コマの割合, コマ数)
    out["P_by_section"] = [{"section": k + 1, "median_ms": P_MED[k], "sec_pct_mean": float(arr[:, k, 0].mean()),
                            "frame_pct_mean": float(arr[:, k, 1].mean()), "frames_mean": float(arr[:, k, 2].mean()), "frames_per_s_mean": float(arr[:, k, 2].mean() / 10),
                            "frame_share_of_all_pct": float(100 * (arr[:, k, 2] / arr[:, :, 2].sum(axis=1)).mean())}
                           for k in range(6)]
    # 場面の目安（場の乱数の最初の100回）
    out["guide_check_first100"] = {"P_sec": float(ps[:100].mean()), "P_frame": float(pf[:100].mean()),
                                   "Q_sec": float(qs[:100].mean()), "Q_frame": float(qf[:100].mean())}

    # ---- 確かめ：Q の中央値・ばらつき・重い処理を動かす ----
    rob = []
    def add(name, med_q, sd, hp, Prows=None):
        Pr = Prows if Prows is not None else run_setting(field, P_MED, sd, hp)[0]
        Qr = run_setting(field, (med_q,) * 6, sd, hp)[0]
        a = lambda R, k: np.array([r[k] for r in R])
        rob.append({"variant": name, "Q_median_ms": med_q, "log_sd": sd, "heavy_p": hp,
                    "P_sec": float(a(Pr, "sec_pct").mean()), "P_frame": float(a(Pr, "frame_pct").mean()),
                    "Q_sec": float(a(Qr, "sec_pct").mean()), "Q_frame": float(a(Qr, "frame_pct").mean()),
                    "swapped_runs_pct": float(100 * np.mean((a(Qr, "sec_pct") > a(Pr, "sec_pct")) & (a(Pr, "frame_pct") > a(Qr, "frame_pct"))))})
        print(name, med_q, round(time.time() - t0, 1))
    for mq in (13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 16.5):
        add("Q の中央値を動かす", mq, 0.15, 0.005, P)
    for sd in (0.10, 0.20):
        add("ばらつき（両方）", 15.0, sd, 0.005)
    add("重い処理なし（両方）", 15.0, 0.15, 0.0)
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a1783_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "P_by_section.csv", "w", encoding="utf-8") as f:
        ks = list(out["P_by_section"][0].keys()); f.write(",".join(ks) + "\n")
        for x in out["P_by_section"]:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "runs_P_Q.csv", "w", encoding="utf-8") as f:
        f.write("run,P_sec_pct,P_frame_pct,P_time_pct,P_fps,P_low1,Q_sec_pct,Q_frame_pct,Q_time_pct,Q_fps,Q_low1\n")
        for r in range(len(P)):
            a, b = P[r], Q[r]
            f.write(f"{r + 1},{a['sec_pct']:.6f},{a['frame_pct']:.6f},{a['time_pct']:.6f},{a['fps']:.6f},{a['low1']:.6f},"
                    f"{b['sec_pct']:.6f},{b['frame_pct']:.6f},{b['time_pct']:.6f},{b['fps']:.6f},{b['low1']:.6f}\n")

    # ---- 図1：2つの物差しで P と Q ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    labs = ["①秒で数える\n（コマ数60以上の1秒の割合）", "②コマで数える\n（16.667ms 以下のコマの割合）", "（参考）時間で重みをつけた\nコマの割合"]
    pv = [out["P"]["sec_pct"]["mean"], out["P"]["frame_pct"]["mean"], out["P"]["time_pct"]["mean"]]
    qv = [out["Q"]["sec_pct"]["mean"], out["Q"]["frame_pct"]["mean"], out["Q"]["time_pct"]["mean"]]
    x = np.arange(3)
    ax.bar(x - 0.2, pv, width=0.4, color=BLUE, label="設定P（6区間：10〜18ms）")
    ax.bar(x + 0.2, qv, width=0.4, color=ORANGE, label="設定Q（60秒とも15ms）")
    for xi, a, b in zip(x, pv, qv):
        ax.text(xi - 0.2, a + 1, f"{a:.2f}%", ha="center", fontsize=8.5)
        ax.text(xi + 0.2, b + 1, f"{b:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 112); ax.set_ylabel("「60を守れた」割合（%）、1,000回の平均")
    ax.legend(loc="upper center", ncol=2, fontsize=9, frameon=False)
    ax.set_title("秒で数えると Q、コマで数えると P が上になる")
    save(fig, "a1783_two_measures.png", SRC + "。待たずに出す設定、どちらも引っかかりあり")

    # ---- 図2：1回ごとの差 ----
    fig, ax = plt.subplots(figsize=(7, 5))
    rng_j = np.linspace(-0.4, 0.4, 7)
    dy = qs - ps
    jit = (np.arange(len(dy)) % 7)
    ax.scatter(pf - qf, dy + rng_j[jit], s=8, color=BLUE, alpha=0.5, lw=0)
    ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("②コマで数えた割合の差：P − Q（ポイント）")
    ax.set_ylabel("①秒で数えた割合の差：Q − P（ポイント）")
    ax.set_xlim(min(0, (pf - qf).min()) - 1, (pf - qf).max() + 1)
    ax.set_ylim(min(-1, dy.min()) - 1, dy.max() + 2)
    ax.set_title(f"1,000回のうち {out['compare']['runs_swapped_pct']:.1f}% で入れかわる（右上）")
    save(fig, "a1783_per_run.png", SRC + "。秒の割合は1.67ポイント刻みなので、上下に少しずらして描いた")

    # ---- 図3：Q の中央値を動かす ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    rq = [r for r in rob if r["variant"] == "Q の中央値を動かす"]
    mx = [r["Q_median_ms"] for r in rq]
    ax.plot(mx, [r["Q_sec"] for r in rq], marker="o", color=ORANGE, label="設定Q ①秒で数える")
    ax.plot(mx, [r["Q_frame"] for r in rq], marker="s", color=ORANGE, ls="--", label="設定Q ②コマで数える")
    ax.axhline(rq[0]["P_sec"], color=BLUE, lw=1.2, label=f"設定P ①秒（{rq[0]['P_sec']:.2f}%）")
    ax.axhline(rq[0]["P_frame"], color=BLUE, lw=1.2, ls="--", label=f"設定P ②コマ（{rq[0]['P_frame']:.2f}%）")
    ax.set_ylim(0, 105); ax.set_xlabel("設定Q の中央値（ms）"); ax.set_ylabel("「60を守れた」割合（%）、1,000回の平均")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    ax.set_title("入れかわるのは Q の中央値が14〜15ms のあたり")
    save(fig, "a1783_q_median_sweep.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
