"""1784 描く時間を同じ2ms縮めても、軽い所と重い所で、コマ数の上がり方はどれだけ違って見えるのか？（画面のコマ数）

企画82の共通の場（場の種1773）の1,000回の乱数（z・u・s）を使う。待たずに出す設定。
区間1（中央値10ms）だけを8ms に縮めた置き方と、区間6（18ms）だけを16ms に縮めた置き方を、
共通の場（縮めない）と比べ、その区間のコマ数と60秒の平均のコマ数の増え方を数える。
この場面は場面の乱数を使わない（場面の種1784は使わない）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, frames_nowait, low1_fps, field_check, q_inv, FIELD_EXPECTED, MEDIANS, LOG_SD, HEAVY_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場、乱数 seed 1773）"
BASE = MEDIANS


def with_cut(sec, cut, base=BASE):
    m = list(base); m[sec] = m[sec] - cut
    return tuple(m)


def measure(z, u, s, medians, sec):
    st, en, d, sc, idx = frames_nowait(z, u, s, medians=medians)
    m = sc == sec
    return {"sec_frames": int(m.sum()), "fps": len(d) / 60, "low1": float(low1_fps(d)),
            "sec_draw_mean_ms": float(d[m].mean() / 1000), "draw_mean_ms_by_frame": float(d.mean() / 1000)}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def expected_draw_ms(med, sd=LOG_SD, hp=HEAVY_P):
    """1コマを描く時間の期待値（式）：中央値×exp(sd²/2)＋0.005×80"""
    return med * math.exp(sd * sd / 2) + hp * 80.0


_BASE_CACHE = {}


def compare(field, sec, cut):
    """区間 sec（0始まり）を cut ms 縮めたときの、1回ごとの差"""
    if sec not in _BASE_CACHE:
        _BASE_CACHE[sec] = [measure(z, u, s, BASE, sec) for z, u, s in field]
    rows = []
    for (z, u, s), a in zip(field, _BASE_CACHE[sec]):
        b = measure(z, u, s, with_cut(sec, cut), sec)
        rows.append((a, b))
    d_sec = [b["sec_frames"] - a["sec_frames"] for a, b in rows]
    d_fps = [b["fps"] - a["fps"] for a, b in rows]
    d_low = [b["low1"] - a["low1"] for a, b in rows]
    d_ms = [a["sec_draw_mean_ms"] - b["sec_draw_mean_ms"] for a, b in rows]
    r_sec = [100 * (b["sec_frames"] / a["sec_frames"] - 1) for a, b in rows]
    r_fps = [100 * (b["fps"] / a["fps"] - 1) for a, b in rows]
    base_m, new_m = BASE[sec], BASE[sec] - cut
    e0, e1 = expected_draw_ms(base_m), expected_draw_ms(new_m)
    return {
        "section": sec + 1, "median_from_ms": base_m, "median_to_ms": new_m, "cut_ms": cut,
        "base_sec_frames": summ([a["sec_frames"] for a, b in rows]), "new_sec_frames": summ([b["sec_frames"] for a, b in rows]),
        "gain_sec_frames": summ(d_sec), "gain_sec_frames_pct": summ(r_sec),
        "gain_sec_fps_per_s": float(np.mean(d_sec) / 10),
        "base_fps": summ([a["fps"] for a, b in rows]), "gain_fps": summ(d_fps), "gain_fps_pct": summ(r_fps),
        "gain_low1": summ(d_low), "drop_sec_draw_mean_ms": summ(d_ms),
        "formula_draw_ms_from": e0, "formula_draw_ms_to": e1, "formula_drop_ms": e0 - e1,
        "formula_sec_frames_from": 10_000 / e0, "formula_sec_frames_to": 10_000 / e1,
        "formula_gain_sec_frames": 10_000 / e1 - 10_000 / e0,
        "formula_gain_fps": (10_000 / e1 - 10_000 / e0) / 60,
    }, d_sec, d_fps


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())

    s1, d1_sec, d1_fps = compare(field, 0, 2.0)
    s6, d6_sec, d6_fps = compare(field, 5, 2.0)
    d1_fps, d6_fps = np.array(d1_fps), np.array(d6_fps)
    out["main"] = {"cut_section1": s1, "cut_section6": s6,
                   "ratio_gain_fps_mean_1_over_6": float(d1_fps.mean() / d6_fps.mean()),
                   "runs_section1_gain_larger_pct": float(100 * np.mean(d1_fps > d6_fps)),
                   "ratio_gain_fps_formula": s1["formula_gain_fps"] / s6["formula_gain_fps"]}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：縮める幅（1・2・3ms）、同じ割合（2割）で縮める ----
    rob = []
    for cut1, cut6, name in [(1.0, 1.0, "どちらも1ms"), (2.0, 2.0, "どちらも2ms（主な比べ）"), (3.0, 3.0, "どちらも3ms"),
                             (2.0, 3.6, "どちらも2割（10→8ms、18→14.4ms）")]:
        if name.endswith("（主な比べ）"):
            a, b = s1, s6
        else:
            a = compare(field, 0, cut1)[0]; b = compare(field, 5, cut6)[0]
        rob.append({"variant": name, "cut1_ms": cut1, "cut6_ms": cut6,
                    "gain_sec_frames_1": a["gain_sec_frames"]["mean"], "gain_sec_frames_6": b["gain_sec_frames"]["mean"],
                    "gain_sec_frames_pct_1": a["gain_sec_frames_pct"]["mean"], "gain_sec_frames_pct_6": b["gain_sec_frames_pct"]["mean"],
                    "gain_fps_1": a["gain_fps"]["mean"], "gain_fps_6": b["gain_fps"]["mean"],
                    "gain_fps_ratio": a["gain_fps"]["mean"] / b["gain_fps"]["mean"],
                    "gain_low1_1": a["gain_low1"]["mean"], "gain_low1_6": b["gain_low1"]["mean"]})
        print(name, round(time.time() - t0, 1))
    # 区間2〜5も2ms縮めた場合（区間ごとの並び）
    by_sec = []
    for k in range(6):
        a = s1 if k == 0 else (s6 if k == 5 else compare(field, k, 2.0)[0])
        by_sec.append({"section": k + 1, "median_from_ms": BASE[k], "gain_sec_frames": a["gain_sec_frames"]["mean"],
                       "gain_sec_frames_pct": a["gain_sec_frames_pct"]["mean"], "gain_fps": a["gain_fps"]["mean"],
                       "drop_sec_draw_mean_ms": a["drop_sec_draw_mean_ms"]["mean"], "formula_gain_sec_frames": a["formula_gain_sec_frames"],
                       "sim_minus_formula": a["gain_sec_frames"]["mean"] - a["formula_gain_sec_frames"],
                       "base_sec_frames_per_s": a["base_sec_frames"]["mean"] / 10})
        print("sec", k + 1, round(time.time() - t0, 1))
    out["robust"] = rob
    out["by_section_cut2"] = by_sec

    # ---- 書き出し ----
    with open(RES / "a1784_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(name, rows):
        with open(RES / name, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv("robust.csv", rob)
    wcsv("by_section_cut2.csv", by_sec)
    with open(DATA / "runs_gain.csv", "w", encoding="utf-8") as f:
        f.write("run,gain_sec1_frames,gain_fps_cut1,gain_sec6_frames,gain_fps_cut6\n")
        for r in range(len(d1_sec)):
            f.write(f"{r + 1},{d1_sec[r]},{d1_fps[r]:.6f},{d6_sec[r]},{d6_fps[r]:.6f}\n")

    # ---- 図1：ms で見るか、コマ数で見るか ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["区間1を縮める\n（10→8ms）", "区間6を縮める\n（18→16ms）"]
    v1 = [s1["drop_sec_draw_mean_ms"]["mean"], s6["drop_sec_draw_mean_ms"]["mean"]]
    v2 = [s1["gain_fps"]["mean"], s6["gain_fps"]["mean"]]
    for ax, v, yl, tt, fmt in [(axes[0], v1, "その区間の描く時間の平均の減り（ms）", "描く時間で見ると同じ", "{:.3f}ms"),
                               (axes[1], v2, "60秒の平均のコマ数の増え（コマ/秒）", "コマ数で見ると大きく違う", "+{:.3f}")]:
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("同じ2ms の短縮（1,000回の平均）", y=1.02)
    save(fig, "a1784_ms_vs_fps.png", SRC + "。待たずに出す設定")

    # ---- 図2：1回ごとの増え ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, max(d1_fps.max(), d6_fps.max()) + 0.25, 0.1)
    ax.hist(d6_fps, bins=bins, color=ORANGE, alpha=0.85, label="区間6（18→16ms）")
    ax.hist(d1_fps, bins=bins, color=BLUE, alpha=0.85, label="区間1（10→8ms）")
    ax.set_xlim(0, None)
    ax.set_xlabel("60秒の平均のコマ数の増え（コマ/秒）"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1回ごとに見ても、区間1を縮めたほうがいつも多く増える")
    save(fig, "a1784_gain_per_run.png", SRC)

    # ---- 図3：区間ごとに2ms 縮めたときの、区間のコマ数の増え ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(6)
    g = [b["gain_sec_frames"] for b in by_sec]
    fm = [b["formula_gain_sec_frames"] for b in by_sec]
    ax.bar(x, g, color=[BLUE] + [LIGHT] * 4 + [ORANGE], width=0.6, label="シミュレーション（1,000回の平均）")
    ax.plot(x, fm, "o", color=INK, ms=5, label="式：10秒÷描く時間の期待値の差")
    for xi, vv in zip(x, g):
        ax.text(xi, vv + 4, f"+{vv:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"区間{k + 1}\n{BASE[k]:g}→{BASE[k] - 2:g}ms" for k in range(6)], fontsize=9)
    ax.set_ylabel("その区間（10秒）のコマ数の増え"); ax.set_ylim(0, max(g) * 1.18)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("同じ2ms でも、軽い区間ほどコマが多く増える")
    save(fig, "a1784_by_section.png", SRC + "。1つの区間だけを縮め、ほかの区間はそのまま")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
