"""2641 1分ごとに、はじめの20秒は「1秒に1体」、残りの40秒は「4秒に1体」と入れかえる波のような出方では、
平均の間隔が同じ2秒でも、同時にいる数の最大は一定の出方の何倍になるのか？（敵の出る間隔）

企画154の共通の場（場の種2637、1回600秒・10,000回、上限20、左右対称の山の倒す時間）のまま。
一定2秒と波の出方（1分30体、10分300体）を、遊ぶ人B（倒す時間の平均1.8秒）で比べる。
最大＝回ごとのいちばん多い瞬間の数の10,000回の平均。
確かめ：遊ぶ人A・C、入れかえの長さ（30秒=10+20、120秒=40+80）、上限なし、でたらめの出方。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_wave, spawn_random, kill_sym, run_drop, count_stats, field_check,
                    q_inv, FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2641
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（乱数 seed 2637）"
GRID = np.arange(0, T_PLAY, 0.5)


def count_on_grid(r, grid=GRID):
    """同時にいる数の、時刻 grid での10,000回の平均（同じ時刻なら倒すのが先）"""
    A, D = r["A"], r["D"]
    tot = np.zeros(len(grid))
    for i in range(A.shape[0]):
        a = A[i][np.isfinite(A[i])]
        d = np.sort(D[i][np.isfinite(D[i])])
        tot += np.searchsorted(a, grid, side="right") - np.searchsorted(d, grid, side="right")
    return tot / A.shape[0]


def summ(r, st):
    m = st["max"]
    return {"max_mean": float(m.mean()), "max_q10": float(q_inv(m, 0.1)), "max_q50": float(q_inv(m, 0.5)),
            "max_q90": float(q_inv(m, 0.9)), "max_max": int(m.max()), "max_reach20_share_pct": float((m >= 20).mean() * 100),
            "mean_count": float(st["mean"].mean()), "blocked": float(r["blocked"].mean()),
            "spawned": float(r["spawned"].mean()), "killed": float(st["killed"].mean())}


def run(A, S, cap=20):
    r = run_drop(A, S, cap=cap)
    st = count_stats(r["A"], r["D"], minutes=False)
    return r, st


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    C = spawn_const(F); W = spawn_wave(F)
    out["wave_spawns_per_play"] = int((W[0] < T_PLAY).sum())
    out["const_spawns_per_play"] = int((C[0] < T_PLAY).sum())
    out["orig_30_30_mean_interval_sec"] = 60 / (30 + 30 / 4)
    out["orig_30_30_spawns_per_min"] = 30 + 30 / 4

    # 主：遊ぶ人B、上限20
    S = kill_sym(F, PLAYERS["B"])
    rc, sc = run(C, S); rw, sw = run(W, S)
    main_ = {"player": "B", "kill_mean_sec": PLAYERS["B"], "cap": 20, "const": summ(rc, sc), "wave": summ(rw, sw)}
    main_["ratio_max"] = main_["wave"]["max_mean"] / main_["const"]["max_mean"]
    main_["ratio_mean_count"] = main_["wave"]["mean_count"] / main_["const"]["mean_count"]
    main_["share_wave_max_gt_const_pct"] = float((sw["max"] > sc["max"]).mean() * 100)
    gc = count_on_grid(rc); gw = count_on_grid(rw)
    out["main"] = main_
    hist_rows = []
    for v in range(0, 21):
        hist_rows.append([v, int((sc["max"] == v).sum()), int((sw["max"] == v).sum())])
    del rc, rw

    # 遊ぶ人A・C
    by_player = {"B": {"const_max": main_["const"]["max_mean"], "wave_max": main_["wave"]["max_mean"],
                       "ratio": main_["ratio_max"], "const_mean": main_["const"]["mean_count"],
                       "wave_mean": main_["wave"]["mean_count"], "wave_blocked": main_["wave"]["blocked"],
                       "const_blocked": main_["const"]["blocked"],
                       "diff_max": main_["wave"]["max_mean"] - main_["const"]["max_mean"]}}
    for p in ("A", "C"):
        Sp = kill_sym(F, PLAYERS[p])
        r1, s1 = run(C, Sp); r2, s2 = run(W, Sp)
        by_player[p] = {"const_max": float(s1["max"].mean()), "wave_max": float(s2["max"].mean()),
                        "ratio": float(s2["max"].mean() / s1["max"].mean()), "const_mean": float(s1["mean"].mean()),
                        "wave_mean": float(s2["mean"].mean()), "wave_blocked": float(r2["blocked"].mean()),
                        "const_blocked": float(r1["blocked"].mean()), "diff_max": float(s2["max"].mean() - s1["max"].mean())}
        del r1, r2
    out["by_player"] = by_player

    # 確かめ（遊ぶ人B）
    rob = []
    cmax = main_["const"]["max_mean"]
    rob.append({"case": "波 1分（20秒＋40秒）上限20（主）", "max_mean": main_["wave"]["max_mean"], "ratio_to_const": main_["ratio_max"],
                "mean_count": main_["wave"]["mean_count"], "blocked": main_["wave"]["blocked"], "spawned": main_["wave"]["spawned"]})
    for period, fl in ((30, 10), (120, 40)):
        Wp = spawn_wave(F, fast_len=fl, period=period)
        r, s = run(Wp, S)
        rob.append({"case": f"波 {period}秒（{fl}秒＋{period - fl}秒）上限20", "max_mean": float(s["max"].mean()),
                    "ratio_to_const": float(s["max"].mean() / cmax), "mean_count": float(s["mean"].mean()),
                    "blocked": float(r["blocked"].mean()), "spawned": float(r["spawned"].mean())})
        del r, Wp
    r, s = run(W, S, cap=None)
    rob.append({"case": "波 1分 上限なし", "max_mean": float(s["max"].mean()), "ratio_to_const": float(s["max"].mean() / cmax),
                "mean_count": float(s["mean"].mean()), "blocked": float(r["blocked"].mean()), "spawned": float(r["spawned"].mean()),
                "max_max": int(s["max"].max())})
    del r
    r, s = run(C, S, cap=None)
    rob.append({"case": "一定2秒 上限なし", "max_mean": float(s["max"].mean()), "ratio_to_const": float(s["max"].mean() / cmax),
                "mean_count": float(s["mean"].mean()), "blocked": float(r["blocked"].mean()), "spawned": float(r["spawned"].mean())})
    del r
    R = spawn_random(F)
    r, s = run(R, S)
    rob.append({"case": "でたらめ（平均2秒）上限20", "max_mean": float(s["max"].mean()), "ratio_to_const": float(s["max"].mean() / cmax),
                "mean_count": float(s["mean"].mean()), "blocked": float(r["blocked"].mean()), "spawned": float(r["spawned"].mean())})
    del r
    out["robust"] = rob

    # 書き出し
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["case", "max_mean", "ratio_to_const", "mean_count", "blocked", "spawned"])
        for x in rob:
            w.writerow([x["case"], f"{x['max_mean']:.4f}", f"{x['ratio_to_const']:.4f}", f"{x['mean_count']:.4f}",
                        f"{x['blocked']:.4f}", f"{x['spawned']:.4f}"])
    with open(RES / "by_player.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["player", "kill_mean_sec", "const_max", "wave_max", "ratio", "const_mean", "wave_mean", "wave_blocked"])
        for p in ("A", "B", "C"):
            x = by_player[p]
            w.writerow([p, PLAYERS[p], f"{x['const_max']:.4f}", f"{x['wave_max']:.4f}", f"{x['ratio']:.4f}",
                        f"{x['const_mean']:.4f}", f"{x['wave_mean']:.4f}", f"{x['wave_blocked']:.4f}"])
    with open(DATA / "count_by_time_B.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["sec", "const_mean_count", "wave_mean_count"])
        for t, a, b in zip(GRID, gc, gw):
            w.writerow([f"{t:.1f}", f"{a:.4f}", f"{b:.4f}"])
    with open(DATA / "max_hist_B.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["max_count", "const_plays", "wave_plays"]); w.writerows(hist_rows)

    # 図1：時刻ごとの同時にいる数の平均（0〜180秒）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    m = GRID < 180
    ax.plot(GRID[m], gw[m], color=ORANGE, lw=1.6, label="波の出方（20秒は1秒に1体、40秒は4秒に1体）")
    ax.plot(GRID[m], gc[m], color=BLUE, lw=1.6, label="一定2秒")
    for x0 in (0, 60, 120):
        ax.axvspan(x0, x0 + 20, color=LIGHT, alpha=0.35, lw=0)
    ax.set_xlim(0, 180); ax.set_ylim(0, 13)   # 凡例が山の線に重ならないよう、上をあける
    ax.set_xlabel("遊びの始めからの時刻（秒）"); ax.set_ylabel("同時にいる数（10,000回の平均、体）")
    ax.set_title("遊ぶ人B（倒す時間の平均1.8秒）：はじめの3分の、同時にいる数")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.text(10, ax.get_ylim()[1] * 0.02, "色の帯＝1秒に1体出る20秒", fontsize=8, color=GRAY, ha="left", va="bottom")
    save(fig, f"a{NO}_count_by_time.png", SRC + "。もとの数は data/count_by_time_B.csv（0.5秒ごと）")

    # 図2：回ごとのいちばん多い瞬間の数
    fig, ax = plt.subplots(figsize=(8, 4.2))
    h = np.array(hist_rows)
    ax.bar(h[:, 0] - 0.2, h[:, 1] / 100, width=0.4, color=BLUE, label="一定2秒")
    ax.bar(h[:, 0] + 0.2, h[:, 2] / 100, width=0.4, color=ORANGE, label="波の出方")
    ax.set_xticks(range(0, 21, 2)); ax.set_ylim(0, None)
    ax.set_xlabel("その回の、同時にいる数のいちばん多い瞬間（体）"); ax.set_ylabel("回の割合（%）")
    ax.set_title(f"遊ぶ人B：いちばん多い瞬間の平均 一定{main_['const']['max_mean']:.3f}体、波{main_['wave']['max_mean']:.3f}体")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_max_hist.png", SRC + "。もとの数は data/max_hist_B.csv")

    # 図3：遊ぶ人ごとの何倍か
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ps = ["A", "B", "C"]
    xs = np.arange(3)
    cm = [by_player[p]["const_max"] for p in ps]; wm = [by_player[p]["wave_max"] for p in ps]
    ax.bar(xs - 0.2, cm, width=0.4, color=BLUE, label="一定2秒")
    ax.bar(xs + 0.2, wm, width=0.4, color=ORANGE, label="波の出方")
    for i, p in enumerate(ps):
        ax.text(xs[i] + 0.2, wm[i] + 0.3, f"{by_player[p]['ratio']:.3f}倍", ha="center", fontsize=9, color=INK)
    ax.axhline(20, color=GRAY, lw=1, ls="--"); ax.text(2.45, 20.2, "上限20", fontsize=8, color=GRAY, ha="right", va="bottom")
    ax.set_xticks(xs); ax.set_xticklabels([f"遊ぶ人{p}（{PLAYERS[p]}秒）" for p in ps])
    ax.set_ylim(0, 26); ax.set_ylabel("いちばん多い瞬間の数の平均（体）")
    ax.set_title("遊ぶ人ごとの、いちばん多い瞬間（数字は波÷一定）")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    save(fig, f"a{NO}_by_player.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
