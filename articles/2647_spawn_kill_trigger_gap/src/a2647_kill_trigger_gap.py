"""2647 1体倒すと1秒後に次が出る決まりと時間で出る決まりとで、腕前の違う5人の同時にいる数の差はどれだけ縮むのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回をそのまま使う（場面で新しく乱数を引かない。場面の種2647は使わない）。
  時間で出る決まり：一定2秒・上限20（共通の場の既定、上限に届いている時刻の敵は捨てる）
  倒すと出る決まり：0秒に5体出て、1体倒すたびに1秒後に1体出る（時間では出ない、run_trigger(n0=5, delay=1.0)）
遊ぶ人A〜E（倒す時間の平均1.5・1.8・2.0・2.2・2.5秒）。
「差」＝5人の同時にいる数の平均（時間で平均した数の10,000回の平均）の、いちばん大きい人−いちばん小さい人。
比べる式（倒すと出る決まり）：遊ぶ人がずっと倒し続けると、1秒の待ちに入っている敵の数の平均は「待ち1秒÷倒す時間の平均」
  なので、同時にいる数は はじめの数−待ち÷倒す時間の平均、10分で倒す数は 600÷倒す時間の平均 に近い（式の値）。
確かめ：はじめの数3・10、次が出るまで0.5・2秒、倒した数の差も並べる。
"""
import gc
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, kill_sym, run_drop, run_trigger, count_stats, field_check,
                    q_inv, FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2647）。企画154の共通の場（乱数 seed 2637）"
T = T_PLAY


def mean_count_fast(r):
    """時間で平均した同時にいる数＝（出た敵が0〜600秒の中でいた時間の合計）÷600（count_stats の mean と同じ量）"""
    A, D = r["A"], r["D"]
    valid = (A < T) & (D > A)
    return np.where(valid, np.minimum(D, T) - np.where(valid, A, 0.0), 0.0).sum(1) / T


def killed_of(r):
    return (np.isfinite(r["D"]) & (r["D"] < T)).sum(1)


def spread(d):
    v = list(d.values())
    return float(max(v) - min(v))


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del F["e"], F["place"], F["pos"]   # この記事では出る間隔の基・出る場所・遊ぶ人の場所を使わない（メモリを軽くする）
    gc.collect()
    C = spawn_const(F)

    # ---- 主な比べ ----
    res = {"time": {}, "trigger": {}}
    fast_vs_stats = 0.0
    per_play = {}
    for p, mu in PLAYERS.items():
        S = kill_sym(F, mu)
        for mode in ("time", "trigger"):
            r = run_drop(C, S) if mode == "time" else run_trigger(S, n0=5, delay=1.0)
            st = count_stats(r["A"], r["D"], minutes=False)
            fm = mean_count_fast(r)
            fast_vs_stats = max(fast_vs_stats, float(np.abs(fm - st["mean"]).max()))
            k = st["killed"]
            res[mode][p] = {"mean": float(st["mean"].mean()), "mean_q10": float(q_inv(st["mean"], 0.1)),
                            "mean_q90": float(q_inv(st["mean"], 0.9)), "max_mean": float(st["max"].mean()),
                            "max_max": int(st["max"].max()), "killed": float(k.mean()),
                            "spawned": float(r["spawned"].mean()), "blocked": float(r["blocked"].mean())}
            if mode == "trigger":
                res[mode][p]["formula_mean"] = 5 - 1.0 / mu
                res[mode][p]["formula_killed"] = T / mu
            per_play[(mode, p)] = (st["mean"].copy(), k.copy())
            del r, st
        del S
        gc.collect()
    for mode in ("time", "trigger"):
        res[mode]["spread_mean"] = spread({p: res[mode][p]["mean"] for p in PLAYERS})
        res[mode]["spread_killed"] = spread({p: res[mode][p]["killed"] for p in PLAYERS})
    res["shrink_ratio"] = res["trigger"]["spread_mean"] / res["time"]["spread_mean"]
    res["shrink_pct"] = (1 - res["shrink_ratio"]) * 100
    res["killed_spread_ratio"] = res["trigger"]["spread_killed"] / res["time"]["spread_killed"]
    res["fast_mean_vs_count_stats_maxabs"] = fast_vs_stats
    out["main"] = res

    # ---- 確かめ：はじめの数・次が出るまでの秒 ----
    rob = [{"variant": "時間で出る（一定2秒・上限20）", "n0": "", "delay": "",
            **{f"mean_{p}": res["time"][p]["mean"] for p in PLAYERS}, "spread_mean": res["time"]["spread_mean"],
            **{f"killed_{p}": res["time"][p]["killed"] for p in PLAYERS}, "spread_killed": res["time"]["spread_killed"]},
           {"variant": "倒すと出る（はじめ5体・1秒、主な比べ）", "n0": 5, "delay": 1.0,
            **{f"mean_{p}": res["trigger"][p]["mean"] for p in PLAYERS}, "spread_mean": res["trigger"]["spread_mean"],
            **{f"killed_{p}": res["trigger"][p]["killed"] for p in PLAYERS}, "spread_killed": res["trigger"]["spread_killed"]}]
    for n0, dl in ((3, 1.0), (10, 1.0), (5, 0.5), (5, 2.0)):
        row = {"variant": f"倒すと出る（はじめ{n0}体・{dl:g}秒）", "n0": n0, "delay": dl}
        mm, kk = {}, {}
        for p, mu in PLAYERS.items():
            r = run_trigger(kill_sym(F, mu), n0=n0, delay=dl)
            mm[p] = float(mean_count_fast(r).mean()); kk[p] = float(killed_of(r).mean())
            del r
        gc.collect()
        row.update({f"mean_{p}": mm[p] for p in PLAYERS}); row["spread_mean"] = spread(mm)
        row.update({f"killed_{p}": kk[p] for p in PLAYERS}); row["spread_killed"] = spread(kk)
        rob.append(row)
    for row in rob:
        row["spread_ratio_vs_time"] = row["spread_mean"] / res["time"]["spread_mean"]
    out["robust"] = rob

    with open(RES / "a2647_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "by_player.csv", "w", encoding="utf-8") as f:
        f.write("player,kill_mean_sec,time_mean_count,time_max_mean,time_killed,time_blocked,"
                "trigger_mean_count,trigger_max_mean,trigger_killed,trigger_formula_mean,trigger_formula_killed\n")
        for p, mu in PLAYERS.items():
            a, b = res["time"][p], res["trigger"][p]
            f.write(f"{p},{mu},{a['mean']:.6f},{a['max_mean']:.6f},{a['killed']:.6f},{a['blocked']:.6f},"
                    f"{b['mean']:.6f},{b['max_mean']:.6f},{b['killed']:.6f},{b['formula_mean']:.6f},{b['formula_killed']:.6f}\n")
    with open(DATA / "plays_mean_killed.csv", "w", encoding="utf-8") as f:
        cols = [(m, p) for m in ("time", "trigger") for p in PLAYERS]
        f.write("play," + ",".join(f"{m}_{p}_mean,{m}_{p}_killed" for m, p in cols) + "\n")
        for i in range(F["N"]):
            f.write(f"{i + 1}," + ",".join(f"{per_play[c][0][i]:.6f},{per_play[c][1][i]}" for c in cols) + "\n")

    ps = list(PLAYERS)
    lab = [f"{p}\n（{PLAYERS[p]}秒）" for p in ps]
    ix = np.arange(len(ps)); w = 0.38
    # ---- 図1：同時にいる数の平均 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    tv = [res["time"][p]["mean"] for p in ps]; gv = [res["trigger"][p]["mean"] for p in ps]
    ax.bar(ix - w / 2, tv, w, color=GRAY, label=f"時間で出る（一定2秒・上限20）：差 {res['time']['spread_mean']:.3f}体")
    ax.bar(ix + w / 2, gv, w, color=BLUE, label=f"倒すと1秒後に出る（はじめ5体）：差 {res['trigger']['spread_mean']:.3f}体")
    for k in ix:
        ax.text(k - w / 2, tv[k] + 0.25, f"{tv[k]:.3f}", ha="center", fontsize=8)
        ax.text(k + w / 2, gv[k] + 0.25, f"{gv[k]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(ix); ax.set_xticklabels(lab, fontsize=9)
    ax.set_xlabel("遊ぶ人（倒す時間の平均）"); ax.set_ylabel("同時にいる数の平均（体）")
    ax.set_ylim(0, 21)
    ax.set_title("5人の同時にいる数の平均")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2647_mean_by_player.png", SRC)

    # ---- 図2：10分で倒した数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    tk = [res["time"][p]["killed"] for p in ps]; gk = [res["trigger"][p]["killed"] for p in ps]
    ax.bar(ix - w / 2, tk, w, color=GRAY, label=f"時間で出る：差 {res['time']['spread_killed']:.2f}体")
    ax.bar(ix + w / 2, gk, w, color=BLUE, label=f"倒すと1秒後に出る：差 {res['trigger']['spread_killed']:.2f}体")
    for k in ix:
        ax.text(k - w / 2, tk[k] + 5, f"{tk[k]:.1f}", ha="center", fontsize=8)
        ax.text(k + w / 2, gk[k] + 5, f"{gk[k]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(ix); ax.set_xticklabels(lab, fontsize=9)
    ax.set_xlabel("遊ぶ人（倒す時間の平均）"); ax.set_ylabel("10分で倒した数（体、平均）")
    ax.set_ylim(0, 470)
    ax.set_title("5人の10分で倒した数")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, "a2647_killed_by_player.png", SRC)

    # ---- 図3：置き方ごとの差 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
    vl = [x["variant"].replace("（", "\n（").replace("、主な比べ", "") for x in rob]
    col = [GRAY, BLUE] + [LIGHT] * 4
    for ax, key, unit, ttl in ((axs[0], "spread_mean", "体", "同時にいる数の平均の差"),
                               (axs[1], "spread_killed", "体", "10分で倒した数の差")):
        v = [x[key] for x in rob]
        ax.barh(range(len(v)), v, color=col, height=0.6)
        for k, vv in enumerate(v):
            ax.text(vv + max(v) * 0.01, k, f"{vv:.3f}", va="center", fontsize=8)
        ax.set_yticks(range(len(v))); ax.set_yticklabels(vl, fontsize=8)
        ax.invert_yaxis(); ax.set_xlim(0, max(v) * 1.22)
        ax.set_xlabel(f"いちばん大きい人−いちばん小さい人（{unit}）"); ax.set_title(ttl, fontsize=11)
    axs[1].set_yticklabels([])
    fig.suptitle("5人の差（置き方ごと）", fontsize=13)
    fig.tight_layout()
    save(fig, "a2647_spread_variants.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
