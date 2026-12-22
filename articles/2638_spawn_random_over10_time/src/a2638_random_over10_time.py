"""2638 出る間隔を一定の2秒からでたらめ（平均2秒）にすると、倒すのに平均1.5秒の人でも、
同時にいる数が10体を超える時間は10分のうち何秒になるのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回の乱数をそのまま使う（場面で新しく乱数を引かない）。
遊ぶ人A（倒す時間の平均1.5秒）・上限20。一定2秒とでたらめ（平均2秒）の出方で、
同時にいる数が10体を超える（11体以上いる）秒を回ごとに数える。
置き方を変える確かめで乱数の基を作り直すときだけ make_field(seed=263800＋k)（k＝1〜5）を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, count_stats, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2638
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（10,000回、乱数 seed 2637）"
LINES = (5, 10, 15)


def dist(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "share_pos_pct": float(100 * (x > 0).mean()), "share_zero_pct": float(100 * (x == 0).mean()), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "q99": float(q_inv(x, 0.99)), "max": float(x.max())}


def one(A, S, cap=20):
    r = run_drop(A, S, cap=cap)
    st = count_stats(r["A"], r["D"], above=LINES, minutes=False)
    o = {"mean_count": float(st["mean"].mean()), "max_count": float(st["max"].mean()),
         "max_count_q90": float(q_inv(st["max"], 0.9)), "blocked": float(r["blocked"].mean()),
         "spawned": float(r["spawned"].mean()), "killed": float(st["killed"].mean())}
    for th in LINES:
        o[f"above{th}"] = dist(st["above"][th])
    return o, st


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    C = spawn_const(F); R = spawn_random(F)

    m = {}
    keep = {}
    for p in ("A", "B"):
        for nm, A in (("const", C), ("random", R)):
            o, st = one(A, kill_sym(F, PLAYERS[p]))
            m[f"{p}_{nm}"] = o
            keep[(p, nm)] = st
            print(p, nm, round(time.time() - t0, 1))
    m["A_ratio_mean_count_random_over_const"] = m["A_random"]["mean_count"] / m["A_const"]["mean_count"]
    out["main"] = m

    # ---- 確かめ：上限30、乱数の基を作り直す（263800＋1〜5） ----
    rob = []
    for p in ("A", "B"):
        rob.append({"variant": "共通の場（seed 2637・上限20）", "player": p, "seed": 2637, "cap": 20,
                    **{k: m[f"{p}_random"][f"above{th}"][k2] for th in LINES for k, k2 in
                       ((f"above{th}_mean_sec", "mean"), (f"above{th}_share_pct", "share_pos_pct"))},
                    "max_count": m[f"{p}_random"]["max_count"], "mean_count": m[f"{p}_random"]["mean_count"],
                    "blocked": m[f"{p}_random"]["blocked"]})
    for p in ("A", "B"):
        o, _ = one(R, kill_sym(F, PLAYERS[p]), cap=30)
        rob.append({"variant": "上限30", "player": p, "seed": 2637, "cap": 30,
                    **{k: o[f"above{th}"][k2] for th in LINES for k, k2 in
                       ((f"above{th}_mean_sec", "mean"), (f"above{th}_share_pct", "share_pos_pct"))},
                    "max_count": o["max_count"], "mean_count": o["mean_count"], "blocked": o["blocked"]})
        print("cap30", p, round(time.time() - t0, 1))
    del F, C
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        o, _ = one(spawn_random(Fk), kill_sym(Fk, PLAYERS["A"]))
        rob.append({"variant": f"乱数の基を作り直す（seed {NO * 100 + k}）", "player": "A", "seed": NO * 100 + k, "cap": 20,
                    **{kk: o[f"above{th}"][k2] for th in LINES for kk, k2 in
                       ((f"above{th}_mean_sec", "mean"), (f"above{th}_share_pct", "share_pos_pct"))},
                    "max_count": o["max_count"], "mean_count": o["mean_count"], "blocked": o["blocked"]})
        del Fk
        print("seed", k, round(time.time() - t0, 1))
    re = [x["above10_mean_sec"] for x in rob if x["variant"].startswith("乱数の基")]
    rs = [x["above10_share_pct"] for x in rob if x["variant"].startswith("乱数の基")]
    out["robust"] = rob
    out["reseed_A_above10"] = {"mean_min": min(re), "mean_max": max(re), "share_min": min(rs), "share_max": max(rs)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    sA, sB, sAc = keep[("A", "random")], keep[("B", "random")], keep[("A", "const")]
    with open(DATA / "plays_above10.csv", "w", encoding="utf-8") as f:
        f.write("play,A_const_above10_sec,A_random_above10_sec,A_random_max_count,B_random_above10_sec,B_random_max_count\n")
        for i in range(len(sA["mean"])):
            f.write(f"{i + 1},{sAc['above'][10][i]:.6f},{sA['above'][10][i]:.6f},{sA['max'][i]},"
                    f"{sB['above'][10][i]:.6f},{sB['max'][i]}\n")

    # ---- 図1：一定2秒とでたらめ（A） ----
    a0, a1 = m["A_const"]["above10"], m["A_random"]["above10"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["一定2秒", "でたらめ\n（平均2秒）"]
    for ax, v, yl, fmt, tt in [(axes[0], [a0["mean"], a1["mean"]], "10体を超えていた秒の平均（秒）", "{:.3f}秒", "10分のうち10体を超えていた秒"),
                               (axes[1], [a0["share_pos_pct"], a1["share_pos_pct"]], "0秒より長い回の割合（%）", "{:.2f}%", "1秒でも超えた回")]:
        ax.bar([0, 1], v, color=[GRAY, ORANGE], width=0.55)
        top = max(v) * 1.25
        for i, vv in enumerate(v):
            ax.text(i, vv + top * 0.02, fmt.format(vv), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_ylim(0, top); ax.set_ylabel(yl, fontsize=9.5)
        ax.set_title(tt, fontsize=11.5)
    fig.suptitle("遊ぶ人A（倒す時間の平均1.5秒）・上限20（10,000回）", y=1.02)
    save(fig, f"a{NO}_const_vs_random.png", SRC)

    # ---- 図2：でたらめの出方での、10体を超えていた秒の分かれ方（A） ----
    x = sA["above"][10]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    h0 = (x == 0).sum()
    hp, _ = np.histogram(x[x > 0], bins=np.arange(0, 125, 5))
    over = (x >= 120).sum()
    ax.bar([-4], [h0], width=4, color=GRAY)
    ax.bar(np.arange(0, 120, 5) + 2.5, hp, width=4.6, color=ORANGE)
    ax.bar([124.5], [over], width=4, color=ORANGE, alpha=0.5)
    ax.set_yscale("log")
    ax.set_xticks([-4, 0, 20, 40, 60, 80, 100, 120, 124.5]); ax.set_xticklabels(["0秒", "", "20", "40", "60", "80", "100", "", "120\n以上"])
    ax.text(-4, h0 * 1.25, f"{100 * h0 / len(x):.2f}%", ha="center", fontsize=9)
    ax.axvline(a1["mean"], color=INK, lw=1); ax.text(a1["mean"] + 1.5, h0 * 0.35, f"平均{a1['mean']:.3f}秒", fontsize=9)
    ax.set_xlabel("10分のうち10体を超えていた秒（0秒より長い回は5秒ごと）"); ax.set_ylabel("回の数（対数の目盛り）")
    ax.set_title("でたらめの出方・遊ぶ人A：多くの回は0秒、一部の回に長く集まる")
    save(fig, f"a{NO}_above10_hist.png", SRC + "。0秒の回は灰色", y=-0.08)

    # ---- 図3：線を5・10・15体にしたとき（A・B、でたらめ） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.36
    for j, (p, col) in enumerate((("A", ORANGE), ("B", BLUE))):
        v = [m[f"{p}_random"][f"above{th}"]["mean"] for th in LINES]
        xs = np.arange(len(LINES)) + (j - 0.5) * w
        ax.bar(xs, v, width=w, color=col, label=f"遊ぶ人{p}（{PLAYERS[p]}秒）")
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 2, f"{vv:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(LINES))); ax.set_xticklabels([f"{th}体を超える" for th in LINES])
    ax.set_ylabel("超えていた秒の平均（秒）"); ax.set_ylim(0, max(m["B_random"]["above5"]["mean"], 1) * 1.2)
    ax.legend(fontsize=9); ax.set_title("でたらめの出方（平均2秒）・上限20：線ごとの超えていた秒（10,000回の平均）", fontsize=11)
    save(fig, f"a{NO}_by_line.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
