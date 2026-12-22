"""2756 終わる時刻を「回の数×25分」で見込むのと「試合の数×25分÷台の数」で見込むのとで、64人・台8つの大会の本当の終わる時刻にどちらが何分近いのか？（大会の進行表）

企画163の共通の場（場の種2745、1,000大会、回ごとにそろえる）。見込み①＝回の数×25分、見込み②＝試合の数×25分÷台の数（どちらも作りどおり）。
本当＝終わる時刻の1,000大会の平均。人数32・64・128・256 と台4・8・16・32 の16通りで、どちらが近いかの表を作る。
どちらの見込みも本当より短いとき、近い方は「見込みの大きい方」で、差は2つの見込みの差に等しい（式）。
確かめ：大会1つずつで近い方、64人で台9〜12、空いた台から始める進め方、波の数×25分、場の作り直し（seed 2756×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, waves, ko_structure, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2756
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場の乱数 seed 2745、1,000大会"
R = lambda x, nd=4: round_half_up(x, nd)
PLAYERS, BOARDS_ = (32, 64, 128, 256), (4, 8, 16, 32)
J = {"round": "回ごとにそろえる", "free": "空いた台から始める"}


def est(n, b):
    return int(np.log2(n)) * 25.0, (n - 1) * 25.0 / b


def row(n, b, f, mode="round"):
    e1, e2 = est(n, b)
    t = f.mean()
    g1, g2 = abs(t - e1), abs(t - e2)
    return {"players": n, "boards": b, "mode": J[mode], "rounds": int(np.log2(n)), "games": n - 1, "true": R(t),
            "est1_rounds": R(e1), "est2_work": R(e2), "gap1": R(t - e1), "gap2": R(t - e2),
            "nearer": "①" if g1 < g2 else "②", "nearer_by": R(abs(g1 - g2)), "est_diff": R(abs(e1 - e2)),
            "games_per_board": R((n - 1) / b), "tours_nearer2": int((np.abs(f - e2) < np.abs(f - e1)).sum()),
            "tours_shorter_than_larger_est": int((f < max(e1, e2)).sum()), "waves_x25": waves(n, b) * 25, "gap_waves": R(t - waves(n, b) * 25)}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def run_fast(D, boards=8, mode="round", turnover=0.0, n_players=64):
    """common.run_ko（回ごとにそろえる・空いた台から始める、休み0）と同じ決まりを、全部の大会をまとめて計算する書き方。
    いちばん早く空く台（同じなら番号の小さい方）に、始められる時刻のいちばん早い試合（同じなら試合の番号の小さい方）を載せる。"""
    st = ko_structure(n_players); M = st["M"]; D = np.asarray(D)[:, :M]
    T = len(D); t = np.arange(T)
    S, E, B = np.zeros((T, M)), np.zeros((T, M)), np.zeros((T, M), dtype=np.int64)
    free = np.zeros((T, boards))
    if mode == "round":
        barrier = np.zeros(T)
        for ids in st["rounds"]:
            for m in ids:
                b = free.argmin(1)
                S[:, m] = np.maximum(free[t, b], barrier) + turnover; E[:, m] = S[:, m] + D[:, m]
                B[:, m] = b; free[t, b] = E[:, m]
            barrier = E[:, ids].max(1)
        return {"start": S, "end": E, "board": B, "st": st, "sched": None}
    feed = st["feed"]
    ready = np.full((T, M), np.inf); ready[:, st["rounds"][0]] = 0.0
    nxt = np.full(M, M - 1)
    for m in range(M):
        if feed[m][0] >= 0: nxt[feed[m]] = m
    left = np.full((T, M), 2)                      # まだ載っていない前の試合の数
    for _ in range(M):
        b = free.argmin(1); m = ready.argmin(1)
        s = np.maximum(free[t, b], ready[t, m]) + turnover; e = s + D[t, m]
        S[t, m] = s; E[t, m] = e; B[t, m] = b; free[t, b] = e; ready[t, m] = np.inf
        k = m < M - 1; tk, p = t[k], nxt[m[k]]
        left[tk, p] -= 1
        z = left[tk, p] == 0; tz, pz = tk[z], p[z]
        ready[tz, pz] = np.maximum(E[tz, feed[pz, 0]], E[tz, feed[pz, 1]])
    return {"start": S, "end": E, "board": B, "st": st, "sched": None}


def fast_check(D, cases):
    """run_fast と common.run_ko の始まり・終わりの差の最大と、載せた台が全部同じか"""
    out = []
    for n, b, mode, c, k in cases:
        a, r = run_fast(D[:k], b, mode, c, n), run_ko(D[:k], boards=b, mode=mode, turnover=c, n_players=n)
        out.append({"players": n, "boards": b, "mode": mode, "turnover": c, "tours": k, "same_board": bool((a["board"] == r["board"]).all()),
                    "max_abs_diff": float(max(np.abs(a["start"] - r["start"]).max(), np.abs(a["end"] - r["end"]).max()))})
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    D = durations(make_field())
    out["fast_check"] = fast_check(D, [(64, 8, "round", 0, 1000), (64, 16, "free", 0, 300), (32, 4, "round", 0, 200), (128, 16, "round", 0, 50), (256, 32, "round", 0, 20)])
    assert all(c["same_board"] and c["max_abs_diff"] < 1e-9 for c in out["fast_check"])
    grid = []
    for n in PLAYERS:
        for b in BOARDS_:
            f = finish(run_fast(D, b, n_players=n))
            if (n, b) == (64, 8): f0 = f
            grid.append(row(n, b, f))
        print("players", n, round(time.time() - t0, 1), flush=True)
    m = next(g for g in grid if g["players"] == 64 and g["boards"] == 8)
    out["main"] = {**m, "true_q10": R(q_inv(f0, .1)), "true_q90": R(q_inv(f0, .9)), "true_min": R(f0.min()),
                   "est1_pct_of_true": R(100 * m["est1_rounds"] / f0.mean()), "est2_pct_of_true": R(100 * m["est2_work"] / f0.mean())}
    out["grid"] = grid
    out["grid_check"] = {"nearer2_cells": sum(g["nearer"] == "②" for g in grid), "cells": len(grid),
                         "nearer_is_larger_estimate_all": all((g["nearer"] == "②") == (g["est2_work"] > g["est1_rounds"]) for g in grid),
                         "both_shorter_all": all(g["gap1"] > 0 and g["gap2"] > 0 for g in grid),
                         "min_gap_of_nearer": min(min(g["gap1"], g["gap2"]) for g in grid)}
    out["border"] = [{"players": n, "games_div_rounds": R((n - 1) / np.log2(n)),
                      "max_boards_nearer2": int(np.ceil((n - 1) / np.log2(n)) - 1)} for n in PLAYERS]
    near = [row(64, b, finish(run_fast(D, b))) for b in (9, 10, 11, 12)]
    free = [row(64, b, finish(run_fast(D, boards=b, mode="free")), "free") for b in BOARDS_]
    reb = []
    for s in range(1, 6):
        G = durations(make_field(seed=NO * 100 + s))
        for b in (8, 16):
            reb.append({"seed": NO * 100 + s, **row(64, b, finish(run_fast(G, b)))})
    out["near_border_64"] = near; out["free"] = free; out["rebuild"] = reb
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "grid.csv", grid); write_csv(RES / "robust.csv", [{"seed": 2745, **r} for r in near + free] + reb)
    write_csv(DATA / "finish_per_tour.csv", [{"tour": t + 1, "finish": R(x)} for t, x in enumerate(f0)])
    figs(out, f0)
    print(json.dumps(out["main"], ensure_ascii=False)); print(out["fast_check"], out["grid_check"], out["border"])
    for g in grid + near + free + reb: print(g)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def figs(out, f0):
    m, grid = out["main"], out["grid"]
    # 図1：64人・台8つの2つの見込みと本当
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    v = [m["est1_rounds"], m["est2_work"], m["true"]]
    ax.barh([2, 1, 0], v, color=[LIGHT, ORANGE, BLUE], height=.6)
    for y, x, s in zip([2, 1, 0], v, [f"150分（{m['gap1']:.1f}分短い）", f"196.875分（{m['gap2']:.1f}分短い）", f"{v[2]:.1f}分"]):
        ax.text(x + 4, y, s, va="center", fontsize=10)
    ax.set_yticks([2, 1, 0], ["見込み① 回の数6×25分", "見込み② 試合63×25分÷台8", "本当（1,000大会の平均）"])
    ax.set_xlim(0, 370); ax.set_xlabel("終わる時刻（分）"); ax.set_title("64人・台8つでは②が近い。ただし、どちらも100分以上短い")
    save(fig, f"a{NO}_two_estimates.png", SRC, y=-0.04)
    # 図2：入れかわりの表
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for g in grid:
        i, j = PLAYERS.index(g["players"]), BOARDS_.index(g["boards"])
        two = g["nearer"] == "②"
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#f7c9b5" if two else LIGHT, ec="white", lw=3))
        ax.text(j, i - .2, f"{g['nearer']}が近い", ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(j, i + .16, f"①{g['gap1']:.1f}分・②{g['gap2']:.1f}分 短い", ha="center", va="center", fontsize=7.8)
    ax.add_patch(plt.Rectangle((.5, .5), 1, 1, fc="none", ec=INK, lw=2, zorder=5))
    ax.set_xlim(-.5, 3.5); ax.set_ylim(3.5, -.5)
    ax.set_xticks(range(4), [f"台{b}" for b in BOARDS_]); ax.set_yticks(range(4), [f"{n}人" for n in PLAYERS])
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("どちらの見込みが近いかは、人数と台の数で入れかわる", pad=12)
    save(fig, f"a{NO}_switch_table.png", SRC + "。①＝回の数×25分、②＝試合の数×25分÷台の数。太い枠は64人・台8つ")
    # 図3：64人で台の数を変える
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    g = sorted([x for x in grid if x["players"] == 64] + out["near_border_64"], key=lambda x: x["boards"])
    x = [d["boards"] for d in g]
    ax.plot(x, [d["true"] for d in g], "o-", color=BLUE, label="本当（1,000大会の平均）")
    xx = np.linspace(4, 32, 200)
    ax.plot(xx, 63 * 25 / xx, color=ORANGE, label="見込み② 試合63×25分÷台の数")
    ax.axhline(150, color=GRAY, label="見込み① 回の数6×25分＝150分")
    ax.axvline(10.5, color=INK, ls="--", lw=1); ax.text(10.9, 440, "台10.5で入れかわる（63÷6、式）", fontsize=9)
    ax.set_xticks([4, 8, 10, 12, 16, 32]); ax.set_ylim(0, 500); ax.set_xlabel("台の数"); ax.set_ylabel("終わる時刻（分）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, .88)); ax.set_title("64人の大会：台10までは②、台11からは①が近い")
    save(fig, f"a{NO}_by_boards.png", SRC)


if __name__ == "__main__":
    main()
