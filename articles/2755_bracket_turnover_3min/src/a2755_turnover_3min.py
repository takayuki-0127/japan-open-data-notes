"""2755 試合ごとに台の片付けと呼び出しで3分かかると、64人・台8つの大会で終わる時刻は何分延び、それは「3分×63試合」の何分の1なのか？（大会の進行表）

企画163の共通の場（場の種2745、64人・台8つ・1,000大会、回ごとにそろえる）。どの試合も、台が空き始められるようになってから
3分後に始める。延び＝3分ありの終わる時刻−3分なしの終わる時刻（大会ごと、同じ乱数）。
比べる式：3×63＝189分、波の数10×3＝30分。
確かめ：片付け1・5・10分、台4・16、空いた台から始める進め方、場の作り直し（seed 2755×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, ko_structure, finish, round_ends, waves, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2755
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場の乱数 seed 2745、1,000大会"
R = lambda x, nd=4: round_half_up(x, nd)
GAMES = 63


def stats(x):
    return {"mean": R(x.mean()), "q10": R(q_inv(x, .1)), "q50": R(q_inv(x, .5)), "q90": R(q_inv(x, .9)), "min": R(x.min()), "max": R(x.max())}


def round_len(r):
    re = round_ends(r)
    return np.diff(np.concatenate([np.zeros((len(re), 1)), re], axis=1), axis=1)


def last_board_games(r, ids):
    """その回でいちばん遅く終わった台が、その回に流した試合の数（大会ごと）"""
    e, b = r["end"][:, ids], r["board"][:, ids]
    last = np.take_along_axis(b, e.argmax(1)[:, None], 1)
    return (b == last).sum(1)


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
    out["fast_check"] = fast_check(D, [(64, 8, "round", 3, 1000), (64, 8, "free", 3, 1000)])
    assert all(c["same_board"] and c["max_abs_diff"] < 1e-9 for c in out["fast_check"])
    r0, r3 = run_fast(D), run_fast(D, turnover=3)
    f0, f3 = finish(r0), finish(r3)
    ext = f3 - f0
    rext = round_len(r3) - round_len(r0)
    ids = r0["st"]["rounds"]
    games = {}
    for q in (0, 1):
        n0, n3 = last_board_games(r0, ids[q]), last_board_games(r3, ids[q])
        games[f"round{q + 1}"] = {"mean_without": R(n0.mean()), "mean_with": R(n3.mean()),
                                  "tours_by_games_with": {str(int(v)): int((n3 == v).sum()) for v in np.unique(n3)}}
    naive, wv = 3 * GAMES, waves() * 3
    out["main"] = {"finish_without": R(f0.mean()), "finish_with": R(f3.mean()), "ext": stats(ext), "naive_3x63": naive, "waves_x3": wv,
                   "ratio_of_naive": R(ext.mean() / naive), "one_over": R(naive / ext.mean()), "one_over_by_waves": R(naive / wv),
                   "ext_minus_waves": R(ext.mean() - wv), "naive_div_boards": R(naive / 8),
                   "ext_by_round": [R(x) for x in rext.mean(0)], "waves_x3_by_round": [12, 6, 3, 3, 3, 3],
                   "round3to6_max_abs_dev_from_3": R(np.abs(rext[:, 2:] - 3).max(), 9),
                   "tours_equal_waves": int((np.abs(ext - wv) <= 1e-9).sum()), "tours_under_waves": int((ext < wv - 1e-9).sum()), "tours_over_waves": int((ext > wv + 1e-9).sum()),
                   "last_board_games": games}
    rob, base = [], {}
    def add(case, mode, boards, c, f_0, f_c):
        e = (f_c - f_0).mean()
        rob.append({"case": case, "mode": mode, "boards": boards, "turnover": c, "ext": R(e), "naive": c * GAMES, "one_over": R(c * GAMES / e),
                    "waves_x_c": waves(64, boards) * c})
    J = {"round": "回ごとにそろえる", "free": "空いた台から始める"}
    for mode in J:
        fb = f0 if mode == "round" else finish(run_fast(D, mode="free"))
        for c in (1, 3, 5, 10):
            fc = f3 if (mode, c) == ("round", 3) else finish(run_fast(D, mode=mode, turnover=c))
            add(f"片付けと呼び出し{c}分", J[mode], 8, c, fb, fc)
    for b in (4, 16):
        add(f"台{b}", J["round"], b, 3, finish(run_fast(D, boards=b)), finish(run_fast(D, boards=b, turnover=3)))
    for s in range(1, 6):
        G = durations(make_field(seed=NO * 100 + s))
        add(f"場の作り直し seed {NO * 100 + s}", J["round"], 8, 3, finish(run_fast(G)), finish(run_fast(G, turnover=3)))
    out["robust"] = rob
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "ext_per_tour.csv", [{"tour": t + 1, "finish_without": R(f0[t]), "finish_with": R(f3[t]), "ext": R(ext[t])} for t in range(len(ext))])
    figs(out, ext)
    print(json.dumps(out["main"], ensure_ascii=False, indent=0)); [print(r) for r in rob]
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def figs(out, ext):
    m = out["main"]
    # 図1：3つの値
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    v = [m["naive_3x63"], m["waves_x3"], m["ext"]["mean"]]
    ax.barh([2, 1, 0], v, color=[GRAY, LIGHT, BLUE], height=.6)
    for y, x, s in zip([2, 1, 0], v, ["189分（式）", "30分（式）", f"{v[2]:.2f}分（1,000大会の平均）"]):
        ax.text(x + 2, y, s, va="center", fontsize=10)
    ax.set_yticks([2, 1, 0], ["3分×63試合", "3分×波の数10", "本当の延び"]); ax.set_xlim(0, 225)
    ax.set_xlabel("終わる時刻の延び（分）"); ax.set_title(f"本当の延びは189分の{m['one_over']:.2f}分の1で、波の数の目安に近い")
    save(fig, f"a{NO}_three_values.png", SRC, y=-0.04)
    # 図2：回ごとの延び
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    i = np.arange(6)
    ax.bar(i - .2, m["waves_x3_by_round"], .38, color=LIGHT, label="3分×その回の波の数（式）")
    ax.bar(i + .2, m["ext_by_round"], .38, color=BLUE, label="本当の延び（1,000大会の平均）")
    for k in i:
        ax.text(k - .2, m["waves_x3_by_round"][k] + .2, f"{m['waves_x3_by_round'][k]}", ha="center", fontsize=9)
        ax.text(k + .2, m["ext_by_round"][k] + .2, f"{m['ext_by_round'][k]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(i, ["1回戦\n32試合", "2回戦\n16試合", "3回戦\n8試合", "4回戦\n4試合", "準決勝\n2試合", "決勝\n1試合"])
    ax.set_ylabel("回の長さの延び（分）"); ax.set_ylim(0, 15); ax.legend(frameon=False, fontsize=9)
    ax.set_title("3回戦から後は1回につきちょうど3分、差が出るのは1・2回戦だけ")
    save(fig, f"a{NO}_by_round.png", SRC)
    # 図3：大会ごとの延び
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.hist(ext, bins=np.arange(np.floor(ext.min()) - .5, np.ceil(ext.max()) + 1, 1), color=BLUE)
    ax.axvline(30, color=INK, ls="--", lw=1)
    ax.text(29.3, ax.get_ylim()[1] * .97, "3分×波の数10＝30分", ha="right", va="top", fontsize=9)
    ax.set_xlabel("終わる時刻の延び（分、大会ごと）"); ax.set_ylabel("大会の数（1,000のうち）"); ax.set_title(f"ちょうど30分延びた大会は{m['tours_equal_waves']}、30分を超えた大会は{m['tours_over_waves']}")
    save(fig, f"a{NO}_ext_hist.png", SRC)


if __name__ == "__main__":
    main()
