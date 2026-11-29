"""1362 直列のラインで、前の台が止まって材料を待った時間を後ろの台の停止に数えると、いちばん効率の低い台はどれに見え、ラインの流れを本当に止めている台と合うのか？（架空のデータ）

作成者が置いた架空の工場の直列のライン（成形機→印刷機→包装機の3台、間に置き場が2つ）。
1分を1刻みとし、どの台も動いていれば1分に1個作る（速さの率と良品の率は100%に置くので、効率は稼働の率と同じ）。
台ごとに自分の停止を置く：動いている1分ごとに確率 f で止まり、止まっている1分ごとに確率 1/m で直る（m は1回の停止の平均の分）。
  1台だけで動かしたときの効率 a＝平均の動く長さ÷（平均の動く長さ＋m）。a は 0.80〜0.97、m は 3〜40分の一様乱数（台ごと）。
置き場の大きさは C 個（基本10個）。前の置き場が空なら材料待ち、後ろの置き場がいっぱいなら置き場待ち。最初の台は材料待ちなし、最後の台は置き場待ちなし。
1本のラインを 8時間×60日＝28,800分 続けて動かす（置き場の中身は日をまたいで持ち越す。始めは半分入っている）。
台ごとの効率の数え方（どれも 作った個数÷分母）：
  (a) 材料待ちを停止に数える：分母＝計画した時間−置き場待ち
  (b) 自分の停止だけ：分母＝計画した時間−材料待ち−置き場待ち
  (c) 待ちを両方とも停止に数える：分母＝計画した時間
ラインの流れを本当に止めている台：その台の止まる確率だけを半分にして流し直し（ほかの台・乱数は同じ）、ラインの作った個数がいちばん増えた台。
確かめ：置き場 1・10・50個 × 止まり方（動いている間だけ止まる／待っている間も止まる）の6通り（各150本）。seed 1362
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1362
SRC = "架空の工場の直列のライン（作成者が置いた停止の起き方からの乱数、seed 1362）"
K = 3
NAMES = ["成形機", "印刷機", "包装機"]
T = 480 * 60
DAY = 480
N_BASE, N_GRID = 400, 150
BASE_C = 10


def r(x, d=4):
    return round(float(x), d)


def make_lines(rng, n):
    a = rng.uniform(0.80, 0.97, (n, K))
    m = rng.uniform(3, 40, (n, K))
    f = (1 - a) / (a * m)  # 動く長さの平均 a*m/(1-a)
    return a, m, f


def simulate(f, rep, cap, time_basis, rng, n_lines, n_var):
    """f, rep: (n_lines*n_var, K)。乱数は n_lines 本ぶんを引き、n_var 回くり返して使う（同じ乱数で比べる）"""
    B = f.shape[0]
    down = np.zeros((B, K), bool)
    buf = np.full((B, K - 1), cap // 2, dtype=np.int64)
    worked = np.zeros((B, K), np.int64)
    downm = np.zeros((B, K), np.int64)
    starved = np.zeros((B, K), np.int64)
    blocked = np.zeros((B, K), np.int64)
    ones = np.ones(B, bool)
    CH = 480
    for t0 in range(0, T, CH):
        U = rng.random((CH, n_lines, K, 2))
        U = np.concatenate([U] * n_var, axis=1)
        for t in range(CH):
            u = U[t]
            up = ~down
            downm += down
            work = np.zeros((B, K), bool)
            for i in range(K - 1, -1, -1):
                has_in = ones if i == 0 else buf[:, i - 1] > 0
                has_sp = ones if i == K - 1 else buf[:, i] < cap
                w = up[:, i] & has_in & has_sp
                if i > 0:
                    buf[:, i - 1] -= w
                if i < K - 1:
                    buf[:, i] += w
                starved[:, i] += up[:, i] & ~has_in
                blocked[:, i] += up[:, i] & has_in & ~has_sp
                work[:, i] = w
            worked += work
            base = up if time_basis else work
            fails = base & (u[..., 0] < f)
            repairs = down & (u[..., 1] < rep)
            down = (down & ~repairs) | fails
    return worked, downm, starved, blocked


def run(rng, n, cap, time_basis):
    a, m, f = make_lines(rng, n)
    fv = np.concatenate([f] + [f * np.where(np.arange(K) == j, 0.5, 1.0) for j in range(K)])
    rv = np.concatenate([1 / m] * (K + 1))
    wk, dn, st, bl = simulate(fv, rv, cap, time_basis, rng, n, K + 1)
    out = wk[:, K - 1].reshape(K + 1, n)  # ラインの作った個数＝最後の台
    gain = (out[1:] - out[0]).T / (T / DAY)  # (n, K) 1日あたりの増え
    w0, d0, s0, b0 = wk[:n], dn[:n], st[:n], bl[:n]
    eff_a = w0 / (T - b0)
    eff_b = w0 / (T - s0 - b0)
    eff_c = w0 / T
    true_b = gain.argmax(axis=1)
    look = {"a": eff_a.argmin(axis=1), "b": eff_b.argmin(axis=1), "c": eff_c.argmin(axis=1),
            "wait": (s0 + b0).argmin(axis=1)}
    return dict(a=a, m=m, f=f, out=out, gain=gain, w=w0, d=d0, s=s0, b=b0,
                eff_a=eff_a, eff_b=eff_b, eff_c=eff_c, true_b=true_b, look=look)


def summarize(R):
    n = len(R["true_b"])
    g = R["gain"]
    best = g.max(axis=1)
    res = {"lines": n,
           "line_out_pct_mean": r(100 * R["out"][0].mean() / T, 2),
           "random_pick_pct": r(100 / K, 2),
           "true_pos_pct": {NAMES[j]: r(100 * np.mean(R["true_b"] == j), 2) for j in range(K)}}
    for key in ["a", "b", "c", "wait"]:
        lk = R["look"][key]
        pick = g[np.arange(n), lk]
        ok = best > 0
        res[f"match_{key}_pct"] = r(100 * np.mean(lk == R["true_b"]), 2)
        res[f"pos_{key}_pct"] = {NAMES[j]: r(100 * np.mean(lk == j), 2) for j in range(K)}
        res[f"gain_share_{key}_pct"] = r(100 * np.sum(pick[ok]) / np.sum(best[ok]), 2)
    # (c) の台どうしの開き
    spread = 100 * (R["eff_c"].max(axis=1) - R["eff_c"].min(axis=1))
    res["c_spread_pts_mean"] = r(spread.mean(), 4)
    res["c_spread_pts_max"] = r(spread.max(), 4)
    res["a_spread_pts_mean"] = r((100 * (R["eff_a"].max(axis=1) - R["eff_a"].min(axis=1))).mean(), 2)
    # 半分にしたときの増えがいちばん大きい台と2番目の差が小さい（1日1個未満）ライン
    gs = np.sort(g, axis=1)
    res["close_top2_pct"] = r(100 * np.mean(gs[:, -1] - gs[:, -2] < 1.0), 2)
    res["best_gain_per_day_mean"] = r(best.mean(), 2)
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    R = run(rng, N_BASE, BASE_C, False)
    base = summarize(R)

    # 1本ごとの値
    rows = []
    for l in range(N_BASE):
        row = {"line": l + 1}
        for j in range(K):
            row[f"own_eff_set_{j+1}"] = r(R["a"][l, j])
            row[f"stop_len_min_{j+1}"] = r(R["m"][l, j], 2)
        for j in range(K):
            row[f"eff_starved_counted_{j+1}"] = r(R["eff_a"][l, j])
            row[f"eff_own_only_{j+1}"] = r(R["eff_b"][l, j])
            row[f"eff_all_waits_{j+1}"] = r(R["eff_c"][l, j])
            row[f"gain_per_day_half_stops_{j+1}"] = r(R["gain"][l, j], 3)
        row["line_out_per_day"] = r(R["out"][0, l] / (T / DAY), 3)
        row["true_bottleneck"] = int(R["true_b"][l] + 1)
        row["lowest_starved_counted"] = int(R["look"]["a"][l] + 1)
        row["lowest_own_only"] = int(R["look"]["b"][l] + 1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(DATA / "lines.csv", index=False)

    # 例のライン：(a) で包装機がいちばん低く、本当は成形機で、増えの差がはっきりしている最初のライン
    gs = np.sort(R["gain"], axis=1)
    cand = [l for l in range(N_BASE) if R["look"]["a"][l] == 2 and R["true_b"][l] == 0
            and gs[l, -1] - gs[l, -2] >= 5]
    ex = cand[0]
    exrows = []
    for j in range(K):
        exrows.append({"machine": NAMES[j], "own_eff_set": r(R["a"][ex, j]), "stop_len_min": r(R["m"][ex, j], 2),
                       "worked_min": int(R["w"][ex, j]), "own_stop_min": int(R["d"][ex, j]),
                       "starved_min": int(R["s"][ex, j]), "blocked_min": int(R["b"][ex, j]),
                       "eff_starved_counted": r(R["eff_a"][ex, j]), "eff_own_only": r(R["eff_b"][ex, j]),
                       "eff_all_waits": r(R["eff_c"][ex, j]), "gain_per_day_half_stops": r(R["gain"][ex, j], 3),
                       "worked_pct": r(100 * R["w"][ex, j] / T, 2), "own_stop_pct": r(100 * R["d"][ex, j] / T, 2),
                       "starved_pct": r(100 * R["s"][ex, j] / T, 2), "blocked_pct": r(100 * R["b"][ex, j] / T, 2)})
    exdf = pd.DataFrame(exrows)
    exdf.to_csv(DATA / "example_line.csv", index=False)
    example = {"line": ex + 1, "machines": exrows,
               "line_out_per_day": r(R["out"][0, ex] / (T / DAY), 3)}

    # 確かめ：6通り
    grid = []
    for cap in [1, 10, 50]:
        for tb in [False, True]:
            G = run(rng, N_GRID, cap, tb)
            s = summarize(G)
            grid.append({"buffer": cap, "stops_while_waiting": int(tb), "lines": N_GRID,
                         "line_out_pct_mean": s["line_out_pct_mean"],
                         "match_starved_counted_pct": s["match_a_pct"], "match_own_only_pct": s["match_b_pct"],
                         "match_all_waits_pct": s["match_c_pct"], "match_least_wait_pct": s["match_wait_pct"],
                         "lowest_starved_counted_is_last_pct": s["pos_a_pct"][NAMES[2]],
                         "true_is_last_pct": s["true_pos_pct"][NAMES[2]],
                         "gain_share_starved_counted_pct": s["gain_share_a_pct"],
                         "gain_share_own_only_pct": s["gain_share_b_pct"],
                         "all_waits_spread_pts_mean": s["c_spread_pts_mean"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gsum = {"match_starved_counted_range": [r(grid.match_starved_counted_pct.min(), 2), r(grid.match_starved_counted_pct.max(), 2)],
            "match_own_only_range": [r(grid.match_own_only_pct.min(), 2), r(grid.match_own_only_pct.max(), 2)],
            "lowest_starved_counted_is_last_range": [r(grid.lowest_starved_counted_is_last_pct.min(), 2), r(grid.lowest_starved_counted_is_last_pct.max(), 2)],
            "gain_share_starved_counted_range": [r(grid.gain_share_starved_counted_pct.min(), 2), r(grid.gain_share_starved_counted_pct.max(), 2)],
            "gain_share_own_only_range": [r(grid.gain_share_own_only_pct.min(), 2), r(grid.gain_share_own_only_pct.max(), 2)]}

    out = {"settings": {"machines": NAMES, "minutes": T, "days": T // DAY, "buffer_base": BASE_C,
                        "own_eff_range": [0.80, 0.97], "stop_len_range_min": [3, 40], "lines_base": N_BASE,
                        "lines_grid": N_GRID, "seed": SEED},
           "base": base, "example_line": example, "grid_summary": gsum}
    with open(RES / "a1362_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    # 図1：例のラインの時間の内訳
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    parts = [("worked_pct", "作っていた", BLUE), ("own_stop_pct", "自分の停止", ORANGE),
             ("starved_pct", "材料待ち", GRAY), ("blocked_pct", "置き場待ち", LIGHT)]
    left = np.zeros(K)
    yy = np.arange(K)[::-1]
    for col, lab, c in parts:
        v = exdf[col].to_numpy()
        ax.barh(yy, v, left=left, color=c, label=lab, height=0.55)
        for y0, l0, v0 in zip(yy, left, v):
            if v0 >= 3:
                ax.text(l0 + v0 / 2, y0, f"{v0:.2f}%", ha="center", va="center", fontsize=8,
                        color="white" if c in (BLUE, ORANGE) else INK)
        left += v
    lab = [f"{NAMES[j]}\n材料待ちを数える {100*exdf.eff_starved_counted[j]:.2f}%\n自分の停止だけ {100*exdf.eff_own_only[j]:.2f}%"
           for j in range(K)]
    ax.set_yticks(yy, lab, fontsize=8)
    ax.set_xlim(0, 100); ax.set_xlabel("計画した時間（28,800分）に対する割合（%）")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title(f"例のライン（{ex+1}本目）：材料待ちを数えると包装機がいちばん低く見える", fontsize=11)
    save(fig, "a1362_example_line.png", SRC + "。置き場10個・8時間×60日。半分にして1日に増えた個数："
         + "・".join(f"{NAMES[j]}{exdf.gain_per_day_half_stops[j]:g}" for j in range(K)), y=-0.16)

    # 図2：読み方ごとの、本当に止めている台と合った割合
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    keys = [("a", "材料待ちを停止に数えて\nいちばん低い台"), ("b", "自分の停止だけで数えて\nいちばん低い台"),
            ("wait", "材料待ち＋置き場待ちが\nいちばん少ない台")]
    vals = [base[f"match_{k}_pct"] for k, _ in keys]
    cols = [ORANGE, BLUE, GREEN]
    ax.bar(range(len(keys)), vals, color=cols, width=0.6)
    for x0, v0 in enumerate(vals):
        ax.text(x0, v0 + 1.5, f"{v0}%", ha="center", fontsize=9)
    ax.axhline(100 / 3, color=INK, lw=0.8, ls="--")
    ax.text(0, 100 / 3 + 1.5, f"でたらめに選ぶと{base['random_pick_pct']}%", fontsize=8, ha="center")
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("本当に止めている台と合ったライン（%）")
    ax.set_title("「いちばん効率の低い台」は、数え方で当たり方が変わる", fontsize=11)
    save(fig, "a1362_match.png", SRC + f"。置き場10個・{N_BASE}本。本当に止めている台＝止まる確率を半分にしてラインがいちばん増えた台", y=-0.05)

    # 図3：確かめ6通り
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    lbl = [f"置き場{int(c)}個\n{'待つ間も止まる' if tb else '動く間だけ止まる'}" for c, tb in zip(grid.buffer, grid.stops_while_waiting)]
    xx = np.arange(len(grid)); w = 0.38
    ax.bar(xx - w / 2, grid.match_starved_counted_pct, w, color=ORANGE, label="材料待ちを停止に数える")
    ax.bar(xx + w / 2, grid.match_own_only_pct, w, color=BLUE, label="自分の停止だけで数える")
    for x0, v1, v2 in zip(xx, grid.match_starved_counted_pct, grid.match_own_only_pct):
        ax.text(x0 - w / 2, v1 + 1.5, f"{v1:g}", ha="center", fontsize=7.5)
        ax.text(x0 + w / 2, v2 + 1.5, f"{v2:g}", ha="center", fontsize=7.5)
    ax.set_xticks(xx, lbl, fontsize=7.5)
    ax.set_ylim(0, 100); ax.set_ylabel("本当に止めている台と合ったライン（%）")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.set_title(f"6通りとも、材料待ちを数えて選んだ台が当たったのは{grid.match_starved_counted_pct.min():g}〜{grid.match_starved_counted_pct.max():g}%", fontsize=11)
    save(fig, "a1362_grid.png", SRC + f"。各{N_GRID}本", y=-0.05)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
