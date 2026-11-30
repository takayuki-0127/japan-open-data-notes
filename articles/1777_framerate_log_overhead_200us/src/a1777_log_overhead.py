"""1777 1コマごとに描く時間を書き出す手間（0.2ms）を入れて測ると、平均のコマ数と下位1%のコマ数は、
それぞれ何%低く出るのか？（画面のコマ数）

企画82の共通の場（場の種1773）の1,000回の乱数（z・u・s）を使い、既定の6区間・待たずに出す設定で、
各コマの描く時間に記録の手間を足す。この場面は場面の乱数を使わない（場面の種1777は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, frames_nowait, low1_fps, field_check, q_inv, FIELD_EXPECTED, MEDIANS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK)

SRC = "出典：作成者が置いた架空のゲームの場面（企画82の共通の場、乱数 seed 1773）"
ADD = [50, 100, 200, 500, 1000]       # 足す手間（µs）。主は200µs


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    fps = {a: [] for a in [0] + ADD}
    low = {a: [] for a in [0] + ADD}
    secn = {a: [] for a in [0] + ADD}
    mean_d_sec0 = []          # 足さないときの区間ごとの描く時間の平均（ms）
    top_mean0 = []            # 足さないときの長い1%の平均（ms）
    same_top = []             # 長い1%に入ったコマ（描いた順の番号）が200µsを足しても同じだった割合
    k_pair, heavy_pair = [], []   # 長い1%のコマの数 ceil(n/100) と、60秒に入った重い処理のコマの数（足さない・200µs）
    for z, u, s in iter_field():
        kh = []
        for a in [0] + ADD:
            st_, en_, d, sec, idx = frames_nowait(z, u, s, add_us=a)
            f, l, sn = len(d) / 60, low1_fps(d), np.bincount(sec, minlength=6)
            if a in (0, 200):
                kh.append((-(-len(d) // 100), int((u[idx] < 0.005).sum())))
            fps[a].append(f); low[a].append(l); secn[a].append(sn)
            if a == 0:
                mean_d_sec0.append([d[sec == k].mean() / 1000 for k in range(6)])
                k = -(-len(d) // 100)
                order = np.argsort(-d, kind="stable")[:k]
                top_mean0.append(d[order].mean() / 1000)
                top0 = set(order.tolist())
            if a == 200:
                k = -(-len(d) // 100)
                order = np.argsort(-d, kind="stable")[:k]
                same_top.append(len(top0 & set(order.tolist())) / k)
        k_pair.append((kh[0][0], kh[1][0])); heavy_pair.append((kh[0][1], kh[1][1]))
    for a in fps:
        fps[a] = np.array(fps[a]); low[a] = np.array(low[a]); secn[a] = np.array(secn[a])
    mean_d_sec0 = np.array(mean_d_sec0); top_mean0 = np.array(top_mean0)

    rows = []
    for a in [0] + ADD:
        d_f = 100 * (1 - fps[a] / fps[0]); d_l = 100 * (1 - low[a] / low[0])
        rows.append({"add_us": a, "fps_mean": float(fps[a].mean()), "low1_mean": float(low[a].mean()),
                     "fps_down_pct_avg_ratio": float(d_f.mean()), "fps_down_pct_of_means": float(100 * (1 - fps[a].mean() / fps[0].mean())),
                     "fps_down_q10": float(q_inv(d_f, 0.1)), "fps_down_q50": float(q_inv(d_f, 0.5)), "fps_down_q90": float(q_inv(d_f, 0.9)),
                     "low1_down_pct_avg_ratio": float(d_l.mean()), "low1_down_pct_of_means": float(100 * (1 - low[a].mean() / low[0].mean())),
                     "low1_down_q10": float(q_inv(d_l, 0.1)), "low1_down_q50": float(q_inv(d_l, 0.5)), "low1_down_q90": float(q_inv(d_l, 0.9)),
                     "low1_down_min": float(d_l.min()), "low1_down_max": float(d_l.max()),
                     "runs_low1_up": int((d_l < 0).sum())})
    out["by_add"] = rows

    # 式どおりの目安：区間ごとに 10秒÷(平均の描く時間＋手間) と見たときの落ち方、長い1%の平均に手間を足したときの落ち方
    est = []
    for a in ADD:
        n0 = (10000 / mean_d_sec0).sum(axis=1)
        n1 = (10000 / (mean_d_sec0 + a / 1000)).sum(axis=1)
        l_est = 100 * (1 - top_mean0 / (top_mean0 + a / 1000))
        est.append({"add_us": a, "fps_down_pct_formula": float((100 * (1 - n1 / n0)).mean()),
                    "low1_down_pct_formula": float(l_est.mean())})
    out["formula"] = est
    out["top1pct_mean_ms_add0"] = float(top_mean0.mean())
    out["top1pct_same_frames_share_pct_add200"] = float(100 * np.mean(same_top))
    out["top1pct_all_same_runs_add200"] = int(np.sum(np.array(same_top) == 1.0))
    k_pair = np.array(k_pair); heavy_pair = np.array(heavy_pair)
    d_l200 = 100 * (1 - low[200] / low[0])
    out["why_low1_moves_add200"] = {
        "runs_k_changed": int((k_pair[:, 0] != k_pair[:, 1]).sum()),
        "runs_heavy_count_changed": int((heavy_pair[:, 0] != heavy_pair[:, 1]).sum()),
        "heavy_mean_add0": float(heavy_pair[:, 0].mean()), "heavy_mean_add200": float(heavy_pair[:, 1].mean()),
        "low1_down_pct_mean_runs_same_k_same_heavy": float(d_l200[(k_pair[:, 0] == k_pair[:, 1]) & (heavy_pair[:, 0] == heavy_pair[:, 1])].mean()),
        "runs_same_k_same_heavy": int(((k_pair[:, 0] == k_pair[:, 1]) & (heavy_pair[:, 0] == heavy_pair[:, 1])).sum()),
        "low1_down_pct_mean_runs_k_changed": float(d_l200[k_pair[:, 0] != k_pair[:, 1]].mean()),
        "low1_down_pct_mean_runs_heavy_changed": float(d_l200[heavy_pair[:, 0] != heavy_pair[:, 1]].mean()),
        "low1_down_pct_q10_runs_same_k_same_heavy": float(q_inv(d_l200[(k_pair[:, 0] == k_pair[:, 1]) & (heavy_pair[:, 0] == heavy_pair[:, 1])], 0.1)),
        "low1_down_pct_q90_runs_same_k_same_heavy": float(q_inv(d_l200[(k_pair[:, 0] == k_pair[:, 1]) & (heavy_pair[:, 0] == heavy_pair[:, 1])], 0.9)),
    }

    out["checks"] = {
        "frames_lost_per_run_mean_add200": float(60 * (fps[0] - fps[200]).mean()),
        "low1_over_fps_down_ratio_max": float(max(x["low1_down_pct_avg_ratio"] / x["fps_down_pct_avg_ratio"] for x in rows[1:])),
    }
    # 区間ごと（200µs）
    secs = []
    for k in range(6):
        n0 = secn[0][:, k]; n2 = secn[200][:, k]
        secs.append({"section": k + 1, "median_ms": MEDIANS[k], "mean_draw_ms_add0": float(mean_d_sec0[:, k].mean()),
                     "frames_add0": float(n0.mean()), "frames_add200": float(n2.mean()),
                     "down_pct_avg_ratio": float((100 * (1 - n2 / n0)).mean()),
                     "down_pct_formula": float((100 * (1 - mean_d_sec0[:, k] / (mean_d_sec0[:, k] + 0.2))).mean())})
    out["by_section_add200"] = secs
    out["checks"]["section1to5_actual_minus_formula_abs_max_pt"] = float(max(abs(x["down_pct_avg_ratio"] - x["down_pct_formula"]) for x in secs[:5]))

    keys = list(rows[0].keys())
    with open(RES / "by_add.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(RES / "by_section_add200.csv", "w", encoding="utf-8") as f:
        ks = list(secs[0].keys())
        f.write(",".join(ks) + "\n")
        for x in secs:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "runs_1000.csv", "w", encoding="utf-8") as f:
        f.write("run," + ",".join(f"fps_add{a},low1_add{a}" for a in [0] + ADD) + "\n")
        for r in range(len(fps[0])):
            f.write(f"{r + 1}," + ",".join(f"{fps[a][r]:.6f},{low[a][r]:.6f}" for a in [0] + ADD) + "\n")
    with open(RES / "a1777_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：200µs で何%低く出たか
    r2 = next(x for x in rows if x["add_us"] == 200)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    v = [r2["fps_down_pct_avg_ratio"], r2["low1_down_pct_avg_ratio"]]
    bars = ax.bar([0, 1], v, 0.55, color=[BLUE, GRAY])
    for b, x in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, x + 0.03, f"{x:.2f}%", ha="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["平均のコマ数", "下位1%のコマ数"])
    ax.set_ylabel("低く出た割合（%、1,000回の平均）"); ax.set_ylim(0, max(v) * 1.3)
    ax.set_title("1コマごとに0.2msの記録の手間を足すと")
    save(fig, "a1777_down_200us.png", SRC)

    # 図2：手間の大きさを変えた確かめ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = [x["add_us"] / 1000 for x in rows[1:]]
    ax.plot(xs, [x["fps_down_pct_avg_ratio"] for x in rows[1:]], "o-", color=BLUE, label="平均のコマ数")
    ax.plot(xs, [x["low1_down_pct_avg_ratio"] for x in rows[1:]], "o-", color=GRAY, label="下位1%のコマ数")
    ax.plot(xs, [x["fps_down_pct_formula"] for x in est], "x:", color=ORANGE, label="区間ごとの平均の描く時間から見た目安（平均のコマ数）")
    ax.set_xlabel("1コマごとに足す記録の手間（ms）"); ax.set_ylabel("低く出た割合（%、1,000回の平均）")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, None); ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("手間の大きさを変えた確かめ")
    save(fig, "a1777_by_add.png", SRC)

    # 図3：1回ごとの下位1%の変わり方（200µs）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(np.floor(d_l200.min()) - 0.5, np.ceil(d_l200.max()) + 1.0, 0.5)
    ax.hist(d_l200, bins=bins, color=GRAY, edgecolor="white", label="下位1%のコマ数（1回ごと）")
    d_f200 = 100 * (1 - fps[200] / fps[0])
    ax.hist(d_f200, bins=bins, color=BLUE, edgecolor="white", alpha=0.8, label="平均のコマ数（1回ごと）")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("0.2msを足して低く出た割合（%、マイナスは高く出た）"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("平均のコマ数の落ち方はそろい、下位1%は回ごとに振れた")
    save(fig, "a1777_runs_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
