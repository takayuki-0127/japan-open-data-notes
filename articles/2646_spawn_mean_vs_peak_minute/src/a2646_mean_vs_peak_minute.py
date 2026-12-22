"""2646 10,000回の遊びの平均の同時にいる数で難しさを決めると、同時にいる数がいちばん多い1分の山をどれだけ低く読むのか？（敵の出る間隔）

企画154の共通の場（場の種2637）の10,000回をそのまま使う（場面で新しく乱数を引かない。場面の種2646は使わない）。
主な比べ：でたらめの出方（平均2秒）・遊ぶ人B（倒す時間の平均1.8秒）・上限20。
  平均の同時にいる数＝回ごとの時間の平均（0〜600秒）の10,000回の平均
  いちばん多い1分の山＝回ごとに10個の1分（0〜60秒、60〜120秒…）の平均のいちばん大きい値の10,000回の平均
  低く読む割合＝1−平均÷山
確かめ：遊ぶ人A・C、一定2秒、山を30秒・2分の区切りで。
"""
import gc
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, count_stats, field_check,
                    q_inv, FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2646）。企画154の共通の場（乱数 seed 2637）"
T = T_PLAY


def block_means(A, D, width, chunk=2000):
    """区切り width 秒ごとの、同時にいる数の時間の平均（回ごと、N×(600/width)）。
    0〜b 秒の「いた時間の合計」＝Σ max(0, min(倒し終わる時刻, b)−出た時刻) を区切りの境で出し、差を width で割る"""
    N = A.shape[0]
    bounds = np.arange(0, T + 1e-9, width)
    out = np.zeros((N, len(bounds) - 1))
    for c0 in range(0, N, chunk):
        a = A[c0:c0 + chunk]; d = D[c0:c0 + chunk]
        valid = (a < T) & (d > a)
        a0 = np.where(valid, a, 0.0); d0 = np.where(valid, np.minimum(d, T), 0.0)
        cum = np.zeros((a.shape[0], len(bounds)))
        for j, b in enumerate(bounds):
            cum[:, j] = np.clip(np.minimum(d0, b) - a0, 0, None).sum(1)
        out[c0:c0 + chunk] = np.diff(cum, axis=1) / width
    return out


def summarize(mean, peak, inst_max=None):
    o = {"mean_all": float(mean.mean()), "peak_mean": float(peak.mean()),
         "under_pct": float((1 - mean.mean() / peak.mean()) * 100), "ratio": float(peak.mean() / mean.mean()),
         "peak_q10": float(q_inv(peak, 0.1)), "peak_q50": float(q_inv(peak, 0.5)), "peak_q90": float(q_inv(peak, 0.9)),
         "mean_q10": float(q_inv(mean, 0.1)), "mean_q50": float(q_inv(mean, 0.5)), "mean_q90": float(q_inv(mean, 0.9))}
    if inst_max is not None:
        o["inst_max_mean"] = float(inst_max.mean())
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del F["place"], F["pos"]   # この記事では出る場所・遊ぶ人の場所を使わない（メモリを軽くする）
    gc.collect()
    R = spawn_random(F)

    # ---- 主な比べ：でたらめ・遊ぶ人B・上限20 ----
    r = run_drop(R, kill_sym(F, PLAYERS["B"]))
    st = count_stats(r["A"], r["D"])
    mean, mins, imax = st["mean"], st["minute"], st["max"]
    peak = mins.max(1)
    m = summarize(mean, peak, imax)
    m.update({"spawn": "random", "player": "B", "cap": 20,
              "minute_avg": [float(x) for x in mins.mean(0)],
              "max_of_minute_avg": float(mins.mean(0).max()),
              "peak_minute_index_share": [float((mins.argmax(1) == j).mean() * 100) for j in range(10)],
              "blocked": float(r["blocked"].mean()),
              "share_peak_over_2x_own_mean": float((peak > 2 * mean).mean() * 100),
              "per_play_ratio_q50": float(q_inv(peak / mean, 0.5))})
    # 自分の区切りの数え方が count_stats の1分ごとの平均と同じになることの確かめ
    b60 = block_means(r["A"], r["D"], 60.0)
    m["block60_vs_count_stats_maxabs"] = float(np.abs(b60 - mins).max())
    b30 = block_means(r["A"], r["D"], 30.0); b120 = block_means(r["A"], r["D"], 120.0)
    out["main"] = m
    play_rows = (mean.copy(), peak.copy(), imax.copy(), mins.argmax(1) + 1)
    rob = [dict(variant="でたらめ・遊ぶ人B・1分（主な比べ）", player="B", spawn="random", window_sec=60, **summarize(mean, peak, imax))]
    rob.append(dict(variant="でたらめ・遊ぶ人B・30秒", player="B", spawn="random", window_sec=30, **summarize(mean, b30.max(1), imax)))
    rob.append(dict(variant="でたらめ・遊ぶ人B・2分", player="B", spawn="random", window_sec=120, **summarize(mean, b120.max(1), imax)))
    del r, st, b60, b30, b120
    gc.collect()

    # ---- 確かめ：遊ぶ人A・C、一定2秒 ----
    for p, nm, A in (("A", "でたらめ", R), ("C", "でたらめ", R), ("B", "一定2秒", None)):
        AA = A if A is not None else spawn_const(F)
        rr = run_drop(AA, kill_sym(F, PLAYERS[p]))
        ss = count_stats(rr["A"], rr["D"])
        rob.append(dict(variant=f"{nm}・遊ぶ人{p}・1分", player=p, spawn="random" if A is not None else "const", window_sec=60,
                        **summarize(ss["mean"], ss["minute"].max(1), ss["max"])))
        if p == "C":
            out["C_minute_avg"] = [float(x) for x in ss["minute"].mean(0)]
        del rr, ss, AA
        gc.collect()
    out["robust"] = rob

    with open(RES / "a2646_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "plays_random_B.csv", "w", encoding="utf-8") as f:
        f.write("play,mean_count,peak_minute_mean,instant_max,peak_minute_no\n")
        for i in range(F["N"]):
            f.write(f"{i + 1},{play_rows[0][i]:.6f},{play_rows[1][i]:.6f},{play_rows[2][i]},{play_rows[3][i]}\n")
    with open(DATA / "minute_avg_random_B.csv", "w", encoding="utf-8") as f:
        f.write("minute,mean_count_in_minute,share_peak_minute_pct\n")
        for j in range(10):
            f.write(f"{j + 1},{m['minute_avg'][j]:.6f},{m['peak_minute_index_share'][j]:.6f}\n")

    # ---- 図1：1分ごとの平均と、平均・山 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    xs = np.arange(1, 11)
    ax.plot(xs, m["minute_avg"], "o-", color=BLUE, lw=1.6, label="1分ごとの平均（10,000回の平均）")
    ax.axhline(m["mean_all"], color=GRAY, lw=1.2, ls="--", label=f"10分の平均 {m['mean_all']:.3f}体")
    ax.axhline(m["peak_mean"], color=ORANGE, lw=1.6, label=f"回ごとのいちばん多い1分（山）の平均 {m['peak_mean']:.3f}体")
    ax.set_xticks(xs); ax.set_xticklabels([f"{x}分目" for x in xs], fontsize=9)
    ax.set_ylim(0, m["peak_mean"] * 1.35)
    ax.set_ylabel("同時にいる数（体）")
    ax.set_title("1分ごとの平均を10,000回でならした線と、回ごとの山（でたらめ・遊ぶ人B・上限20）", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2646_minute_avg_vs_peak.png", SRC)

    # ---- 図2：回ごとの平均と山の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    bins = np.arange(0, 20.01, 0.5)
    ax.hist(np.clip(play_rows[0], 0, 19.99), bins=bins, color=GRAY, alpha=0.8, label="回ごとの10分の平均")
    ax.hist(np.clip(play_rows[1], 0, 19.99), bins=bins, color=ORANGE, alpha=0.7, label="回ごとのいちばん多い1分の平均")
    ax.set_xlim(0, 20)
    ax.set_xlabel("同時にいる数（体）"); ax.set_ylabel("回の数（10,000回のうち）")
    ax.set_title("10,000回それぞれの、10分の平均といちばん多い1分")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2646_hist_mean_peak.png", SRC)

    # ---- 図3：置き方ごとの平均と山 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    lab = [x["variant"].replace("（主な比べ）", "").replace("遊ぶ人", "").replace("・", "\n") for x in rob]
    order = [0, 1, 2, 3, 4, 5]
    w = 0.38; ix = np.arange(len(rob))
    mv = [rob[k]["mean_all"] for k in order]; pv = [rob[k]["peak_mean"] for k in order]
    ax.bar(ix - w / 2, mv, w, color=GRAY, label="10分の平均")
    ax.bar(ix + w / 2, pv, w, color=ORANGE, label="いちばん多い区切りの平均（山）")
    for k in ix:
        ax.text(k + w / 2, pv[k] + 0.25, f"{rob[order[k]]['under_pct']:.1f}%低い", ha="center", fontsize=8)
    ax.set_xticks(ix); ax.set_xticklabels([lab[k] for k in order], fontsize=8.5)
    ax.set_ylim(0, max(pv) * 1.18)
    ax.set_ylabel("同時にいる数（体、10,000回の平均）")
    ax.set_xlabel("出方・遊ぶ人・区切り")
    ax.set_title("平均は山をどれだけ低く読むか（上の数字は1−平均÷山）")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2646_variants.png", SRC, y=-0.07)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
