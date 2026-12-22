"""2644 出る間隔を10分かけて2秒から1秒へ縮めていくと、倒すのに平均1.5秒の人は何分何秒で追いつけなくなり、
同時にいる数が増えはじめるのか？（敵の出る間隔）

企画154の共通の場（場の種2637、上限20・左右対称の山・10,000回）。出る間隔を 次の間隔＝2−(2−1)×今の時刻÷600 で縮める（10分で416体）。
遊ぶ人A（1.5秒）。追いつけなくなる時刻＝その回で最後に同時にいる数が0体になった時刻（倒し終えて次の敵がまだ出ていない時刻）。
増えはじめる時刻＝同時にいる数が初めて5体になった時刻（出た瞬間の数）。比べる式：間隔が1.5秒になるのは300秒（5分0秒）。
確かめ：増えはじめを3体・10体、倒す時間のばらつき1割・3割、遊ぶ人B（1.8秒、式では120秒）。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_shrink, kill_sym, run_drop, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2644
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（乱数 seed 2637）"
GRID = np.arange(0, T_PLAY, 1.0)


def last_empty(r, T=T_PLAY):
    """回ごとに、最後に敵が0体になった時刻（倒し終えた時刻で、次の敵がまだ出ていない時刻）。企画の確かめのコードと同じ"""
    A, D = r["A"], r["D"]
    N, K = A.shape
    acc = np.isfinite(A)
    idx = np.argsort(~acc, axis=1, kind="stable")
    a = np.take_along_axis(A, idx, 1); d = np.take_along_axis(D, idx, 1)
    nxt = np.concatenate([a[:, 1:], np.full((N, 1), np.inf)], 1)
    idle = np.isfinite(d) & (d < T) & (d <= nxt) & np.isfinite(nxt)
    return np.where(idle, d, 0.0).max(1)


def first_reach(r, th):
    """同時にいる数が初めて th 体になった時刻（届かなければ inf）。出た瞬間の数で見る。企画の確かめのコードと同じ"""
    A, D = r["A"], r["D"]
    N, K = A.shape
    acc = np.isfinite(A)
    idx = np.argsort(~acc, axis=1, kind="stable")
    a = np.take_along_axis(A, idx, 1); d = np.take_along_axis(D, idx, 1)
    res = np.full(N, np.inf)
    for i in range(N):
        n = int(np.isfinite(a[i]).sum())
        ai = a[i, :n]; di = d[i, :n]
        cnt = np.arange(1, n + 1) - np.searchsorted(di, ai, side="right")
        h = np.nonzero(cnt >= th)[0]
        if len(h):
            res[i] = ai[h[0]]
    return res


def count_on_grid(r, grid=GRID):
    """同時にいる数の、時刻 grid での10,000回の平均（同じ時刻なら倒すのが先）"""
    A, D = r["A"], r["D"]
    tot = np.zeros(len(grid))
    for i in range(A.shape[0]):
        a = A[i][np.isfinite(A[i])]
        d = np.sort(D[i][np.isfinite(D[i])])
        tot += np.searchsorted(a, grid, side="right") - np.searchsorted(d, grid, side="right")
    return tot / A.shape[0]


def qs(x):
    f = x[np.isfinite(x)]
    o = {"share_reached_pct": float(np.isfinite(x).mean() * 100)}
    if len(f):
        o.update({"mean": float(f.mean()), "q10": float(q_inv(f, 0.1)), "q50": float(q_inv(f, 0.5)), "q90": float(q_inv(f, 0.9)),
                  "min": float(f.min()), "max": float(f.max())})
    return o


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    S = spawn_shrink(F)
    KS = int(np.isfinite(S).any(0).sum())      # 10分で416体。メモリを軽くするため、出る416列だけを使う（値は変わらない）
    assert np.isinf(S[:, KS:]).all()
    S = S[:, :KS].copy()

    def kill(m, sd=0.2):
        return kill_sym(F, m, sd=sd)[:, :KS].copy()

    ts = S[0][np.isfinite(S[0])]
    out["spawns_per_play"] = int(len(ts))
    out["formula"] = {"A_sec": (2 - PLAYERS["A"]) / (2 - 1) * T_PLAY, "B_sec": (2 - PLAYERS["B"]) / (2 - 1) * T_PLAY,
                      "rule": "間隔＝2−今の時刻÷600 が倒す時間の平均と同じになる時刻"}
    # 主：遊ぶ人A、ばらつき2割
    r = run_drop(S, kill(PLAYERS["A"]))
    le = last_empty(r)
    fr = {th: first_reach(r, th) for th in (3, 5, 10)}
    main_ = {"player": "A", "kill_mean_sec": PLAYERS["A"], "cap": 20, "last_empty": qs(le),
             "reach": {str(th): qs(v) for th, v in fr.items()},
             "blocked": float(r["blocked"].mean()), "spawned": float(r["spawned"].mean()),
             "killed": float((np.isfinite(r["D"]) & (r["D"] < T_PLAY)).sum(1).mean())}
    main_["gap_reach5_minus_last_empty"] = qs(fr[5] - le)
    main_["share_last_empty_within_60s_of_formula_pct"] = float((np.abs(le - 300) <= 60).mean() * 100)
    out["main"] = main_
    g = count_on_grid(r)
    he = np.arange(150, 451, 10)
    h_le = np.histogram(le, he)[0]; h_r5 = np.histogram(fr[5][np.isfinite(fr[5])], he)[0]
    del r

    # 確かめ
    rob = [{"case": "遊ぶ人A・ばらつき2割（主）", "formula_sec": out["formula"]["A_sec"], "last_empty": main_["last_empty"],
            "reach3": main_["reach"]["3"], "reach5": main_["reach"]["5"], "reach10": main_["reach"]["10"], "blocked": main_["blocked"]}]
    for nm, p, sd in (("遊ぶ人A・ばらつき1割", "A", 0.1), ("遊ぶ人A・ばらつき3割", "A", 0.3), ("遊ぶ人B・ばらつき2割", "B", 0.2)):
        rr = run_drop(S, kill(PLAYERS[p], sd))
        x = {"case": nm, "formula_sec": out["formula"][f"{p}_sec"], "last_empty": qs(last_empty(rr)),
             "reach5": qs(first_reach(rr, 5)), "blocked": float(rr["blocked"].mean())}
        if p == "A":
            x["reach3"] = qs(first_reach(rr, 3)); x["reach10"] = qs(first_reach(rr, 10))
        rob.append(x)
        del rr
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "formula_sec", "last_empty_q10", "last_empty_q50", "last_empty_q90", "last_empty_mean",
                    "reach3_q50", "reach5_q50", "reach10_q50", "reach5_share_pct", "blocked"])
        for x in rob:
            w.writerow([x["case"], f"{x['formula_sec']:.1f}", f"{x['last_empty']['q10']:.4f}", f"{x['last_empty']['q50']:.4f}",
                        f"{x['last_empty']['q90']:.4f}", f"{x['last_empty']['mean']:.4f}",
                        f"{x['reach3']['q50']:.4f}" if "reach3" in x else "", f"{x['reach5']['q50']:.4f}",
                        f"{x['reach10']['q50']:.4f}" if "reach10" in x else "", f"{x['reach5']['share_reached_pct']:.4f}",
                        f"{x['blocked']:.4f}"])
    with open(DATA / "count_by_sec_A.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["sec", "spawn_interval_sec", "mean_count"])
        for t, c in zip(GRID, g):
            w.writerow([f"{t:.0f}", f"{2 - t / T_PLAY:.4f}", f"{c:.4f}"])
    with open(DATA / "time_hist_A.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["from_sec", "to_sec", "last_empty_plays", "reach5_plays"])
        for i in range(len(h_le)):
            w.writerow([int(he[i]), int(he[i + 1]), int(h_le[i]), int(h_r5[i])])

    # 図1：時刻ごとの同時にいる数
    q = main_
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(GRID, g, color=BLUE, lw=1.5, label="同時にいる数（10,000回の平均）")
    ax.axvline(300, color=GRAY, lw=1, ls="--")
    ax.axvline(q["last_empty"]["q50"], color=GREEN, lw=1.2)
    ax.axvline(q["reach"]["5"]["q50"], color=ORANGE, lw=1.2)
    ax.text(296, 16.5, "式：間隔が1.5秒になる\n300秒（5分0秒）", fontsize=8, color=GRAY, ha="right", va="top")
    ax.text(q["last_empty"]["q50"] + 3, 14.5, f"最後に0体になった時刻\n中央値{q['last_empty']['q50']:.3f}秒", fontsize=8, color=GREEN,
            ha="left", va="top")
    ax.text(q["reach"]["5"]["q50"] + 3, 3.2, f"初めて5体になった時刻\n中央値{q['reach']['5']['q50']:.3f}秒", fontsize=8,
            color=ORANGE, ha="left", va="top")
    ax.set_xlim(0, 600); ax.set_ylim(0, 20.5); ax.set_xticks(range(0, 601, 60))
    ax.set_xlabel("遊びの始めからの時刻（秒）"); ax.set_ylabel("同時にいる数（体）")
    ax.set_title("出る間隔を2秒から1秒へ縮める：遊ぶ人A（倒す時間の平均1.5秒）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_count_by_sec.png", SRC + "。もとの数は data/count_by_sec_A.csv（1秒ごと）")

    # 図2：2つの時刻の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ctr = (he[:-1] + he[1:]) / 2
    ax.bar(ctr - 2.2, h_le / 100, width=4.4, color=GREEN, label="最後に0体になった時刻")
    ax.bar(ctr + 2.2, h_r5 / 100, width=4.4, color=ORANGE, label="初めて5体になった時刻")
    ax.axvline(300, color=GRAY, lw=1, ls="--"); ax.text(302, ax.get_ylim()[1] * 0.97, "式の300秒", fontsize=8, color=GRAY, va="top")
    ax.set_xlim(150, 450); ax.set_ylim(0, None)
    ax.set_xlabel("時刻（秒、10秒ごと）"); ax.set_ylabel("回の割合（%）")
    ax.set_title("遊ぶ人A：2つの時刻の、回ごとの散らばり（10,000回）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_time_hist.png", SRC + "。もとの数は data/time_hist_A.csv")

    # 図3：確かめの中央値
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labels = [x["case"].replace("（主）", "\n（主）").replace("・", "\n", 1) for x in rob]
    ys = np.arange(len(rob))[::-1]
    for y, x in zip(ys, rob):
        ax.plot([x["last_empty"]["q10"], x["last_empty"]["q90"]], [y + 0.12, y + 0.12], color=GREEN, lw=1)
        ax.plot(x["last_empty"]["q50"], y + 0.12, "o", color=GREEN)
        ax.plot([x["reach5"]["q10"], x["reach5"]["q90"]], [y - 0.12, y - 0.12], color=ORANGE, lw=1)
        ax.plot(x["reach5"]["q50"], y - 0.12, "s", color=ORANGE)
        ax.plot(x["formula_sec"], y, "|", color=INK, ms=16, mew=1.5)
    ax.plot([], [], "o-", color=GREEN, label="最後に0体になった時刻（中央値と10%点〜90%点）")
    ax.plot([], [], "s-", color=ORANGE, label="初めて5体になった時刻（同）")
    ax.plot([], [], "|", color=INK, ms=12, mew=1.5, label="式の時刻（間隔＝倒す時間の平均）")
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 600); ax.set_xticks(range(0, 601, 60)); ax.set_ylim(-0.6, len(rob) + 1.1)
    ax.set_xlabel("時刻（秒）")
    ax.set_title("置き方を変えたときの2つの時刻")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    save(fig, f"a{NO}_robust.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
