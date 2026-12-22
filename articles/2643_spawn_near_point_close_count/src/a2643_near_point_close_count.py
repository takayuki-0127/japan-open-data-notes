"""2643 出る場所8か所のうち遊ぶ人に近い所から出る決まりにすると、近づくまでの時間が短くなり、
遊ぶ人のそばに同時にいる数の平均はどれだけ増えるのか？（敵の出る間隔）

企画154の共通の場（場の種2637、一定2秒・上限20・左右対称の山・10,000回、広場40×40・出る場所8か所・近づく速さ1秒に2）。
既定：8か所から乱数③で1つ（でたらめな場所）。この場面：その時刻の遊ぶ人にいちばん近い場所から出る（近い場所）。
そばにいる数＝出た時刻＋近づくまでの時間から、倒されるまでの間にいる数（近づく前に倒された敵は数えない）。
主は遊ぶ人D（2.2秒）、比べに C・B。確かめ：出る場所4・12か所、近づく速さ1・4、上限40。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, kill_sym, run_drop, count_stats, approach_time, field_check, q_inv,
                    FIELD_EXPECTED, PLAYERS, T_PLAY, POS_STEP, ENEMY_SPEED, SPAWN_XY, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2643
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（乱数 seed 2637）"
XY4 = np.array([[0, 0], [40, 0], [0, 40], [40, 40]], float)                     # 四隅
XY12 = np.array([[0, 0], [40 / 3, 0], [80 / 3, 0], [40, 0], [40, 40 / 3], [40, 80 / 3], [40, 40],
                 [80 / 3, 40], [40 / 3, 40], [0, 40], [0, 80 / 3], [0, 40 / 3]], float)  # 四隅と、各辺を3つに分ける点


def approach_custom(F, A, xy, idx_fn, rule, chunk=1000):
    """出る場所の並び xy から近づく時間（速さ ENEMY_SPEED）。rule="random"：idx_fn(c0, c1, kf) の場所、"near"：いちばん近い場所"""
    N, K = A.shape
    fin = np.isfinite(A)
    kf = int(np.nonzero(fin.any(0))[0].max()) + 1
    out = np.full((N, K), np.inf)
    for c0 in range(0, N, chunk):
        a = A[c0:c0 + chunk, :kf]
        seg = np.clip(np.floor(np.where(np.isfinite(a), a, 0) / POS_STEP).astype(int), 0, F["pos"].shape[1] - 1)
        px = np.take_along_axis(F["pos"][c0:c0 + chunk, :, 0], seg, 1)
        py = np.take_along_axis(F["pos"][c0:c0 + chunk, :, 1], seg, 1)
        if rule == "near":
            dd = np.full(a.shape, np.inf)
            for p in xy:
                dd = np.minimum(dd, np.hypot(px - p[0], py - p[1]))
        else:
            pl = idx_fn(c0, c0 + chunk, kf)
            dd = np.hypot(px - xy[pl, 0], py - xy[pl, 1])
        out[c0:c0 + chunk, :kf] = np.where(np.isfinite(a), dd / ENEMY_SPEED, np.inf)
    return out


def near_stats(r, ap, minutes=False):
    st = count_stats(r["A"] + ap, r["D"], minutes=minutes)
    acc = np.isfinite(r["A"])
    reached = acc & (r["A"] + ap < r["D"]) & (r["A"] + ap < T_PLAY)
    o = {"near_mean": float(st["mean"].mean()), "near_max": float(st["max"].mean()),
         "near_mean_q50": float(q_inv(st["mean"], 0.5)), "near_mean_q90": float(q_inv(st["mean"], 0.9)),
         "ap_mean": float(ap[acc].mean()), "reached_share_pct": float(reached.sum() / acc.sum() * 100)}
    return o, st


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    C = spawn_const(F)
    KC = int(np.isfinite(C).any(0).sum())      # 一定2秒では300体。メモリを軽くするため、出る300列だけを使う（値は変わらない）
    assert np.isinf(C[:, KC:]).all()
    C = C[:, :KC].copy()

    def kill(m):
        return kill_sym(F, m)[:, :KC].copy()
    apR = approach_time(F, C, "random"); apN = approach_time(F, C, "near")
    acc0 = np.isfinite(C)
    out["approach"] = {"random_mean": float(apR[acc0].mean()), "near_mean": float(apN[acc0].mean()),
                       "random_q50": float(q_inv(apR[acc0], 0.5)), "near_q50": float(q_inv(apN[acc0], 0.5)),
                       "random_max": float(apR[acc0].max()), "near_max": float(apN[acc0].max()),
                       "random_min": float(apR[acc0].min()), "near_min": float(apN[acc0].min())}
    edges = np.arange(0, 22.5, 0.5)
    hR = np.histogram(apR[acc0], edges)[0]; hN = np.histogram(apN[acc0], edges)[0]

    by_player = {}
    minute = {}
    for p in ("D", "C", "B"):
        r = run_drop(C, kill(PLAYERS[p]))
        tot = count_stats(r["A"], r["D"], minutes=False)
        res = {"kill_mean_sec": PLAYERS[p], "screen_mean": float(tot["mean"].mean()), "screen_max": float(tot["max"].mean()),
               "blocked": float(r["blocked"].mean())}
        for rule, ap in (("random", apR), ("near", apN)):
            o, st = near_stats(r, ap, minutes=(p == "D"))
            res[rule] = o
            if p == "D":
                minute[rule] = st["minute"].mean(0)
                if rule == "random":
                    minute["screen"] = count_stats(r["A"], r["D"])["minute"].mean(0)
        res["diff"] = res["near"]["near_mean"] - res["random"]["near_mean"]
        res["ratio"] = res["near"]["near_mean"] / res["random"]["near_mean"] if res["random"]["near_mean"] > 0 else None
        by_player[p] = res
        if p != "D":
            del r
        else:
            rD = r
    out["by_player"] = by_player

    # 確かめ（遊ぶ人D）
    rob = [("8か所・速さ2・上限20（主）", by_player["D"]["random"], by_player["D"]["near"], by_player["D"]["screen_mean"])]
    for sp in (1.0, 4.0):
        f = ENEMY_SPEED / sp
        oR, _ = near_stats(rD, apR * f); oN, _ = near_stats(rD, apN * f)
        rob.append((f"8か所・速さ{sp:g}・上限20", oR, oN, by_player["D"]["screen_mean"]))
    a4R = approach_custom(F, C, XY4, lambda c0, c1, kf: F["place"][c0:c1, :kf].astype(int) % 4, "random")
    a4N = approach_custom(F, C, XY4, None, "near")
    oR, _ = near_stats(rD, a4R); oN, _ = near_stats(rD, a4N)
    rob.append(("4か所（四隅）・速さ2・上限20", oR, oN, by_player["D"]["screen_mean"]))
    del a4R, a4N
    # 12か所のでたらめな場所：①の e（一定2秒では使わない）を 1−exp(−e)（0〜1 の一様）にして12通りに分ける
    a12R = approach_custom(F, C, XY12, lambda c0, c1, kf: np.minimum((12 * (1 - np.exp(-F["e"][c0:c1, :kf]))).astype(int), 11),
                           "random")
    a12N = approach_custom(F, C, XY12, None, "near")
    oR, _ = near_stats(rD, a12R); oN, _ = near_stats(rD, a12N)
    rob.append(("12か所・速さ2・上限20", oR, oN, by_player["D"]["screen_mean"]))
    del a12R, a12N, rD
    r40 = run_drop(C, kill(PLAYERS["D"]), cap=40)
    sc40 = float(count_stats(r40["A"], r40["D"], minutes=False)["mean"].mean())
    oR, _ = near_stats(r40, apR); oN, _ = near_stats(r40, apN)
    rob.append(("8か所・速さ2・上限40", oR, oN, sc40))
    del r40
    out["robust_D"] = [{"case": c, "random": a, "near": b, "screen_mean": s, "diff": b["near_mean"] - a["near_mean"],
                        "ratio": b["near_mean"] / a["near_mean"]} for c, a, b, s in rob]
    out["minute_D"] = {k: v.tolist() for k, v in minute.items()}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_player.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player", "kill_mean_sec", "screen_mean", "near_mean_random", "near_mean_near", "diff", "near_max_random",
                    "near_max_near", "reached_pct_random", "reached_pct_near"])
        for p in ("D", "C", "B"):
            x = by_player[p]
            w.writerow([p, x["kill_mean_sec"], f"{x['screen_mean']:.4f}", f"{x['random']['near_mean']:.4f}",
                        f"{x['near']['near_mean']:.4f}", f"{x['diff']:.4f}", f"{x['random']['near_max']:.4f}",
                        f"{x['near']['near_max']:.4f}", f"{x['random']['reached_share_pct']:.4f}", f"{x['near']['reached_share_pct']:.4f}"])
    with open(RES / "robust_D.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "ap_mean_random", "ap_mean_near", "near_mean_random", "near_mean_near", "diff", "ratio", "screen_mean"])
        for x in out["robust_D"]:
            w.writerow([x["case"], f"{x['random']['ap_mean']:.4f}", f"{x['near']['ap_mean']:.4f}", f"{x['random']['near_mean']:.4f}",
                        f"{x['near']['near_mean']:.4f}", f"{x['diff']:.4f}", f"{x['ratio']:.4f}", f"{x['screen_mean']:.4f}"])
    with open(DATA / "approach_hist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["from_sec", "to_sec", "random_count", "near_count"])
        for i in range(len(hR)):
            w.writerow([f"{edges[i]:.1f}", f"{edges[i + 1]:.1f}", int(hR[i]), int(hN[i])])
    with open(DATA / "minute_D.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["minute", "screen_mean", "near_count_random", "near_count_near"])
        for m in range(10):
            w.writerow([m + 1, f"{minute['screen'][m]:.4f}", f"{minute['random'][m]:.4f}", f"{minute['near'][m]:.4f}"])

    # 図1：近づくまでの時間
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tot = acc0.sum()
    ctr = (edges[:-1] + edges[1:]) / 2
    ax.bar(ctr - 0.12, hR / tot * 100, width=0.24, color=BLUE, label=f"でたらめな場所（平均{out['approach']['random_mean']:.3f}秒）")
    ax.bar(ctr + 0.12, hN / tot * 100, width=0.24, color=ORANGE, label=f"近い場所（平均{out['approach']['near_mean']:.3f}秒）")
    ax.set_xlim(0, 22.5); ax.set_ylim(0, None)
    ax.set_xlabel("出てから遊ぶ人のそばまで近づく時間（秒、0.5秒ごと）"); ax.set_ylabel("出た敵の割合（%）")
    ax.set_title("出る場所の決まりと、近づくまでの時間（一定2秒、10,000回）")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_approach_hist.png", SRC + "。もとの数は data/approach_hist.csv")

    # 図2：遊ぶ人D の1分ごと
    fig, ax = plt.subplots(figsize=(8, 4.4))
    mm = np.arange(1, 11)
    ax.plot(mm, minute["screen"], "o-", color=GRAY, label="画面の中に同時にいる数（どちらの決まりでも同じ）")
    ax.plot(mm, minute["near"], "s-", color=ORANGE, label="そばにいる数：近い場所")
    ax.plot(mm, minute["random"], "^-", color=BLUE, label="そばにいる数：でたらめな場所")
    ax.set_xticks(mm); ax.set_ylim(0, 21)
    ax.set_xlabel("何分目か"); ax.set_ylabel("1分ごとの平均（10,000回の平均、体）")
    ax.set_title("遊ぶ人D（倒す時間の平均2.2秒）：1分ごとの、同時にいる数")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_minute_D.png", SRC + "。もとの数は data/minute_D.csv")

    # 図3：遊ぶ人ごと
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ps = ["B", "C", "D"]; xs = np.arange(3)
    sr = [by_player[p]["random"]["near_mean"] for p in ps]; sn = [by_player[p]["near"]["near_mean"] for p in ps]
    sc = [by_player[p]["screen_mean"] for p in ps]
    ax.bar(xs - 0.27, sc, width=0.27, color=GRAY, label="画面の中に同時にいる数")
    ax.bar(xs, sr, width=0.27, color=BLUE, label="そばにいる数：でたらめな場所")
    ax.bar(xs + 0.27, sn, width=0.27, color=ORANGE, label="そばにいる数：近い場所")
    for i in range(3):
        for dx, v in ((-0.27, sc[i]), (0, sr[i]), (0.27, sn[i])):
            ax.text(xs[i] + dx, v + 0.2, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f"遊ぶ人{p}（{PLAYERS[p]}秒）" for p in ps])
    ax.set_ylim(0, 16); ax.set_ylabel("10分の時間の平均（10,000回の平均、体）")
    ax.set_title("遊ぶ人ごとの、画面の中の数とそばにいる数（上限20）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_by_player.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
