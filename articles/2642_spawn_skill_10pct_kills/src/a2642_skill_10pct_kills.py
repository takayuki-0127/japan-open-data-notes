"""2642 腕前の違う5人（A〜E）で、倒す時間の平均の差が1割のとき、10分で倒した数の差は何割に広がるのか？（敵の出る間隔）

企画154の共通の場（場の種2637、一定2秒・上限20・左右対称の山・10,000回）。
この場面だけ5人の倒す時間の平均を 2.0×1.1^(k−3)（k=1〜5）＝1.6529・1.8182・2.0・2.2・2.42秒 にする（隣どうしがちょうど1割違う）。
倒した数＝600秒までに倒し終えた数。隣どうしの差＝前の人の倒した数÷次の人の倒した数−1。
確かめ：でたらめの出方、上限なし、遊ぶ人の差を5%・2割。場面の乱数は使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, spawn_const, spawn_random, kill_sym, run_drop, field_check, q_inv,
                    FIELD_EXPECTED, T_PLAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2642
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画154の共通の場（乱数 seed 2637）"
NAMES = ["A", "B", "C", "D", "E"]


def means_for(step):
    return [2.0 * step ** (k - 3) for k in range(1, 6)]


def one(F, A, m, cap):
    r = run_drop(A, kill_sym(F, m), cap=cap)
    acc = r["A"] < T_PLAY
    killed = (np.isfinite(r["D"]) & (r["D"] < T_PLAY)).sum(1)
    w = np.where(acc, np.minimum(r["D"], T_PLAY) - r["A"], 0.0).sum(1)
    mean_count = w / T_PLAY          # 出た数÷600×いる時間の平均＝時間で平均した同時にいる数（共通の場の確かめのとおり）
    left = (acc & (r["D"] >= T_PLAY)).sum(1)
    return {"killed": killed, "blocked": r["blocked"], "spawned": r["spawned"], "mean_count": mean_count, "left": left}


def config(F, A, step, cap):
    ms = means_for(step)
    res = [one(F, A, m, cap) for m in ms]
    ks = np.array([x["killed"].mean() for x in res])
    o = {"means": ms, "killed": ks.tolist(),
         "killed_q10": [float(q_inv(x["killed"], 0.1)) for x in res], "killed_q90": [float(q_inv(x["killed"], 0.9)) for x in res],
         "blocked": [float(x["blocked"].mean()) for x in res], "spawned": [float(x["spawned"].mean()) for x in res],
         "left_at_600": [float(x["left"].mean()) for x in res], "mean_count": [float(x["mean_count"].mean()) for x in res],
         "neighbor_diff_pct": [float((ks[i] / ks[i + 1] - 1) * 100) for i in range(4)],
         "first_over_last": float(ks[0] / ks[-1]), "time_ratio_last_over_first": float(ms[-1] / ms[0]),
         "formula_killed_no_limit": [float(T_PLAY / m) for m in ms]}
    return o, res


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    C = spawn_const(F); R = spawn_random(F)
    main_, res = config(F, C, 1.1, 20)
    out["main"] = main_
    hist = {NAMES[i]: np.bincount(res[i]["killed"], minlength=311)[:311] for i in range(5)}
    del res
    cases = [("一定2秒・上限20・差1割（主）", main_)]
    for nm, A, step, cap in (("でたらめ（平均2秒）・上限20・差1割", R, 1.1, 20), ("一定2秒・上限なし・差1割", C, 1.1, None),
                             ("一定2秒・上限20・差5%", C, 1.05, 20), ("一定2秒・上限20・差2割", C, 1.2, 20)):
        o, _ = config(F, A, step, cap)
        cases.append((nm, o))
    out["robust"] = {nm: o for nm, o in cases[1:]}
    out["rand_spawned_mean"] = float((R < T_PLAY).sum(1).mean())

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_case.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "player", "kill_mean_sec", "killed", "killed_q10", "killed_q90", "blocked", "left_at_600",
                    "mean_count", "diff_to_next_pct"])
        for nm, o in cases:
            for i in range(5):
                w.writerow([nm, NAMES[i], f"{o['means'][i]:.4f}", f"{o['killed'][i]:.4f}", f"{o['killed_q10'][i]:.0f}",
                            f"{o['killed_q90'][i]:.0f}", f"{o['blocked'][i]:.4f}", f"{o['left_at_600'][i]:.4f}",
                            f"{o['mean_count'][i]:.4f}", f"{o['neighbor_diff_pct'][i]:.4f}" if i < 4 else ""])
    with open(DATA / "killed_hist_main.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["killed"] + [f"player_{p}" for p in NAMES])
        for v in range(200, 311):
            w.writerow([v] + [int(hist[p][v]) for p in NAMES])

    # 図1：倒す時間の平均と倒した数
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ms = np.array(main_["means"])
    xx = np.linspace(1.5, 2.6, 100)
    ax.plot(xx, T_PLAY / xx, color=GRAY, lw=1, ls="--", label="600秒÷倒す時間（倒し続けたときの数）")
    ax.axhline(300, color=GRAY, lw=1, ls=":"); ax.text(2.58, 301, "10分に出る数300体", fontsize=8, color=GRAY, ha="right", va="bottom")
    ax.plot(ms, main_["killed"], "o-", color=BLUE, label="一定2秒")
    rr = out["robust"]["でたらめ（平均2秒）・上限20・差1割"]
    ax.plot(ms, rr["killed"], "s-", color=ORANGE, label="でたらめ（平均2秒）")
    for i, p in enumerate(NAMES):
        ax.text(ms[i] + 0.02, main_["killed"][i] + 3, f"{p}", ha="left", va="bottom", fontsize=9, color=INK)
    ax.set_xlim(1.5, 2.6); ax.set_ylim(200, 410)
    ax.set_xlabel("倒す時間の平均（秒、隣どうし1割違い）"); ax.set_ylabel("10分で倒した数（10,000回の平均、体）")
    ax.set_title("倒す時間の平均と、10分で倒した数（上限20）")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, f"a{NO}_killed_by_mean.png", SRC)

    # 図2：隣どうしの差
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(4)
    ax.bar(xs - 0.2, main_["neighbor_diff_pct"], width=0.4, color=BLUE, label="一定2秒")
    ax.bar(xs + 0.2, rr["neighbor_diff_pct"], width=0.4, color=ORANGE, label="でたらめ（平均2秒）")
    ax.axhline(10, color=GRAY, lw=1, ls="--"); ax.text(3.55, 10.15, "倒す時間の差1割", fontsize=8, color=GRAY, ha="right", va="bottom")
    for i in range(4):
        ax.text(xs[i] - 0.2, main_["neighbor_diff_pct"][i] + 0.15, f"{main_['neighbor_diff_pct'][i]:.2f}%", ha="center", fontsize=8)
        ax.text(xs[i] + 0.2, rr["neighbor_diff_pct"][i] + 0.15, f"{rr['neighbor_diff_pct'][i]:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["A と B", "B と C", "C と D", "D と E"])
    ax.set_ylim(0, 12); ax.set_ylabel("倒した数の差（%）")
    ax.set_title("隣どうしの、10分で倒した数の差（前の人÷次の人−1）")
    ax.legend(loc="upper left", frameon=False)
    save(fig, f"a{NO}_neighbor_diff.png", SRC)

    # 図3：回ごとの倒した数の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [GREEN, BLUE, GRAY, ORANGE, INK]
    vv = np.arange(311)
    for i, p in enumerate(NAMES):
        ax.step(vv, hist[p] / 100, where="mid", color=cols[i], lw=1.3, label=f"{p}（{main_['means'][i]:.4f}秒）")
    ax.set_xlim(215, 305); ax.set_ylim(0, None)
    ax.set_xlabel("その回に10分で倒した数（体）"); ax.set_ylabel("回の割合（%）")
    ax.set_title("一定2秒・上限20：回ごとの倒した数")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_killed_hist.png", SRC + "。もとの数は data/killed_hist_main.csv")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
