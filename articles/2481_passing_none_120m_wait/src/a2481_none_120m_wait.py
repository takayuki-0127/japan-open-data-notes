"""2481 長さ120mの通路にすれ違える場所がないとき、1時間に20往復なら、1回あたりの待ち時間は平均何秒なのか？（狭い通路）

企画141の共通の場（場の種2481）をそのまま数える：120m・すれ違える場所なし・1時間20往復・先に待ち始めた方が先・30日。
数える量：全部の車の待ち時間の平均（0秒も入れる）。行き・帰りの平均、待った車だけの平均、待ちが0秒の割合も並べ、
来たときに向かいの車が通路にいる割合の目安（向かいの1台が通路にいる秒×向かいの1秒あたりの台数）と、数えた「待った割合」を並べる。
確かめ：通路60・200m、速さを行き帰りとも1.5m/秒、同じ向きの間3・8秒、場の種を変える（make_field(seed=248101〜248105)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2481×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, LENGTH, SPEED_GO, SPEED_BACK, TRIPS_PER_H, DAYS, rhu_int)

NO = 2481
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の倉庫の狭い通路、共通の場（120m・30日、乱数 seed 2481）"


def summarize(r, label, length=LENGTH, v_go=SPEED_GO, v_back=SPEED_BACK, per_h=TRIPS_PER_H):
    w = r["wait"].astype(float); g = r["dir"] == 1
    run_go = int(rhu_int(length / v_go)); run_back = int(rhu_int(length / v_back))
    return {"variant": label, "n": int(len(w)), "n_go": int(g.sum()), "n_back": int((~g).sum()),
            "mean_wait": float(w.mean()), "mean_wait_go": float(w[g].mean()), "mean_wait_back": float(w[~g].mean()),
            "share_wait0": float((w == 0).mean()), "share_waited": float((w > 0).mean()),
            "share_waited_go": float((w[g] > 0).mean()), "share_waited_back": float((w[~g] > 0).mean()),
            "mean_wait_if_waited": float(w[w > 0].mean()),
            "q50": float(q_inv(w, 0.5)), "q90": float(q_inv(w, 0.9)), "max_wait": int(w.max()),
            "wait_day_min": float(w.sum() / DAYS / 60),
            "run_go_sec": run_go, "run_back_sec": run_back,
            # 目安：来たときに向かいの車が通路にいる割合＝向かいの1台が通路にいる秒×向かいの1秒あたりの台数
            "guide_busy_go": run_back * per_h / 3600.0, "guide_busy_back": run_go * per_h / 3600.0,
            "guide_busy_all": (run_back + run_go) * per_h / 3600.0 / 2}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な値：共通の場 ----
    r = run(F)
    main_s = summarize(r, "共通の場（120m・20往復）")
    out["main"] = main_s
    w = r["wait"]; g = r["dir"] == 1
    # 日ごとの平均
    daily = [{"day": d + 1, "n": int((r["day"] == d).sum()), "mean_wait": float(w[r["day"] == d].mean()),
              "max_wait": int(w[r["day"] == d].max())} for d in range(DAYS)]
    out["daily"] = {"mean_min": min(x["mean_wait"] for x in daily), "mean_max": max(x["mean_wait"] for x in daily)}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    robust = [main_s]
    for L in (60, 200):
        robust.append(summarize(run(F, length=L), f"通路{L}m", length=L))
    robust.append(summarize(run(F, v_back=1.5), "速さを行き帰りとも1.5m/秒", v_back=1.5))
    for h in (3, 8):
        robust.append(summarize(run(F, headway=h), f"同じ向きの間{h}秒"))
    for k in range(1, 6):
        seed = NO * 100 + k
        robust.append(summarize(run(make_field(seed=seed)), f"場の種{seed}"))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "daily_wait.csv", daily)
    # 待ちの秒の分かれ方（20秒ごと）
    # 図1と同じ区切り（1〜20秒、21〜40秒、…。待った車だけ）。待ちが0秒の台数は1行目に別に置く
    edges = np.arange(1, 421, 20)
    hist_go = np.histogram(w[g & (w > 0)], bins=edges)[0]; hist_back = np.histogram(w[~g & (w > 0)], bins=edges)[0]
    hist_rows = [{"from_sec": 0, "to_sec": 0, "n_go": int((w[g] == 0).sum()), "n_back": int((w[~g] == 0).sum())}] + \
                [{"from_sec": int(edges[i]), "to_sec": int(edges[i + 1]) - 1, "n_go": int(hist_go[i]), "n_back": int(hist_back[i])}
                 for i in range(len(edges) - 1)]
    wcsv(DATA / "wait_hist_20s.csv", hist_rows)

    # ---- 図1：待ちの秒の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    n0_go = int((w[g] == 0).sum()); n0_back = int((w[~g] == 0).sum())
    pos = w > 0
    e2 = np.arange(1, 421, 20)
    ax.hist([w[g & pos], w[~g & pos]], bins=e2, color=[BLUE, ORANGE], label=["行き（荷あり）", "帰り（空）"], stacked=True)
    ax.set_xlabel("1台の待ち時間（秒。待った車だけ、20秒ごと）"); ax.set_ylabel("台数（30日）")
    ax.axvline(main_s["mean_wait"], color=INK, lw=1, ls="--")
    ax.annotate(f"全部の車の平均 {main_s['mean_wait']:.3f}秒（0秒も入れる）", xy=(main_s["mean_wait"], ax.get_ylim()[1] * 0.97),
                xytext=(150, ax.get_ylim()[1] * 0.97), fontsize=9, va="center", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.axvline(main_s["mean_wait_if_waited"], color=GRAY, lw=1, ls=":")
    ax.annotate(f"待った車だけの平均 {main_s['mean_wait_if_waited']:.3f}秒", xy=(main_s["mean_wait_if_waited"], ax.get_ylim()[1] * 0.84),
                xytext=(150, ax.get_ylim()[1] * 0.84), fontsize=9, va="center", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.text(0.98, 0.30, f"待ちが0秒の車：{n0_go + n0_back:,}台（{main_s['share_wait0']*100:.2f}%）\n図には入れていない",
            transform=ax.transAxes, ha="right", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("半分あまりの車は待たず、待った車は1分ほど待つ")
    save(fig, f"a{NO}_wait_hist.png", SRC + f"。30日の{main_s['n']:,}台")

    # ---- 図2：待った割合と目安 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(2); wd = 0.36
    sim = [main_s["share_waited_go"], main_s["share_waited_back"]]
    gd = [main_s["guide_busy_go"], main_s["guide_busy_back"]]
    ax.bar(x - wd / 2, sim, wd, color=BLUE, label="数えた「待った割合」")
    ax.bar(x + wd / 2, gd, wd, color=LIGHT, label="目安：来たときに向かいの車が通路にいる割合")
    for xi, v in zip(x - wd / 2, sim):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    for xi, v in zip(x + wd / 2, gd):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["行き（向かいは帰り60秒）", "帰り（向かいは行き80秒）"])
    ax.set_ylim(0, 0.62); ax.set_ylabel("割合")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("行きは目安より多く待ち、帰りは目安より少し少ない")
    save(fig, f"a{NO}_share_waited.png", SRC + "。目安＝向かいの1台が通路にいる秒×20÷3600")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    labs = [x["variant"] for x in robust]; vals = [x["mean_wait"] for x in robust]
    yy = np.arange(len(robust))[::-1]
    cols = [BLUE] + [GRAY] * (len(robust) - 1)
    ax.barh(yy, vals, color=cols)
    for y, v in zip(yy, vals):
        ax.text(v + 0.8, y, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=9)
    ax.set_xlabel("1回あたりの待ち時間の平均（秒、0秒も入れる）")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title("通路の長さで大きく動き、場の種を変えても22〜25秒ほど")
    save(fig, f"a{NO}_robust.png", SRC + "。場の種を変えた5通りは make_field(seed=248101〜248105)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
