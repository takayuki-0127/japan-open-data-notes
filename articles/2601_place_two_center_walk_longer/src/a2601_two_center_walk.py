"""2601 1kmの通りに2つの売り場を置き、あとから置く側が交互に動くと2つは真ん中に寄り、
全員の歩く距離の合計は端から4分の1ずつの位置より何%長くなるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客 x をそのまま使う。250m・750m から交互に動かし（dynamics）、
落ち着いた位置の歩く距離の合計と、250m・750m の歩く距離の合計を比べる（全員来るので平均どうしの比と同じ）。
確かめ：始めを0m・1,000m にする、場を作り直す（make_field(seed=260101〜260105)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2601×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_line, dynamics, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2601
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のまっすぐな通り1,000m・客10,000人（共通の場、乱数 seed 2601）"


def run(x, init, label):
    d = dynamics(x, init)
    fin = [float(v) for v in d["pos"][-1]]
    a = shares_line(x, [250, 750])
    b = shares_line(x, fin)
    return {"label": label, "init": [float(v) for v in init], "settled": bool(d["settled"]), "moves": int(d["moves"]),
            "final_pos": fin, "final_share": [float(v) for v in b["share"]],
            "quarter_dist_mean": a["dist_mean"], "quarter_dist_total": a["dist_total"],
            "final_dist_mean": b["dist_mean"], "final_dist_total": b["dist_total"],
            "longer_pct": (b["dist_total"] / a["dist_total"] - 1) * 100,
            "median_x": float(q_inv(x, 0.5)), "mean_x": float(np.mean(x))}, d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]

    # ---- 主な比べ：250m・750m から交互に動かす ----
    main, d = run(x, [250, 750], "共通の場（始め250m・750m）")
    main["formula"] = {"quarter_dist_mean": 125.0, "center_dist_mean": 250.0, "longer_pct": 100.0}
    main["quarter_share"] = [float(v) for v in shares_line(x, [250, 750])["share"]]
    # 何回目に初めて落ち着いた位置（503m）に2つとも着いたか
    pos = d["pos"]
    hit = np.where((pos[:, 0] == main["final_pos"][0]) & (pos[:, 1] == main["final_pos"][1]))[0]
    main["first_move_at_final"] = int(hit[0])
    out["main"] = main
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：始めを0m・1,000m、場を作り直す ----
    robust = [main]
    r0, d0 = run(x, [0, 1000], "始め0m・1,000m")
    robust.append(r0)
    for k in range(1, 6):
        seed = NO * 100 + k
        xx = make_field(seed=seed)["x"]
        rk, _ = run(xx, [250, 750], f"場の種{seed}")
        robust.append(rk)
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,init_a,init_b,settled,moves,final_a,final_b,quarter_dist_mean,final_dist_mean,longer_pct,median_x\n")
        for r in robust:
            f.write(f"{r['label']},{r['init'][0]:.0f},{r['init'][1]:.0f},{r['settled']},{r['moves']},{r['final_pos'][0]:.0f},"
                    f"{r['final_pos'][1]:.0f},{r['quarter_dist_mean']:.6f},{r['final_dist_mean']:.6f},{r['longer_pct']:.6f},{r['median_x']:.6f}\n")
    with open(DATA / "positions_by_move.csv", "w", encoding="utf-8") as f:
        f.write("move,pos_a,pos_b,dist_mean\n")
        for t, p in enumerate(pos):
            f.write(f"{t},{p[0]:.0f},{p[1]:.0f},{shares_line(x, p)['dist_mean']:.6f}\n")

    # ---- 図1：落ち着くまでの位置の動きと歩く距離 ----
    dist_by_move = [shares_line(x, p)["dist_mean"] for p in pos]
    main["max_dist_mean_on_way"] = float(max(dist_by_move))
    main["pos_after_move1"] = [float(v) for v in pos[1]]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    t = np.arange(len(pos))
    ax.step(t, pos[:, 0], where="post", color=BLUE, label="売り場1（始め250m）")
    ax.step(t, pos[:, 1], where="post", color=ORANGE, label="売り場2（始め750m）", lw=1)
    ax.axhline(main["median_x"], color=GRAY, lw=0.8, ls="--")
    ax.text(5, main["median_x"] - 20, f"真ん中の客 {main['median_x']:.1f}m", ha="left", va="top", fontsize=9, color=GRAY)
    ax.set_ylabel("売り場の位置（m）")
    ax.set_ylim(0, 1000); ax.set_xlim(0, len(pos) - 1)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"1回目に売り場1が{pos[1][0]:.0f}m へ移り、そのあと2つは飛び越し合って{main['final_pos'][0]:.0f}m に重なった", fontsize=11.5)
    ax2.plot(t, dist_by_move, color=INK, lw=1.2)
    ax2.axhline(main["quarter_dist_mean"], color=GRAY, lw=0.8, ls="--")
    ax2.text(len(pos) - 1, main["quarter_dist_mean"] + 8, f"250m・750m のとき {main['quarter_dist_mean']:.1f}m", ha="right", va="bottom", fontsize=9, color=GRAY)
    ax2.set_ylim(0, 350)
    ax2.set_xlabel("動かした回数（1回に1つずつ）"); ax2.set_ylabel("歩く距離の平均（m）")
    save(fig, f"a{NO}_positions.png", SRC)

    # ---- 図2：歩く距離の平均 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labs = ["250m・750m", f"落ち着いた位置\n（{main['final_pos'][0]:.0f}m・{main['final_pos'][1]:.0f}m）"]
    v_sim = [main["quarter_dist_mean"], main["final_dist_mean"]]
    v_f = [125.0, 250.0]
    xx = np.arange(2); w = 0.36
    ax.bar(xx - w / 2, v_sim, w, color=BLUE, label="置いた客10,000人")
    ax.bar(xx + w / 2, v_f, w, color=LIGHT, label="式（客が一様に連続でいるとき）")
    for xi, v in zip(xx - w / 2, v_sim):
        ax.text(xi, v + 4, f"{v:.3f}m", ha="center", va="bottom", fontsize=9)
    for xi, v in zip(xx + w / 2, v_f):
        ax.text(xi, v + 4, f"{v:.0f}m", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(labs)
    ax.set_ylabel("来る客1人あたりの歩く距離（m）"); ax.set_ylim(0, 300)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"真ん中に寄ると、歩く距離は{main['longer_pct']:.2f}% 長い（式では100%）")
    save(fig, f"a{NO}_walk_distance.png", SRC + "。全員来るので、合計の比は平均の比と同じ")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    yy = np.arange(len(robust))[::-1]
    vals = [r["longer_pct"] for r in robust]
    cols = [BLUE] + [LIGHT] * (len(robust) - 1)
    ax.barh(yy, vals, color=cols)
    for y, r in zip(yy, robust):
        ax.text(104, y, f"{r['longer_pct']:.2f}%（{r['final_pos'][0]:.0f}m・{r['final_pos'][1]:.0f}m、{r['moves']}回）",
                va="center", fontsize=8.5)
    ax.axvline(100, color=GRAY, lw=0.8, ls="--")
    ax.set_yticks(yy); ax.set_yticklabels([r["label"] for r in robust], fontsize=9)
    ax.set_xlim(0, 160); ax.set_xlabel("250m・750m より歩く距離の合計が何%長いか")
    ax.set_title("始めの位置や客を変えても、真ん中に重なり100% 前後長い")
    save(fig, f"a{NO}_checks.png", SRC + "。場を作り直した5通りは make_field(seed=260101〜260105)")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
