"""2675 静かな場面（1秒に5）と戦いの場面（1秒に80）の平均で上限を決めると、戦いの場面で消える音の割合は何%になるのか？（同時に鳴る音）

企画157の共通の場（場の種2673）を1秒に5・1秒に80 に縮めた2つの場（make_field(rate=5)・make_field(rate=80)）を、
新しい音を鳴らさない決まりで流す。静かな場面と戦いの場面が同じ長さの時間ずつあると置き、
「平均で決めた上限」＝同時に鳴る数の平均の見込み (5＋80)÷2×0.8＝34。比べに戦いの場面の平均で決めた上限64。
確かめ：時間の割合を2対1・1対2 にして平均を出し直す（上限24・44）、上限を平均の1.5倍（51）、場を作り直す（種 267501〜267503）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED, round_half_up, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DUR_MEAN)

NO = 2675
SRC = f"出典：作成者が置いた架空のゲームの効果音のデータ（記事{NO}、企画157の共通の場、乱数 seed 2673）"
Q_RATE, B_RATE = 5, 80


def counted(F):
    return np.isfinite(F["t"]) & (F["t"] >= 0)


def avg_limit(wq, wb):
    """静かな場面と戦いの場面の時間の割合 wq:wb で、同時に鳴る数の平均の見込み（長さの平均0.8秒）を四捨五入した上限"""
    return int(round_half_up((wq * Q_RATE + wb * B_RATE) / (wq + wb) * DUR_MEAN, 0))


def run(F, rate, ks):
    d = float(F["dur"][counted(F)].mean())
    res = {}
    for K in ks:
        o = simulate(F["t"], F["dur"], K, "drop")
        res[K] = {"loss_pct": loss_pct(o), "lost": int(o["lost"].sum()), "n": int(o["n"].sum()),
                  "formula_pct": loss_formula(K, rate * d) * 100, "dur_mean_s": d}
    return res


def combined(q, b, wq, wb):
    """静かな場面と戦いの場面を時間の割合 wq:wb で合わせた、消える割合（%）"""
    return (wq * q["lost"] + wb * b["lost"]) / (wq * q["n"] + wb * b["n"]) * 100


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    shares = {"1:1": (1, 1), "2:1": (2, 1), "1:2": (1, 2)}
    lims = {k: avg_limit(*v) for k, v in shares.items()}
    K_avg = lims["1:1"]
    K_b = int(round_half_up(B_RATE * DUR_MEAN, 0))
    K_15 = int(round_half_up(K_avg * 1.5, 0))
    grid = sorted(set(range(8, 81, 8)) | set(lims.values()) | {K_b, K_15})

    Q = make_field(rate=Q_RATE)
    q = run(Q, Q_RATE, grid)
    del Q
    B = make_field(rate=B_RATE)
    b = run(B, B_RATE, grid)
    del B

    main_ = {"limit_avg": K_avg, "limit_battle": K_b, "limit_1p5x": K_15,
             "avg_offered_formula": (Q_RATE + B_RATE) / 2 * DUR_MEAN,
             "quiet_dur_mean_s": q[K_avg]["dur_mean_s"], "battle_dur_mean_s": b[K_avg]["dur_mean_s"]}
    for name, K in (("avg", K_avg), ("battle", K_b), ("x1p5", K_15)):
        main_[name] = {"limit": K, "battle_loss_pct": b[K]["loss_pct"], "quiet_loss_pct": q[K]["loss_pct"],
                       "both_loss_pct": combined(q[K], b[K], 1, 1),
                       "battle_formula_pct": b[K]["formula_pct"], "quiet_formula_pct": q[K]["formula_pct"],
                       "quiet_lost_total": q[K]["lost"], "battle_lost_total": b[K]["lost"]}
    main_["battle_n_total"] = b[K_avg]["n"]
    main_["quiet_n_total"] = q[K_avg]["n"]
    main_["share_of_lost_from_battle_pct_avg"] = b[K_avg]["lost"] / (b[K_avg]["lost"] + q[K_avg]["lost"]) * 100
    out["main"] = main_

    tshare = []
    for k, (wq, wb) in shares.items():
        K = lims[k]
        tshare.append({"time_quiet_to_battle": k, "avg_offered_formula": (wq * Q_RATE + wb * B_RATE) / (wq + wb) * DUR_MEAN,
                       "limit": K, "battle_loss_pct": b[K]["loss_pct"], "quiet_loss_pct": q[K]["loss_pct"],
                       "both_loss_pct": combined(q[K], b[K], wq, wb)})
    out["time_share"] = tshare
    with open(RES / "time_share.csv", "w") as f:
        f.write("time_quiet_to_battle,avg_offered_formula,limit,battle_loss_pct,quiet_loss_pct,both_loss_pct\n")
        for r in tshare:
            f.write(f"{r['time_quiet_to_battle']},{r['avg_offered_formula']:.4f},{r['limit']},{r['battle_loss_pct']:.6f},"
                    f"{r['quiet_loss_pct']:.6f},{r['both_loss_pct']:.6f}\n")
    with open(RES / "by_limit.csv", "w") as f:
        f.write("limit,battle_loss_pct,battle_formula_pct,quiet_loss_pct,quiet_formula_pct,both_1to1_loss_pct\n")
        for K in grid:
            f.write(f"{K},{b[K]['loss_pct']:.6f},{b[K]['formula_pct']:.6f},{q[K]['loss_pct']:.6f},{q[K]['formula_pct']:.6f},"
                    f"{combined(q[K], b[K], 1, 1):.6f}\n")

    rob = []
    for k in (1, 2, 3):
        s = NO * 100 + k
        G = make_field(seed=s, rate=Q_RATE)
        gq = run(G, Q_RATE, (K_avg, K_b))
        del G
        G = make_field(seed=s, rate=B_RATE)
        gb = run(G, B_RATE, (K_avg, K_b))
        del G
        for K in (K_avg, K_b):
            rob.append({"seed": s, "limit": K, "battle_loss_pct": gb[K]["loss_pct"], "quiet_loss_pct": gq[K]["loss_pct"],
                        "both_loss_pct": combined(gq[K], gb[K], 1, 1)})
    out["refield"] = rob
    with open(RES / "refield.csv", "w") as f:
        f.write("seed,limit,battle_loss_pct,quiet_loss_pct,both_loss_pct\n")
        for r in rob:
            f.write(f"{r['seed']},{r['limit']},{r['battle_loss_pct']:.6f},{r['quiet_loss_pct']:.6f},{r['both_loss_pct']:.6f}\n")
    with open(DATA / "avg_vs_battle_limit.csv", "w") as f:
        f.write("limit,scene,loss_pct\n")
        for K in (K_avg, K_15, K_b):
            f.write(f"{K},quiet,{q[K]['loss_pct']:.6f}\n{K},battle,{b[K]['loss_pct']:.6f}\n{K},both_1to1,{combined(q[K], b[K], 1, 1):.6f}\n")

    # 図1：上限34 と64 での静かな場面・戦いの場面・合わせた値
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cases = [(K_avg, f"上限{K_avg}\n（2つの平均で決めた）"), (K_15, f"上限{K_15}\n（平均の1.5倍）"), (K_b, f"上限{K_b}\n（戦いの場面の平均）")]
    x = np.arange(3)
    vb = [b[K]["loss_pct"] for K, _ in cases]
    vq = [q[K]["loss_pct"] for K, _ in cases]
    vc = [combined(q[K], b[K], 1, 1) for K, _ in cases]
    ax.bar(x - 0.27, vq, 0.27, color=GREEN, label="静かな場面（1秒に5）")
    ax.bar(x, vb, 0.27, color=BLUE, label="戦いの場面（1秒に80）")
    ax.bar(x + 0.27, vc, 0.27, color=LIGHT, edgecolor=BLUE, label="2つを合わせて（同じ時間ずつ）")
    for i in range(3):
        ax.text(x[i] - 0.27, vq[i] + 1, f"{vq[i]:.3f}", ha="center", fontsize=7.5, color=GREEN)
        ax.text(x[i], vb[i] + 1, f"{vb[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.27, vc[i] + 1, f"{vc[i]:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cases], fontsize=9)
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, 60)
    ax.set_title("平均で決めた上限34では、戦いの場面の音の半分近くが消える")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a2675_avg_vs_battle.png", SRC + "を1秒に5・80 に縮めた場。新しい音を鳴らさない決まり", y=-0.03)

    # 図2：上限ごとの曲線（戦いの場面・静かな場面）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(grid, [b[K]["loss_pct"] for K in grid], "o-", ms=3.5, color=BLUE, label="戦いの場面（1秒に80）")
    ax.plot(grid, [b[K]["formula_pct"] for K in grid], "--", color=ORANGE, label="式（戦いの場面）")
    ax.plot(grid, [q[K]["loss_pct"] for K in grid], "o-", ms=3.5, color=GREEN, label="静かな場面（1秒に5）")
    for K, lab in ((K_avg, "34"), (K_b, "64")):
        ax.axvline(K, color=GRAY, lw=1, ls=":")
        ax.text(K + 0.8, 55, f"上限{lab}", fontsize=9, color=INK)
    ax.set_xlabel("同時に鳴らせる数の上限")
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("静かな場面は上限16 からほぼ消えず、戦いの場面は上限64 でも9%あまり消える", fontsize=12)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a2675_by_limit.png", SRC + "を1秒に5・80 に縮めた場", y=-0.03)

    # 図3：時間の割合を変えると平均で決めた上限と戦いの場面の消える割合が変わる
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lab = {"2:1": "静か2：戦い1", "1:1": "静か1：戦い1", "1:2": "静か1：戦い2"}
    order = ["2:1", "1:1", "1:2"]
    tb = {r["time_quiet_to_battle"]: r for r in tshare}
    x = np.arange(3)
    vb = [tb[k]["battle_loss_pct"] for k in order]
    vc = [tb[k]["both_loss_pct"] for k in order]
    ax.bar(x - 0.2, vb, 0.4, color=BLUE, label="戦いの場面")
    ax.bar(x + 0.2, vc, 0.4, color=LIGHT, edgecolor=BLUE, label="合わせて（その時間の割合で）")
    for i, k in enumerate(order):
        ax.text(i - 0.2, vb[i] + 1, f"{vb[i]:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, vc[i] + 1, f"{vc[i]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab[k]}\n→ 上限{tb[k]['limit']}" for k in order])
    ax.set_ylabel("鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, 80)
    ax.set_title("平均で決めた上限は、置いた時間の割合しだいで24〜44に動く")
    ax.legend(frameon=False)
    save(fig, "a2675_time_share.png", SRC + "。時間の割合は作成者が置いた値", y=-0.03)

    run_sec = round(time.time() - t0, 1)
    with open(RES / "a2675_main.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(json.dumps(tshare, ensure_ascii=False, indent=1))
    print(json.dumps(rob, ensure_ascii=False))
    print("field all_equal", out["field_check"]["all_equal"], "sec", run_sec)


if __name__ == "__main__":
    main()
