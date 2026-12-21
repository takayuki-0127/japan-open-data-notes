"""2520 3段のそれぞれで目標の比の3乗根にいちばん近い組を選んで重ねると、全部の組を調べたいちばん近い組より、ずれは何倍大きいのか？（歯車）

企画144の共通の場（場の種2517）の手持ち20種。段ごとに選ぶ決め方：1段目は380組（回す側・回される側の順を区別した2枚）から
3.7^(1/3) にいちばん近い組、2段目・3段目はそれまでに使った歯車を除いた組から同じく選ぶ（同じ歯車を2度使わない）。
全部調べる決め方：3段の775,200組から 1:3.7 にいちばん近い組。
確かめ：2段で平方根に近い組を2つ重ねる、各種を何枚でも使えるとき（同じ組を3回重ねる）、目標を2.5・3.0・4.2・5.5・7.3 に変える、
手持ちを作り直す5通り（make_field(seed=252001〜252005)）。乱数は手持ちの選び方だけ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stage_pairs, trains, dev, field_check, FIELD_EXPECTED, TARGET,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2520）"
TARGETS = [3.7, 2.5, 3.0, 4.2, 5.5, 7.3]


def greedy(hand, target, stages):
    """段ごとに target^(1/stages) にいちばん近い組を選ぶ（使った歯車は除く）。同じ近さの組が複数あれば先の組（数え上げの順）"""
    a, b = stage_pairs(hand); rr = b / a
    st = target ** (1 / stages)
    used = set(); chosen = []
    for s in range(stages):
        ok = np.array([(int(x) not in used) and (int(y) not in used) for x, y in zip(a, b)])
        d = np.where(ok, np.abs(rr - st), np.inf)
        k = int(np.argmin(d))
        n_tie = int(np.isclose(d, d[k], rtol=0, atol=1e-12).sum())
        chosen.append({"drv": int(a[k]), "dvn": int(b[k]), "r": float(rr[k]), "stage_dev_pct": float(100 * abs(rr[k] - st) / st),
                       "n_tie": n_tie})
        used |= {int(a[k]), int(b[k])}
    r = float(np.prod([c["r"] for c in chosen]))
    order = np.argsort(np.abs(rr - st), kind="stable")
    pos = {(int(a[i]), int(b[i])): n + 1 for n, i in enumerate(order)}
    for c in chosen:
        c["rank_among_380"] = pos[(c["drv"], c["dvn"])]
    return {"stage_target": st, "chosen": chosen, "r": r, "dev": float(dev(r, target))}


def exhaustive(t, target):
    d = dev(t["r"], target); k = int(np.argmin(d))
    return {"drv": [int(x) for x in t["drv"][k]], "dvn": [int(x) for x in t["dvn"][k]], "r": float(t["r"][k]), "dev": float(d[k])}


def unlimited_same(hand, target, stages):
    """各種を何枚でも使えるとき：段ごとの目標にいちばん近い1組を stages 回重ねる"""
    a, b = stage_pairs(hand); rr = b / a
    st = target ** (1 / stages); k = int(np.argmin(np.abs(rr - st)))
    r = float(rr[k] ** stages)
    return {"drv": int(a[k]), "dvn": int(b[k]), "r_stage": float(rr[k]), "r": r, "dev": float(dev(r, target))}


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    F = make_field(); h = F["hand"]
    t2, t3 = trains(h, 2), trains(h, 3)

    g3 = greedy(h, TARGET, 3); e3 = exhaustive(t3, TARGET)
    g2 = greedy(h, TARGET, 2); e2 = exhaustive(t2, TARGET)
    u3 = unlimited_same(h, TARGET, 3)
    # 全部調べた3段のずれの順位で、段ごとに選んだ組（の比）より近い組はいくつあるか
    n_better3 = int((dev(t3["r"]) < g3["dev"] - 1e-15).sum())
    n_better2 = int((dev(t2["r"]) < g2["dev"] - 1e-15).sum())

    main_res = {
        "cube_root": TARGET ** (1 / 3),
        "greedy3": g3, "exhaustive3": e3, "times3": g3["dev"] / e3["dev"], "diff3_pct_point": 100 * (g3["dev"] - e3["dev"]),
        "n_combos3_closer_than_greedy": n_better3, "n_combos3": len(t3["r"]),
        "greedy2_sqrt": g2, "exhaustive2": e2, "times2": g2["dev"] / e2["dev"],
        "n_combos2_closer_than_greedy": n_better2, "n_combos2": len(t2["r"]),
        "unlimited_same3": u3, "unlimited_times_vs_exhaustive": u3["dev"] / e3["dev"],
    }
    targets = []
    for tg in TARGETS:
        g = greedy(h, tg, 3); e = exhaustive(t3, tg)
        targets.append({"target": tg, "greedy_dev_pct": 100 * g["dev"], "exhaustive_dev_pct": 100 * e["dev"],
                        "times": (g["dev"] / e["dev"]) if e["dev"] > 0 else None,
                        "greedy_pairs": " ".join(f"{c['drv']}→{c['dvn']}" for c in g["chosen"]), "greedy_r": g["r"], "exhaustive_r": e["r"]})
    main_res["targets"] = targets

    robust = [{"seed": 2517, "greedy_dev_pct": 100 * g3["dev"], "exhaustive_dev_pct": 100 * e3["dev"], "times": main_res["times3"],
               "greedy2_dev_pct": 100 * g2["dev"], "exhaustive2_dev_pct": 100 * e2["dev"], "times2": main_res["times2"]}]
    for k in range(1, 6):
        sd = 2520 * 100 + k
        hx = make_field(seed=sd)["hand"]
        gx = greedy(hx, TARGET, 3); ex = exhaustive(trains(hx, 3), TARGET)
        gx2 = greedy(hx, TARGET, 2); ex2 = exhaustive(trains(hx, 2), TARGET)
        robust.append({"seed": sd, "greedy_dev_pct": 100 * gx["dev"], "exhaustive_dev_pct": 100 * ex["dev"],
                       "times": gx["dev"] / ex["dev"] if ex["dev"] > 0 else None,
                       "greedy2_dev_pct": 100 * gx2["dev"], "exhaustive2_dev_pct": 100 * ex2["dev"],
                       "times2": gx2["dev"] / ex2["dev"] if ex2["dev"] > 0 else None})
    main_res["robust_seeds"] = robust

    out = {"field_check": fc, "main": main_res}
    with open(RES / "a2520_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "targets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(targets[0].keys())); w.writeheader(); w.writerows(targets)
    with open(RES / "robust_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(robust[0].keys())); w.writeheader(); w.writerows(robust)
    # data：1段の380組のうち、3乗根に近い順に20組（図2のもと）
    a, b = stage_pairs(h); rr = b / a; o = np.argsort(np.abs(rr - main_res["cube_root"]), kind="stable")[:20]
    used_sets = [set(), {g3["chosen"][0]["drv"], g3["chosen"][0]["dvn"]},
                 {g3["chosen"][0]["drv"], g3["chosen"][0]["dvn"], g3["chosen"][1]["drv"], g3["chosen"][1]["dvn"]}]
    with open(DATA / "pairs_near_cuberoot.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["rank", "drive", "driven", "r", "abs_diff_from_cuberoot", "chosen_stage"])
        for n, i in enumerate(o, 1):
            cs = next((s + 1 for s, c in enumerate(g3["chosen"]) if c["drv"] == int(a[i]) and c["dvn"] == int(b[i])), "")
            w.writerow([n, int(a[i]), int(b[i]), repr(float(rr[i])), repr(float(abs(rr[i] - main_res["cube_root"]))), cs])

    # 図1：段ごとに選ぶ決め方と全部調べる決め方
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    vals = [100 * g2["dev"], 100 * e2["dev"], 100 * g3["dev"], 100 * e3["dev"], 100 * u3["dev"]]
    cols = [ORANGE, BLUE, ORANGE, BLUE, GRAY]
    labs = ["2段\n段ごとに選ぶ", "2段\n全部調べる", "3段\n段ごとに選ぶ", "3段\n全部調べる", "3段・何枚でも\n同じ組を3回"]
    ax.bar(range(5), vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f"{v:.4g}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_yscale("log"); ax.set_ylim(5e-5, 20)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); ax.set_yticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("1:3.7 からのずれ（割合の目盛り）")
    ax.set_title(f"3段：段ごとに選ぶと {100*g3['dev']:.3f}%、全部調べると {100*e3['dev']:.5f}%（{main_res['times3']:,.0f}倍）", fontsize=12)
    save(fig, "a2520_greedy_vs_exhaustive.png", SRC, y=-0.04)

    # 図2：段ごとに選んだ組の比と3乗根（3乗根に近い順の20組）
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    cr = main_res["cube_root"]
    for n, i in enumerate(o):
        cs = next((s + 1 for s, c in enumerate(g3["chosen"]) if c["drv"] == int(a[i]) and c["dvn"] == int(b[i])), None)
        ax.scatter(rr[i], n, s=46 if cs else 30, color=ORANGE if cs else BLUE, zorder=3)
        lab = f"{int(a[i])}→{int(b[i])}（{rr[i]:.4f}）" + (f"　{cs}段目に選んだ" if cs else "")
        ax.text(rr[i] + 0.002, n, lab, va="center", ha="left", fontsize=8.5, color=ORANGE if cs else INK,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=1.0), zorder=4)
    ax.axvline(cr, color=INK, ls="--", lw=1.1, zorder=1)
    ax.text(cr + 0.002, -1.3, f"破線：3乗根 {cr:.6f}", ha="left", va="center", fontsize=9)
    ax.set_ylim(len(o) - 0.3, -2.2); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(1.45, 1.70)
    ax.set_xlabel("1段の比 r（上から3乗根に近い順の20組。回す側→回される側）")
    ax.set_title("段ごとに、使っていない歯車の組から3乗根にいちばん近い組を選ぶ")
    save(fig, "a2520_stage_picks.png", SRC, y=-0.03)

    # 図3：目標を変えたとき
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(targets)); wd = 0.36
    gv = [r["greedy_dev_pct"] for r in targets]; ev = [r["exhaustive_dev_pct"] for r in targets]
    ax.bar(x - wd / 2, gv, wd, color=ORANGE, label="段ごとに選ぶ（3段）")
    ax.bar(x + wd / 2, [v if v > 0 else np.nan for v in ev], wd, color=BLUE, label="全部調べる（3段）")
    for xi, r in zip(x, targets):
        if r["exhaustive_dev_pct"] == 0:
            ax.text(xi + wd / 2, 1.3e-4, "0", ha="center", va="bottom", fontsize=9, color=BLUE)
        else:
            ax.text(xi, max(r["greedy_dev_pct"], r["exhaustive_dev_pct"]) * 1.4, f"{r['times']:,.0f}倍", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 100)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); ax.set_yticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.set_xticks(x); ax.set_xticklabels([f"1:{r['target']:g}" for r in targets])
    ax.set_ylabel("目標からのずれ（割合の目盛り）")
    ax.set_xlabel("目標の比（「0」は全部調べるとぴったり作れて、何倍かは出ない）")
    ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.set_title("目標を変えたときの、段ごとに選ぶ決め方と全部調べる決め方")
    save(fig, "a2520_targets.png", SRC, y=-0.04)

    print("cube", main_res["cube_root"]); print("g3", g3); print("e3", e3, "times", main_res["times3"], "better", n_better3)
    print("g2", g2); print("e2", e2, "times2", main_res["times2"], "better2", n_better2); print("u3", u3)
    for r in targets: print(r)
    for r in robust: print(r)
    print("all_equal", fc["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
