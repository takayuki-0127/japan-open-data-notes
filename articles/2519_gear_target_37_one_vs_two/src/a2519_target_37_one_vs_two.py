"""2519 目標の比1:3.7に対して、1段のいちばん近い組と2段のいちばん近い組では、ずれはそれぞれ何%なのか？（歯車）

企画144の共通の場（場の種2517）の手持ち20種で、1段（380組）・2段（29,070組）・3段（775,200組）の全部の組から、
ずれ＝|r−3.7|÷3.7 がいちばん小さい組を取る。
確かめ：目標を2.5・3.0・4.2・5.5・7.3 に変える、手持ちを作り直す5通り（make_field(seed=251901〜251905)）。
乱数は手持ちの選び方だけ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, trains, dev, field_check, FIELD_EXPECTED, TARGET, TARGET_NUM, TARGET_DEN,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2519）"
TARGETS = [(37, 10), (5, 2), (3, 1), (21, 5), (11, 2), (73, 10)]   # 3.7・2.5・3.0・4.2・5.5・7.3（分数で持つ）


def best(t, tn, td):
    """分数の目標 tn/td にいちばん近い組。ずれは整数の差で比べてから小数にする（同じずれの組の数も数える）"""
    # |num/den − tn/td| ÷ (tn/td) = |num·td − den·tn| ÷ (den·tn)
    diff = np.abs(t["num"] * td - t["den"] * tn)
    rel = diff / (t["den"] * tn)
    k = int(np.argmin(rel))
    # 同じずれ（分数として等しい）の組を数える
    tie = np.where((diff * t["den"][k]) == (diff[k] * t["den"]))[0]
    same = int(len(tie))
    ties = [{"drv": [int(x) for x in t["drv"][i]], "dvn": [int(x) for x in t["dvn"][i]], "num": int(t["num"][i]), "den": int(t["den"][i]),
             "r": float(t["r"][i])} for i in tie[:5]]
    exact = int((diff == 0).sum())
    return dict(drv=[int(x) for x in t["drv"][k]], dvn=[int(x) for x in t["dvn"][k]], num=int(t["num"][k]), den=int(t["den"][k]),
                r=float(t["r"][k]), dev=float(rel[k]), n_same_best=same, ties=ties, n_exact=exact,
                n_within_1pct=int((rel <= 0.01 + 1e-15).sum()))


def run(hand):
    ts = {s: trains(hand, s) for s in (1, 2, 3)}
    return {f"{tn}/{td}": {s: best(ts[s], tn, td) for s in (1, 2, 3)} for tn, td in TARGETS}, ts


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    F = make_field()
    res, ts = run(F["hand"])
    m = res[f"{TARGET_NUM}/{TARGET_DEN}"]
    main_res = {"target": TARGET, "n_combos": {s: len(ts[s]["r"]) for s in (1, 2, 3)},
                "best": m,
                "dev_pct": {s: 100 * m[s]["dev"] for s in (1, 2, 3)},
                "times_1_over_2": m[1]["dev"] / m[2]["dev"], "times_2_over_3": m[2]["dev"] / m[3]["dev"],
                "float_check_same_as_fraction": {s: bool(abs(float(dev(ts[s]["r"]).min()) - m[s]["dev"]) < 1e-12) for s in (1, 2, 3)}}
    # 1段：近い順に5組（約した値が同じ組はまとめない）
    d1 = dev(ts[1]["r"]); o = np.argsort(d1, kind="stable")[:6]
    main_res["one_stage_top"] = [{"drv": int(ts[1]["drv"][i, 0]), "dvn": int(ts[1]["dvn"][i, 0]), "r": float(ts[1]["r"][i]),
                                  "dev_pct": float(100 * d1[i])} for i in o]
    d2 = dev(ts[2]["r"]); o2 = np.argsort(d2, kind="stable")[:5]
    main_res["two_stage_top"] = [{"drv": [int(x) for x in ts[2]["drv"][i]], "dvn": [int(x) for x in ts[2]["dvn"][i]],
                                  "r": float(ts[2]["r"][i]), "dev_pct": float(100 * d2[i])} for i in o2]

    targets = []
    for key, v in res.items():
        tn, td = map(int, key.split("/"))
        targets.append({"target": tn / td, "dev1_pct": 100 * v[1]["dev"], "dev2_pct": 100 * v[2]["dev"], "dev3_pct": 100 * v[3]["dev"],
                        "best1": f"{v[1]['drv'][0]}→{v[1]['dvn'][0]}", "r1": v[1]["r"],
                        "best2": f"{'・'.join(map(str, v[2]['drv']))}→{'・'.join(map(str, v[2]['dvn']))}", "r2": v[2]["r"],
                        "n_exact1": v[1]["n_exact"], "n_exact2": v[2]["n_exact"], "n_exact3": v[3]["n_exact"],
                        "n_within1pct_1": v[1]["n_within_1pct"], "n_within1pct_2": v[2]["n_within_1pct"]})

    robust = [{"seed": 2517, "dev1_pct": 100 * m[1]["dev"], "dev2_pct": 100 * m[2]["dev"], "dev3_pct": 100 * m[3]["dev"],
               "times_1_over_2": m[1]["dev"] / m[2]["dev"], "best1": f"{m[1]['drv'][0]}→{m[1]['dvn'][0]}"}]
    for k in range(1, 6):
        sd = 2519 * 100 + k
        Fx = make_field(seed=sd); hx = Fx["hand"]
        bx = {s: best(trains(hx, s), TARGET_NUM, TARGET_DEN) for s in (1, 2, 3)}
        robust.append({"seed": sd, "dev1_pct": 100 * bx[1]["dev"], "dev2_pct": 100 * bx[2]["dev"], "dev3_pct": 100 * bx[3]["dev"],
                       "times_1_over_2": bx[1]["dev"] / bx[2]["dev"] if bx[2]["dev"] > 0 else None,
                       "best1": f"{bx[1]['drv'][0]}→{bx[1]['dvn'][0]}"})
    main_res["targets"] = targets
    main_res["robust_seeds"] = robust

    out = {"field_check": fc, "main": main_res}
    with open(RES / "a2519_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "targets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(targets[0].keys())); w.writeheader(); w.writerows(targets)
    with open(RES / "robust_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(robust[0].keys())); w.writeheader(); w.writerows(robust)
    # data：1:3.4〜1:4.0 にある1段・2段の比（図2のもと）
    with open(DATA / "ratios_near_target.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stages", "drive", "driven", "r", "dev_pct"])
        for s in (1, 2):
            t = ts[s]; mk = (t["r"] >= 3.4) & (t["r"] <= 4.0)
            for i in np.where(mk)[0]:
                w.writerow([s, "・".join(map(str, t["drv"][i])), "・".join(map(str, t["dvn"][i])), repr(float(t["r"][i])), repr(float(100 * dev(t["r"][i])))])

    # 図1：段の数といちばん近い組のずれ
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    dv = [100 * m[s]["dev"] for s in (1, 2, 3)]
    ax.bar(range(3), dv, color=[BLUE, ORANGE, GREEN], width=0.6)
    labs = [f"1段（{len(ts[1]['r']):,}組）\n{m[1]['drv'][0]}→{m[1]['dvn'][0]}",
            f"2段（{len(ts[2]['r']):,}組）\n{'・'.join(map(str, m[2]['drv']))}→{'・'.join(map(str, m[2]['dvn']))}",
            f"3段（{len(ts[3]['r']):,}組）\n{'・'.join(map(str, m[3]['drv']))}→{'・'.join(map(str, m[3]['dvn']))}"]
    for i, v in enumerate(dv):
        ax.text(i, v * 1.25, f"{v:.4g}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_yscale("log"); ax.set_ylim(5e-5, 20)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); ax.set_yticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("1:3.7 からのずれ（割合の目盛り）")
    ax.set_title("1:3.7 にいちばん近い組のずれ（回す側→回される側の歯の数）")
    save(fig, "a2519_best_by_stage.png", SRC, y=-0.04)

    # 図2：1:3.4〜1:4.0 にある比（1段・2段）
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.0), sharex=True)
    for ax, s, col in ((axes[0], 1, BLUE), (axes[1], 2, ORANGE)):
        t = ts[s]; mk = (t["r"] >= 3.4) & (t["r"] <= 4.0)
        ax.vlines(t["r"][mk], 0, 1, color=col, lw=1.0 if s == 1 else 0.3)
        ax.axvline(TARGET, color=INK, lw=1.2, ls="--")
        ax.set_yticks([]); ax.set_ylim(0, 1); ax.spines["left"].set_visible(False)
        ax.text(0.005, 1.04, f"{s}段：この範囲の組 {int(mk.sum()):,}（いちばん近い r＝{m[s]['r']:.6f}、ずれ {100*m[s]['dev']:.4g}%）",
                transform=ax.transAxes, fontsize=9.5, va="bottom")
    axes[1].set_xlim(3.4, 4.0); axes[1].set_xlabel("比 r（破線が目標の 3.7）")
    fig.suptitle("目標 1:3.7 のまわりの比", y=1.02)
    fig.tight_layout()
    save(fig, "a2519_near_target.png", SRC, y=-0.03)

    # 図3：目標を変えたとき
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(targets)); wd = 0.26
    floor = 3e-5
    for j, (k, col, nm) in enumerate((("dev1_pct", BLUE, "1段"), ("dev2_pct", ORANGE, "2段"), ("dev3_pct", GREEN, "3段"))):
        vals = [r[k] for r in targets]
        ax.bar(x + (j - 1) * wd, [v if v > 0 else np.nan for v in vals], wd, color=col, label=nm)
        for xi, v in zip(x, vals):
            if v == 0:
                ax.text(xi + (j - 1) * wd, floor * 1.3, "0", ha="center", va="bottom", fontsize=8, color=col)
    ax.set_yscale("log"); ax.set_ylim(floor * 0.8, 1000)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); ax.set_yticklabels(["0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%"])
    ax.set_xticks(x); ax.set_xticklabels([f"1:{r['target']:g}" for r in targets])
    ax.set_ylabel("いちばん近い組のずれ（割合の目盛り）")
    ax.set_xlabel("目標の比（「0」はぴったり作れる組があり、ずれが0 なので棒を描いていない）")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("目標を変えたときのいちばん近い組のずれ")
    save(fig, "a2519_targets.png", SRC, y=-0.04)

    print(json.dumps({"dev_pct": main_res["dev_pct"], "times12": main_res["times_1_over_2"], "times23": main_res["times_2_over_3"],
                      "float": main_res["float_check_same_as_fraction"]}, ensure_ascii=False))
    for s in (1, 2, 3): print(s, m[s])
    print("top1", main_res["one_stage_top"]); print("top2", main_res["two_stage_top"])
    for r in targets: print(r)
    for r in robust: print(r)
    print("all_equal", fc["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
