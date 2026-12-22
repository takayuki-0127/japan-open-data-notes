"""2832 目標を1〜30にすると、作れる組の割合がいちばん高い目標といちばん低い目標はいくつで、何%ずつなのか？（数を作るパズル）

目標 t＝1〜30 ごとに、495組のうち t を作れる組を数え上げる。確かめに、割り算なし、目標0と31〜60、
1〜10・1〜20・1〜30 を全部作れる組を数え、約数の数と並べ、別の道の総当たりと照らす。乱数は使わない。
"""
import csv
import json
import time
from fractions import Fraction
from itertools import permutations, product
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2832）。全部の組・式の数え上げ（乱数は使わない）"


def name(g):
    return "・".join(map(str, g))


def pct(a, b):
    return round_half_up(a / b * 100, 4)


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def all_written():
    """別の道の総当たり：1〜9 の並び6,561通り×計算64通り×計算する順5通りを、整数の分子・分母の表で全部計算する。
    返り値は式ごとの（並びの番号、分子、分母、使えるか、途中がどれも整数か、計算の3つ）"""
    P = np.array(list(product(range(1, 10), repeat=4)), dtype=np.int64)
    one = np.ones(len(P), dtype=np.int64)

    def cal(x, op, y):
        (a, b, ok1, in1), (c, d, ok2, in2) = x, y
        if op == "+": n, m = a * d + c * b, b * d
        elif op == "-": n, m = a * d - c * b, b * d
        elif op == "*": n, m = a * c, b * d
        else: n, m = a * d, b * c
        ok = ok1 & ok2 & (m != 0)
        m = np.where(ok, m, 1)
        return n, m, ok, in1 & in2 & (n % m == 0)

    yes = np.ones(len(P), dtype=bool)
    v = [(P[:, i], one, yes, yes) for i in range(4)]
    for o in product(OPS, repeat=3):
        p, q, r = o; a, b, c, d = v
        ab, bc, cd = cal(a, p, b), cal(b, q, c), cal(c, r, d)
        for z in (cal(cal(ab, q, c), r, d), cal(cal(a, p, bc), r, d), cal(ab, q, cd),
                  cal(a, p, cal(bc, r, d)), cal(a, p, cal(b, q, cd))):
            yield P, z, o


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    G = groups()
    S = {g: values(g) for g in G}; N = {g: values(g, ops="+-*") for g in G}
    ndiv = lambda t: sum(t % k == 0 for k in range(1, t + 1)) if t else None
    r = {t: sum((t, 1) in S[g] for g in G) for t in range(0, 61)}
    q = {t: sum((t, 1) in N[g] for g in G) for t in range(0, 61)}
    T = range(1, 31)
    rows = [{"target": t, "makes": r[t], "pct": pct(r[t], 495), "rank_from_top": 1 + sum(r[u] > r[t] for u in T), "makes_no_division": q[t], "pct_no_division": pct(q[t], 495),
             "n_divisors": ndiv(t)} for t in T]
    best = max(T, key=lambda t: r[t]); worst = min(T, key=lambda t: r[t])
    qb, qw = max(q[t] for t in T), min(q[t] for t in T)
    both = lambda t: (r[t - 1] + r[t + 1]) / 2
    nb = [{"target": t, "n_divisors": ndiv(t), "gap_points": (r[t] - both(t)) / 495 * 100} for t in range(2, 30)]
    grp = []
    for lb, f in (("2個（素数）", lambda k: k == 2), ("3〜4個", lambda k: 3 <= k <= 4), ("5個以上", lambda k: k >= 5)):
        z = [x for x in nb if f(x["n_divisors"])]
        grp.append({"n_divisors": lb, "targets": " ".join(str(x["target"]) for x in z), "n_targets": len(z), "mean_gap_points": round_half_up(float(np.mean([x["gap_points"] for x in z])), 4),
                    "higher_than_neighbours": sum(x["gap_points"] > 0 for x in z)})
    allk = {k: [g for g in G if all((t, 1) in S[g] for t in range(1, k + 1))] for k in (10, 20, 30)}

    # 別の道：表の総当たり（目標0〜60、割り算あり・なし）
    key = [tuple(sorted(p)) for p in product(range(1, 10), repeat=4)]
    m1 = np.zeros((61, 6561), bool); m2 = np.zeros((61, 6561), bool)
    for P, (n, d, ok, _), o in all_written():
        a, b = np.divmod(n, d); i = np.nonzero(ok & (b == 0) & (a >= 0) & (a <= 60))[0]
        m1[a[i], i] = True
        if "/" not in o:
            m2[a[i], i] = True
    cnt = lambda m: len({k for k, z in zip(key, m) if z})
    same = all(cnt(m1[t]) == r[t] and cnt(m2[t]) == q[t] for t in range(61))

    band = lambda a, b: pct(sum(r[t] for t in range(a, b + 1)), 495 * (b - a + 1))
    far = range(31, 61); fb = max(far, key=lambda t: r[t]); fw = min(far, key=lambda t: r[t])
    out["main"] = {"groups": 495, "best": {"target": best, "makes": r[best], "cannot": 495 - r[best], "pct": pct(r[best], 495)}, "worst": {"target": worst, "makes": r[worst], "cannot": 495 - r[worst], "pct": pct(r[worst], 495)},
                   "gap_points": pct(r[best] - r[worst], 495), "best_unique": sum(r[t] == r[best] for t in T) == 1, "worst_unique": sum(r[t] == r[worst] for t in T) == 1,
                   "target10": rows[9], "mean_pct_1_10": band(1, 10), "mean_pct_11_20": band(11, 20), "mean_pct_21_30": band(21, 30), "mean_pct_1_30": band(1, 30),
                   "cannot_make_best": [name(g) for g in G if (best, 1) not in S[g]],
                   "steps_up_1_30": sum(r[t + 1] > r[t] for t in range(1, 30)), "steps_down_1_30": sum(r[t + 1] < r[t] for t in range(1, 30))}
    out["no_division"] = {"best": [[t for t in T if q[t] == qb], qb, pct(qb, 495)], "worst": [[t for t in T if q[t] == qw], qw, pct(qw, 495)], "target2": q[2], "target2_pct": pct(q[2], 495)}
    out["outside"] = {"target0": [r[0], pct(r[0], 495)], "31_60_best": [fb, r[fb], pct(r[fb], 495)], "31_60_worst": [fw, r[fw], pct(r[fw], 495)], "mean_pct_31_60": band(31, 60)}
    out["all_targets"] = {f"1_to_{k}": {"groups": len(v), "pct": pct(len(v), 495)} for k, v in allk.items()}
    out["all_1_30_groups"] = [name(g) for g in allk[30]]
    out["neighbour_gap_by_divisors"] = grp
    out["check"] = {"table_same_0_60_with_and_without_division": bool(same)}
    wcsv(RES / "by_target_1_30.csv", rows)
    wcsv(RES / "by_target_0_60.csv", [{"target": t, "makes": r[t], "pct": pct(r[t], 495), "makes_no_division": q[t], "pct_no_division": pct(q[t], 495)} for t in range(61)])
    wcsv(RES / "neighbour_gap.csv", [{**x, "gap_points": round_half_up(x["gap_points"], 4)} for x in nb])
    wcsv(DATA / "groups_495.csv", [{"group": name(g), "n_targets_1_30": sum((t, 1) in S[g] for t in T), "makes": " ".join(str(t) for t in range(61) if (t, 1) in S[g])} for g in G])

    # 図1：目標1〜30
    fig, ax = plt.subplots(figsize=(10, 4.6))
    v = [x["pct"] for x in rows]
    ax.bar(T, v, color=[BLUE if t == best else ORANGE if t == worst else LIGHT for t in T], width=0.72)
    for t, z in zip(T, v):
        ax.text(t, z + 1.2, f"{round_half_up(z, 1):.1f}", ha="center", fontsize=7.8)
    ax.set_xticks(list(T)); ax.tick_params(axis="x", labelsize=9); ax.set_xlim(0.3, 30.7); ax.set_ylim(0, 108)
    ax.set_xlabel("目標の数"); ax.set_ylabel("作れる組の割合（%、495組のうち）")
    ax.set_title(f"いちばん高いのは目標{best}の{pct(r[best], 495):.4f}%、いちばん低いのは目標{worst}の{pct(r[worst], 495):.4f}%")
    save(fig, "a2832_by_target.png", SRC, y=-0.03)

    # 図2：0〜60、割り算あり・なし
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    ax.plot(range(61), [r[t] / 4.95 for t in range(61)], "-o", ms=3.5, color=BLUE, label="4つの計算")
    ax.plot(range(61), [q[t] / 4.95 for t in range(61)], "-o", ms=3, color=GRAY, label="割り算を使わない")
    ax.axvspan(0.5, 30.5, color=LIGHT, alpha=0.25, lw=0); ax.text(1, 3, "主な範囲（1〜30）", fontsize=9, color=INK)
    for t in (24, 36, 48):
        ax.annotate(str(t), (t, r[t] / 4.95), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set_xlim(-1, 61); ax.set_ylim(0, 108); ax.set_xticks(range(0, 61, 5)); ax.set_xlabel("目標の数"); ax.set_ylabel("作れる組の割合（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("目標が大きいほど減る向きだが、なめらかには下がらない")
    save(fig, "a2832_0_to_60.png", SRC, y=-0.03)

    # 図3：前後の目標との差と約数の数
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    cl = lambda k: ORANGE if k == 2 else GRAY if k <= 4 else BLUE
    ax.bar([x["target"] for x in nb], [x["gap_points"] for x in nb], color=[cl(x["n_divisors"]) for x in nb], width=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    for c, lb in ((ORANGE, "約数2個（素数）"), (GRAY, "約数3〜4個"), (BLUE, "約数5個以上")):
        ax.bar([0], [0], color=c, label=lb)
    ax.set_xlim(1.2, 29.8); ax.set_xticks(range(2, 30)); ax.tick_params(axis="x", labelsize=8.5); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlabel("目標の数"); ax.set_ylabel("1つ前と1つ後の目標の平均との差（ポイント）")
    ax.set_title("約数の多い目標は、前後の目標より作れる組が多い")
    save(fig, "a2832_neighbour_gap.png", SRC, y=-0.03)
    with open(RES / "a2832_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
