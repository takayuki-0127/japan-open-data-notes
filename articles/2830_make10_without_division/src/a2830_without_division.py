"""2830 割り算を使えないと、10を作れる組は何組減るのか？（数を作るパズル）

10を作れる447組のうち、足す・引く・掛けるの3つだけでは10を作れない組を数え上げる。
確かめに、ほかの1つの計算を外した場合と、目標 6・12・20・24 も数え、別の道の総当たりと照らす。乱数は使わない。
"""
import csv
import json
import time
from fractions import Fraction
from itertools import permutations, product
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2830）。全部の組・式の数え上げ（乱数は使わない）"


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
    OPN = {"+": "足す", "-": "引く", "*": "掛ける", "/": "割る"}
    TS = (6, 10, 12, 20, 24)
    good = [g for g in G if makes(g)]
    lost = {o: [g for g in good if not makes(g, ops=OPS.replace(o, ""))] for o in OPS}
    L = lost["/"]
    dist = lambda gs: sum(len(set(g)) == 4 for g in gs)
    needfrac = [g for g in good if not makes(g, frac=False)]
    wr = {g: count_written(g) for g in good}; wn = {g: count_written(g, ops="+-*") for g in good}
    tg = []
    for t in TS:
        a = [g for g in G if makes(g, t)]
        for o in OPS:
            b = sum(not makes(g, t, ops=OPS.replace(o, "")) for g in a)
            tg.append({"target": t, "removed": OPN[o], "makes_all_ops": len(a), "lost": b, "left": len(a) - b, "lost_pct_of_makes": pct(b, len(a)), "left_pct_of_495": pct(len(a) - b, 495)})

    # 別の道：表の総当たりで、目標と外す計算ごとに作れるかを照らす
    hit = {(t, o): np.zeros(6561, bool) for t in TS for o in ("",) + tuple(OPS)}
    for P, (n, d, ok, _), ops3 in all_written():
        for t in TS:
            m = ok & (n == t * d)
            for o in ("",) + tuple(OPS):
                if o not in ops3 or o == "":
                    hit[t, o] |= m
    key = [tuple(sorted(p)) for p in P.tolist()]
    same = True
    for (t, o), h in hit.items():
        made = {k for k, z in zip(key, h) if z}
        same &= made == {g for g in G if makes(g, t, ops=OPS.replace(o, "") if o else OPS)}

    # 1つの組で、外すと作れなくなる計算はいくつあるか
    need_n = Counter(sum(g in set(lost[o]) for o in OPS) for g in good)

    def same_div(form):
        """式の中に、同じ数どうしの割り算（7÷7 など、1を作る使い方）があるか"""
        k = form[1]
        if k[0] == "n":
            return False
        up = {f for e, f in k[1] if e > 0 and f[0] == "n"}; dn = {f for e, f in k[1] if e < 0 and f[0] == "n"}
        return (k[0] == "p" and bool(up & dn)) or any(same_div((1, f)) for _, f in k[1])

    ex = []
    for g in L:
        A = answers(g); ex.append({"group": name(g), "distinct": int(len(set(g)) == 4), "written": wr[g], "answers": len(A), "example": text(A[0]), "need_fraction": int(g in needfrac), "same_number_division": int(any(same_div(f) for f in A))})
    out["main"] = {"groups": 495, "makes10": len(good), "makes10_pct": pct(len(good), 495), "lost": len(L), "left": len(good) - len(L),
                   "lost_pct_of_makes": pct(len(L), len(good)), "left_pct_of_495": pct(len(good) - len(L), 495), "drop_points_of_495": pct(len(L), 495),
                   "lost_need_fraction": sum(g in needfrac for g in L), "lost_with_same_number_division": sum(x["same_number_division"] for x in ex), "lost_exact_division_only": sum(g not in needfrac for g in L),
                   "need_fraction_all_in_lost": all(g in L for g in needfrac),
                   "distinct_makes": dist(good), "distinct_lost": dist(L), "distinct_lost_pct": pct(dist(L), dist(good)),
                   "repeat_makes": len(good) - dist(good), "repeat_lost": len(L) - dist(L), "repeat_lost_pct": pct(len(L) - dist(L), len(good) - dist(good))}
    out["remove_one_op_target10"] = {OPN[o]: {"lost": len(lost[o]), "left": len(good) - len(lost[o]), "lost_pct_of_makes": pct(len(lost[o]), len(good))} for o in OPS}
    out["number_of_ops_needed_target10"] = {str(k): need_n.get(k, 0) for k in range(5)}
    out["targets"] = tg
    ws, ns = sum(wr.values()), sum(wn.values())
    out["written"] = {"total": ws, "without_division": ns, "with_division": ws - ns, "with_division_pct": pct(ws - ns, ws)}
    out["check"] = {"table_same_all_targets_and_ops": bool(same), "examples_all_have_division": all(has_div(f) for g in L for f in answers(g))}
    wcsv(RES / "lost_94.csv", ex)
    wcsv(RES / "by_target_and_op.csv", tg)
    wcsv(DATA / "groups_447.csv", [{"group": name(g), **{f"needs_{k}": int(g in set(lost[o])) for o, k in zip(OPS, ("add", "sub", "mul", "div"))}, "written": wr[g], "written_no_division": wn[g]} for g in good])

    # 図1：495組の内わけ
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for y, parts in ((1, [(len(good), BLUE, "10を作れる"), (495 - len(good), LIGHT, "作れない")]),
                     (0, [(len(good) - len(L), BLUE, None), (len(L), ORANGE, "割り算がないと作れなくなる"), (495 - len(good), LIGHT, None)])):
        x = 0
        for v, c, lb in parts:
            ax.barh(y, v, left=x, color=c, height=0.55, label=lb); ax.text(x + v / 2, y, f"{v}組", ha="center", va="center", color="white" if c != LIGHT else INK, fontsize=10); x += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["割り算を使えない", "4つの計算を使える"]); ax.set_xlim(0, 495); ax.set_xlabel("組の数（全部で495組）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.22))
    ax.set_title(f"割り算を使えないと{len(good)}組が{len(good) - len(L)}組に減る（目標10）")
    save(fig, "a2830_groups_lost.png", SRC, y=-0.16)

    # 図2：外す計算ごと
    fig, ax = plt.subplots(figsize=(8, 4.2))
    od = sorted(OPS, key=lambda o: -len(lost[o]))
    v = [len(lost[o]) for o in od]
    ax.bar(range(4), v, color=[ORANGE if o == "/" else LIGHT for o in od], width=0.55)
    for i, z in enumerate(v):
        ax.text(i, z + 2, f"{z}組（{pct(z, len(good)):.4f}%）", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"「{OPN[o]}」を外す" for o in od]); ax.set_ylim(0, max(v) * 1.15)
    ax.set_ylabel(f"10を作れなくなる組の数（{len(good)}組のうち）"); ax.set_title("いちばん多く減るのは引き算を外したとき（目標10）")
    save(fig, "a2830_by_op.png", SRC, y=-0.03)

    # 図3：目標ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    cols = {"足す": GREEN, "引く": BLUE, "掛ける": GRAY, "割る": ORANGE}
    for k, o in enumerate(OPS):
        r = [z for z in tg if z["removed"] == OPN[o]]
        xs = np.arange(len(TS)) + (k - 1.5) * 0.2
        ax.bar(xs, [z["lost_pct_of_makes"] for z in r], width=0.19, color=cols[OPN[o]], label=f"「{OPN[o]}」を外す")
        for x, z in zip(xs, r):
            ax.text(x, z["lost_pct_of_makes"] + 0.8, str(z["lost"]), ha="center", fontsize=7.5)
    ax.set_xticks(range(len(TS))); ax.set_xticklabels([f"目標{t}\n（{next(z['makes_all_ops'] for z in tg if z['target'] == t)}組）" for t in TS])
    ax.set_ylim(0, max(z["lost_pct_of_makes"] for z in tg) * 1.25)
    ax.set_ylabel("作れなくなる組の割合（%）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("目標を変えたとき（棒の上は組の数、かっこは4つの計算で作れる組）", fontsize=12)
    save(fig, "a2830_by_target.png", SRC, y=-0.04)
    with open(RES / "a2830_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
