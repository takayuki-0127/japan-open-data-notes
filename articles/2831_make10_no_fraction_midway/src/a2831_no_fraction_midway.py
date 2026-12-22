"""2831 途中で分数になる計算を許さないと、10を作れる組は何組減り、分数を通らないと作れない組はいくつあるのか？（数を作るパズル）

10を作れる447組のうち、1回ごとの計算の結果がどれも整数の式だけでは10を作れない組を数え上げる（減る組＝分数を通らないと作れない組。決まりの作りから同じ数）。
確かめに、目標1〜30、分数を通る式の数（まとめない・まとめる）を数え、別の道の総当たりと照らす。乱数は使わない。
"""
import csv
import json
import time
from fractions import Fraction
from itertools import permutations, product
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2831）。全部の組・式の数え上げ（乱数は使わない）"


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
    good = [g for g in G if makes(g)]
    lost = [g for g in good if not makes(g, frac=False)]
    wr = {g: count_written(g) for g in good}; wi = {g: count_written(g, frac=False) for g in good}

    def node(form):
        """まとめた式の値と、どの順に計算しても途中が分数になるか（足し引き・掛け割りのまとまりの値のどれかが整数でないか）"""
        s, k = form
        if k[0] == "n":
            return Fraction(k[1]), False
        v = Fraction(0 if k[0] == "s" else 1); fr = False
        for e, f in k[1]:
            x, y = node((1, f)); fr |= y
            v = v + e * x if k[0] == "s" else (v * x if e > 0 else v / x)
        return s * v, fr or v.denominator != 1

    A = {g: answers(g) for g in good}
    Z = {g: [node(f) for f in A[g]] for g in good}
    val_ok = all(v == 10 for g in good for v, _ in Z[g])
    must = {g: sum(fr for _, fr in Z[g]) for g in good}          # どの順でも分数になる、まとめた式の数
    all_must = [g for g in good if must[g] == len(A[g])]

    by_t = []
    for t in range(1, 31):
        a = [g for g in G if makes(g, t)]; b = [g for g in a if not makes(g, t, frac=False)]
        by_t.append({"target": t, "makes": len(a), "need_fraction": len(b), "left": len(a) - len(b), "pct_of_makes": pct(len(b), len(a)), "groups": " ".join(name(g) for g in b)})

    # 別の道：表の総当たり（分数を通る式の数と、目標1〜30 で作れる組）
    tot = {g: 0 for g in G}; inte = {g: 0 for g in G}
    key = [tuple(sorted(p)) for p in product(range(1, 10), repeat=4)]
    mk = np.zeros((31, 6561), bool); mi = np.zeros((31, 6561), bool)
    c1 = np.zeros(6561, int); c2 = np.zeros(6561, int)
    for P, (n, d, ok, it), o in all_written():
        q, r = np.divmod(n, d); w = ok & (r == 0) & (q >= 1) & (q <= 30); i = np.nonzero(w)[0]
        mk[q[i], i] = True; j = i[it[i]]; mi[q[j], j] = True
        h = ok & (n == 10 * d); c1 += h; c2 += h & it
    for k, x, y in zip(key, c1.tolist(), c2.tolist()):
        tot[k] += x; inte[k] += y
    same_count = all(tot[g] == wr.get(g, 0) and inte[g] == wi.get(g, 0) for g in G)
    same_t = all(len({k for k, z in zip(key, mk[t]) if z}) == r["makes"] and len({k for k, z in zip(key, mi[t]) if z}) == r["left"] for t, r in zip(range(1, 31), by_t))

    ws, wn = sum(wr.values()), sum(wi.values())
    na, nm = sum(map(len, A.values())), sum(must.values())
    some = sum(wi[g] < wr[g] for g in good)
    out["main"] = {"groups": 495, "makes10": len(good), "lost": len(lost), "left": len(good) - len(lost), "need_fraction": len(all_must),
                   "lost_equals_need_fraction": lost == all_must, "lost_pct_of_makes": pct(len(lost), len(good)),
                   "makes10_pct_of_495": pct(len(good), 495), "left_pct_of_495": pct(len(good) - len(lost), 495),
                   "lost_groups": [{"group": name(g), "answers": [text(f) for f in A[g]], "written": wr[g]} for g in lost]}
    out["written"] = {"total": ws, "integers_only": wn, "through_fraction": ws - wn, "through_fraction_pct": pct(ws - wn, ws),
                      "groups_with_some_fraction_formula": some, "groups_with_some_pct_of_makes": pct(some, len(good))}
    out["merged"] = {"total": na, "fraction_in_any_order": nm, "fraction_in_any_order_pct": pct(nm, na), "groups_with_some": sum(v > 0 for v in must.values())}
    lo = min(r["need_fraction"] for r in by_t); hi = max(r["need_fraction"] for r in by_t)
    out["targets_1_30"] = {"min": [lo, [r["target"] for r in by_t if r["need_fraction"] == lo]], "max": [hi, [r["target"] for r in by_t if r["need_fraction"] == hi]],
                           "sum": sum(r["need_fraction"] for r in by_t), "mean": float(np.mean([r["need_fraction"] for r in by_t]))}
    out["check"] = {"table_written_same_495": bool(same_count), "table_targets_same": bool(same_t), "merged_values_all_10": bool(val_ok)}
    wcsv(RES / "by_target.csv", by_t)
    wcsv(RES / "need_fraction_4.csv", [{"group": name(g), "answer": text(A[g][0]), "answers": len(A[g]), "written": wr[g]} for g in lost])
    wcsv(DATA / "groups_447.csv", [{"group": name(g), "written": wr[g], "written_integers_only": wi[g], "answers": len(A[g]), "answers_fraction_in_any_order": must[g]} for g in good])

    # 図1：組で見るか式で見るか
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    rows = [(f"組（{len(good)}組）\n分数を通らないと作れない", len(lost) / len(good) * 100, f"{len(lost)}組（{pct(len(lost), len(good)):.4f}%）", ORANGE),
            (f"まとめた式（{na:,}通り）\nどの順でも分数を通る", nm / na * 100, f"{nm:,}通り（{pct(nm, na):.4f}%）", BLUE),
            (f"まとめない式（{ws:,}通り）\n途中で分数を通る", (ws - wn) / ws * 100, f"{ws - wn:,}通り（{pct(ws - wn, ws):.4f}%）", BLUE)]
    for y, (lb, v, tx, c) in enumerate(rows):
        ax.barh(y, v, color=c, height=0.5); ax.text(v + 0.15, y, tx, va="center", fontsize=9.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=9); ax.set_xlim(0, max(r[1] for r in rows) * 1.35)
    ax.set_xlabel("それぞれの全体に占める割合（%）"); ax.set_title("分数を通る式はあっても、分数でしか作れない組は少ない（目標10）", fontsize=12)
    save(fig, "a2831_groups_vs_formulas.png", SRC, y=-0.05)

    # 図2：目標1〜30
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    v = [r["need_fraction"] for r in by_t]
    ax.bar(range(1, 31), v, color=[ORANGE if t == 10 else LIGHT for t in range(1, 31)], width=0.7)
    for t, z in zip(range(1, 31), v):
        ax.text(t, z + 0.2, str(z), ha="center", fontsize=8.5)
    ax.set_xticks(range(1, 31)); ax.tick_params(axis="x", labelsize=8.5); ax.set_ylim(0, max(v) + 2); ax.set_yticks(range(0, max(v) + 2, 3)); ax.set_xlim(0.3, 30.7)
    ax.set_xlabel("目標の数"); ax.set_ylabel("分数を通らないと作れない組の数")
    ax.set_title(f"目標1〜30 では{lo}〜{hi}組")
    save(fig, "a2831_by_target.png", SRC, y=-0.03)

    # 図3：組ごとの、分数を通る式の割合
    s = np.array([(wr[g] - wi[g]) / wr[g] * 100 for g in good])
    edges = [0, 1e-9, 10, 20, 30, 40, 50, 100 - 1e-9, 101]; lab = ["0%", "0%超\n10%未満", "10〜20%", "20〜30%", "30〜40%", "40〜50%", "50%以上\n100%未満", "100%"]
    c = np.histogram(s, bins=edges)[0]
    out["share_by_group"] = {k.replace("\n", ""): int(z) for k, z in zip(lab, c)}
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar(range(8), c, color=[LIGHT] + [BLUE] * 6 + [ORANGE], width=0.65)
    for i, z in enumerate(c):
        ax.text(i, z + 3, f"{z}組", ha="center", fontsize=9)
    ax.set_xticks(range(8)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, max(c) * 1.12)
    ax.set_xlabel("その組の10になる式のうち、途中で分数を通る式の割合（まとめない数え方、下の端を含む）"); ax.set_ylabel(f"組の数（10を作れる{len(good)}組）")
    ax.set_title("分数を通る式だけの組（100%）が、許さないと作れなくなる組")
    save(fig, "a2831_share_by_group.png", SRC, y=-0.04)
    with open(RES / "a2831_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
