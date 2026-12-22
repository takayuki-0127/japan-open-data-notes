"""2829 1〜9から重複ありで選んだ4つの数の495組のうち、10を作れる組は何組で、何%なのか？（数を作るパズル）

共通の場の495組を全部数え上げる。確かめに、数の範囲を1〜6・7・8・10・12 に変え、
別の道の総当たり（6,561通りの並び×64×5）と、作れない組の式を文字にして計算する総当たりと照らす。乱数は使わない。
"""
import csv
import json
import time
from fractions import Fraction
from itertools import permutations, product
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2829）。全部の組・式の数え上げ（乱数は使わない）"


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
    S = {g: values(g) for g in G}
    good = [g for g in G if (10, 1) in S[g]]; bad = [g for g in G if (10, 1) not in S[g]]
    KIND = {"1111": "全部違う", "211": "同じ2つが1組", "22": "同じ2つが2組", "31": "同じ3つ", "4": "4つ同じ"}
    kind = lambda g: KIND["".join(map(str, sorted(Counter(g).values(), reverse=True)))]

    # 別の道1：表の総当たり（495組全部）
    hit = np.zeros(6561, dtype=np.int64)
    for P, (n, d, ok, _), o in all_written():
        hit += ok & (n == 10 * d)
    H = Counter()
    for p, h in zip(P.tolist(), hit.tolist()):
        H[tuple(sorted(p))] += h
    same_makes = all((H[g] > 0) == ((10, 1) in S[g]) for g in G)
    same_count = all(H[g] == count_written(g) for g in G)

    # 別の道2：作れない組の式を文字にして1つずつ計算
    code = {}
    for o in product(OPS, repeat=3):
        p, q, r = o
        for s in (f"((a{p}b){q}c){r}d", f"(a{p}(b{q}c)){r}d", f"(a{p}b){q}(c{r}d)", f"a{p}((b{q}c){r}d)", f"a{p}(b{q}(c{r}d))"):
            code[s] = compile(s, s, "eval")
    n_text = n_text10 = 0; near = {}
    for g in bad:
        best = None
        for p in sorted(set(permutations(g))):
            env = dict(zip("abcd", map(Fraction, p)))
            for s, c in code.items():
                try:
                    v = eval(c, {"__builtins__": {}}, env)
                except ZeroDivisionError:
                    continue
                n_text += 1; n_text10 += v == 10
                k = (abs(v - 10), v)
                if best is None or k < best:
                    best = k
        near[g] = best[1]

    rng_rows = []
    for hi in (6, 7, 8, 9, 10, 12):
        gs = groups(1, hi); k = sum(makes(g) for g in gs)
        rng_rows.append({"lo": 1, "hi": hi, "groups": len(gs), "makes10": k, "cannot": len(gs) - k, "pct": pct(k, len(gs))})
    nv = [len(S[g]) for g in G]; n30 = [sum((t, 1) in S[g] for t in range(1, 31)) for g in G]
    kc = Counter(map(kind, bad))
    withn = {k: sum(k in g for g in bad) for k in range(1, 10)}
    out["main"] = {"groups": len(G), "makes10": len(good), "cannot": len(bad), "pct": pct(len(good), 495), "cannot_pct": pct(len(bad), 495),
                   "cannot_list": [name(g) for g in bad], "cannot_by_kind": {k: kc.get(k, 0) for k in KIND.values()},
                   "cannot_with_number": withn}
    out["range"] = rng_rows
    out["values"] = {"mean_values_per_group": float(np.mean(nv)), "min": [name(G[int(np.argmin(nv))]), min(nv)], "max": [name(G[int(np.argmax(nv))]), max(nv)],
                     "mean_int_1_30": float(np.mean(n30)), "groups_all_1_30": sum(k == 30 for k in n30)}
    out["check"] = {"table_makes_same_495": same_makes, "table_count_same_495": same_count, "table_total_formulas": 6561 * 320, "table_hits10": int(hit.sum()),
                    "text_formulas_cannot48": n_text, "text_hits10_cannot48": n_text10}
    wcsv(RES / "cannot_48.csv", [{"group": name(g), "kind": kind(g), "sum": sum(g), "n_values": len(S[g]),
                                  "nearest_to_10": str(near[g])} for g in bad])
    wcsv(RES / "by_range.csv", rng_rows)
    wcsv(DATA / "groups_495.csv", [{"group": name(g), "kind": kind(g), "makes10": int((10, 1) in S[g]), "n_values": a, "n_int_1_30": b} for g, a, b in zip(G, nv, n30)])

    # 図1：いちばん小さい数×いちばん大きい数ごとの、作れない組の数
    M = np.zeros((9, 9), int); T = np.zeros((9, 9), int)
    for g in G:
        T[g[0] - 1, g[3] - 1] += 1; M[g[0] - 1, g[3] - 1] += (10, 1) not in S[g]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    show = np.where(T > 0, M / np.maximum(T, 1) * 100, np.nan)
    im = ax.imshow(show, cmap="Oranges", vmin=0, vmax=100, origin="lower")
    for i in range(9):
        for j in range(9):
            if T[i, j]:
                ax.text(j, i, f"{M[i, j]}/{T[i, j]}", ha="center", va="center", fontsize=9, color="white" if show[i, j] > 60 else INK)
    ax.set_xticks(range(9)); ax.set_xticklabels(range(1, 10)); ax.set_yticks(range(9)); ax.set_yticklabels(range(1, 10))
    ax.set_xlabel("4つの数のうちいちばん大きい数"); ax.set_ylabel("4つの数のうちいちばん小さい数")
    ax.set_title(f"10を作れない{len(bad)}組のある所（作れない組／全部の組）")
    fig.colorbar(im, ax=ax, shrink=0.8, label="作れない組の割合（%）")
    save(fig, "a2829_cannot_map.png", SRC, y=0.02)

    # 図2：数の範囲
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(rng_rows))
    ax.bar(x, [r["pct"] for r in rng_rows], color=[BLUE if r["hi"] == 9 else LIGHT for r in rng_rows], width=0.6)
    for i, r in enumerate(rng_rows):
        ax.text(i, r["pct"] + 1.5, f"{r['pct']:.4f}%\n{r['groups']:,}組中{r['makes10']:,}", ha="center", fontsize=8.5)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"1〜{r['hi']}" for r in rng_rows]); ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("4つの数を選ぶ範囲"); ax.set_ylabel("10を作れる組の割合（%）")
    ax.set_title("数の範囲を変えても、10を作れる組は9割前後")
    save(fig, "a2829_by_range.png", SRC, y=-0.03)

    # 図3：1組で作れる1〜30 の整数の数
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist([[b for g, b in zip(G, n30) if (10, 1) in S[g]], [b for g, b in zip(G, n30) if (10, 1) not in S[g]]],
            bins=np.arange(-0.5, 31.5), stacked=True, color=[BLUE, ORANGE], label=[f"10を作れる{len(good)}組", f"10を作れない{len(bad)}組"])
    ax.set_xlabel("1〜30 の整数のうち、その組で作れる数の個数"); ax.set_ylabel("組の数"); ax.set_xlim(0, 31)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"1組で作れる1〜30 の整数は平均{np.mean(n30):.4f}個")
    save(fig, "a2829_int_1_30.png", SRC, y=-0.03)
    with open(RES / "a2829_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
