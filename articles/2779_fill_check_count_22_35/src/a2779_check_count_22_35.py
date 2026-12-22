"""2779 答えを全部数えて「1つ」と確かめるのにかかる計算の回数は、手がかり22個の盤と35個の盤とで何倍違うのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚を消せるだけ消し、途中の手がかり22個の盤（そこまで消せた39枚だけ）と35個の盤（1,000枚）で、
答えを全部数えて1つと確かめる計算の回数（数字を仮に置いた回数）を数え、平均どうしと中央値どうしで比べる。
場面の種（2779）は、盤を作り直す確かめ（seed 277901〜277905）にだけ使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, unique_rate, count_solutions, ladder, field_check, round_half_up, q_inv,
                    R_OF, C_OF, B_OF, ALL, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2779）。企画165の共通の場、乱数 seed 2769"
KS = (22, 23, 25, 28, 30, 35)
SEEDS = [2779 * 100 + k for k in range(1, 6)]


def conv(o):
    if isinstance(o, dict):
        return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return round_half_up(o, 6)
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.4f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def fmt(x, nd):
    return f"{round_half_up(x, nd):,.{nd}f}"


def ladder_quick(b):
    """共通の場の ladder と同じ消し方（消す順の後ろから1マスずつ）を、確かめ方だけ軽くしたもの。
    消す前の答えは1つなので、消したマスに元の数字と違う数字を置いて答えが1つも見つからなければ、答えは1つのまま。
    返り値は (snaps, min_k)。場の盤1〜200 で ladder と同じになることを main で確かめる"""
    p = b["grid"][:]; snaps = {81: p[:]}; k = 81
    row = [ALL] * 9; col = [ALL] * 9; box = [ALL] * 9       # 置いてある数字
    for i in b["order"][::-1]:
        v = p[i]; bit = 1 << (v - 1); r, c, x = R_OF[i], C_OF[i], B_OF[i]
        row[r] ^= bit; col[c] ^= bit; box[x] ^= bit
        other = ALL & ~(row[r] | col[c] | box[x] | bit); ok = True
        while other and ok:
            m = other & -other; other ^= m; p[i] = m.bit_length()
            ok = count_solutions(p, 1)[0] == 0
        if ok:
            p[i] = 0; k -= 1; snaps[k] = p[:]
        else:
            p[i] = v; row[r] |= bit; col[c] |= bit; box[x] |= bit
    return snaps, k


def nodes(p):
    n, c = count_solutions(p, 2)
    assert n == 1
    return c


def summ(x):
    x = np.asarray(x)
    return {"boards": len(x), "mean": float(x.mean()), "median": float(np.median(x)), "min": int(x.min()),
            "q10": int(q_inv(x, .1)), "q90": int(q_inv(x, .9)), "max": int(x.max())}


def ratio(a, b):
    return {"n22": len(a), "n35": len(b), "mean22": float(np.mean(a)), "mean35": float(np.mean(b)), "median22": float(np.median(a)),
            "median35": float(np.median(b)), "ratio_mean": float(np.mean(a) / np.mean(b)), "ratio_median": float(np.median(a) / np.median(b))}


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    LAD = [ladder(b) for b in B]
    out["ladder_quick_same_first200"] = all(ladder_quick(b) == (sn, mk) for b, (sn, mk, _) in zip(B[:200], LAD))
    assert out["ladder_quick_same_first200"]
    print("ladder", round(time.time() - t0, 1))

    # ---- 個数ごとの計算の回数 ----
    N = {k: {j: nodes(sn[k]) for j, (sn, _, _) in enumerate(LAD) if k in sn} for k in KS}
    J22 = sorted(N[22])                                     # 22個まで消せた盤
    rows = []
    for k in KS:
        s = summ(list(N[k].values())); e = 81 - k
        same = summ([N[k][j] for j in J22])
        rows.append({"clues": k, "empty_cells": e, **s, "at_floor_pct": 100 * float(np.mean(np.array(list(N[k].values())) == e)),
                     "same39_mean": same["mean"], "same39_median": same["median"]})
    out["by_clues"] = rows
    a = np.array([N[22][j] for j in J22]); b35 = np.array(list(N[35].values()))
    out["main"] = ratio(a, b35)
    # 平均を引っぱる1枚
    top = int(a.argmax()); rest = np.delete(a, top)
    out["largest_board"] = {"board": J22[top] + 1, "count": int(a[top]), "share_of_total_pct": 100 * float(a[top] / a.sum()), "total": int(a.sum()),
                            "second": int(np.sort(a)[-2]), "boards_above_mean": int((a > a.mean()).sum()),
                            "without": ratio(rest, b35)}
    # 22個まで消せた39枚だけで35個を数える（選ばれ方の確かめ）
    same35 = [N[35][j] for j in J22]
    r = [N[22][j] / N[35][j] for j in J22]
    out["same39"] = {**ratio(a, same35), "per_board_ratio_median": float(np.median(r)), "per_board_ratio_min": min(r), "per_board_ratio_max": max(r)}
    # でたらめに35個残して答えが1つの盤
    jr = unique_rate(B, puzzle_random, 35)[1]
    out["random35_unique"] = summ([nodes(puzzle_random(B[j], 35)) for j in jr])

    # ---- 調べる順を変える（盤のほうを書きかえて同じ計算にかける） ----
    def flip_digit(p):                                      # 数字 d を 10−d に：大きい数字から試すのと同じ
        return [10 - v if v else 0 for v in p]

    def flip_cell(p):                                       # マスの並びを逆に：同じ候補の数なら後ろのマスを選ぶのと同じ
        return p[::-1]
    var = [{"variant": "数字を小さい順・前のマスから（主）", **out["main"]}]
    for name, f in [("数字を大きい順", flip_digit), ("同じ候補の数なら後ろのマスから", flip_cell), ("両方", lambda p: flip_cell(flip_digit(p)))]:
        x = [nodes(f(LAD[j][0][22])) for j in J22]; y = [nodes(f(sn[35])) for sn, _, _ in LAD]
        var.append({"variant": name, **ratio(x, y), "max22": max(x), "same_board_as_max": int(np.argmax(x)) == top})
    var[0].update({"max22": int(a.max()), "same_board_as_max": True})
    out["search_order"] = var
    print("order", round(time.time() - t0, 1))

    # ---- 盤を作り直す ----
    rob = [{"seed": 2769, **out["main"], "max22": int(a.max())}]
    for s in SEEDS:
        x = []; y = []
        for b in make_field(seed=s):
            sn, _ = ladder_quick(b); y.append(nodes(sn[35]))
            if 22 in sn:
                x.append(nodes(sn[22]))
        rob.append({"seed": s, **ratio(x, y), "max22": max(x)})
        print(s, round(time.time() - t0, 1))
    out["remake"] = {"rows": rob, **{f"{k}_{f.__name__}": f(q[k] for q in rob[1:]) for k in ("ratio_mean", "ratio_median", "n22") for f in (min, max)}}

    with open(RES / "a2779_main.json", "w", encoding="utf-8") as f:
        json.dump(conv(out), f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_clues.csv", rows)
    wcsv(RES / "search_order.csv", var)
    wcsv(RES / "remake.csv", rob)
    wcsv(DATA / "boards_22.csv", [{"board": j + 1, **{f"count_{k}": N[k][j] for k in KS}} for j in J22])
    wcsv(DATA / "boards_35.csv", [{"board": j + 1, "min_clues": LAD[j][1], "count_35": N[35][j]} for j in range(len(B))])

    # ---- 図1：平均と中央値 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    M = out["main"]
    for ax, k1, k2, rr, t in [(axes[0], "mean22", "mean35", "ratio_mean", "平均どうし"), (axes[1], "median22", "median35", "ratio_median", "中央値どうし")]:
        ax.bar([0, 1], [M[k1], M[k2]], color=[ORANGE, BLUE], width=0.55)
        for i, v in enumerate((M[k1], M[k2])):
            ax.text(i, v + 35, fmt(v, 2 if k1 == "mean22" else 0) + "回", ha="center", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"22個（{M['n22']}枚）", f"35個（{M['n35']:,}枚）"])
        ax.set_ylim(0, 2500); ax.set_ylabel("計算の回数（回）"); ax.set_title(f"{t}：{fmt(M[rr], 2)}倍")
    fig.suptitle("答えが1つと確かめる計算の回数は、比べ方で倍率が変わる", y=1.0)
    fig.tight_layout()
    save(fig, "a2779_mean_median.png", SRC, y=-0.02)

    # ---- 図2：22個の39枚を1枚ずつ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    z = np.sort(a)
    ax.bar(np.arange(1, len(z) + 1), z, color=[LIGHT] * (len(z) - 1) + [ORANGE], width=0.8)
    ax.axhline(a.mean(), color=INK, lw=1.3); ax.text(1, a.mean() + 200, f"平均 {fmt(a.mean(), 1)}回", fontsize=9.5)
    ax.axhline(np.median(a), color=BLUE, lw=1.3, ls="--"); ax.text(1, np.median(a) + 200, f"中央値 {fmt(np.median(a), 0)}回", fontsize=9.5, color=BLUE)
    ax.text(len(z) - 0.8, z[-1], f"最大の1枚 {z[-1]:,}回\n（39枚の合計の{fmt(out['largest_board']['share_of_total_pct'], 1)}%）", ha="right", va="top", fontsize=9.5)
    ax.set_xlabel("22個まで消せた39枚（計算の回数の少ない順）"); ax.set_ylabel("計算の回数（回）"); ax.set_xlim(0, 40.5); ax.set_ylim(0, 15500)
    ax.set_title("22個の盤は39枚だけで、少ない枚数の大きな値が平均を引き上げる")
    save(fig, "a2779_boards22.png", SRC, y=-0.03)

    # ---- 図3：個数ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(KS, [q["mean"] for q in rows], "o-", color=ORANGE, lw=2, label="平均（その個数まで消せた盤）")
    ax.plot(KS, [q["median"] for q in rows], "o-", color=BLUE, lw=2, label="中央値（同じ）")
    ax.plot(KS, [q["empty_cells"] for q in rows], ":", color=GRAY, lw=2, label="下限＝空きマスの数（作りどおり）")
    ax.set_yscale("log"); ax.set_yticks([50, 100, 200, 500, 1000, 2000]); ax.set_yticklabels(["50", "100", "200", "500", "1,000", "2,000"]); ax.minorticks_off()
    ax.set_ylim(35, 3500); ax.set_xticks(KS); ax.set_xticklabels([f"{q['clues']}個\n{q['boards']:,}枚" for q in rows], fontsize=9)
    ax.set_xlabel("手がかりの個数と、その個数まで消せた盤の枚数"); ax.set_ylabel("計算の回数（回、目盛りは倍々に縮めた）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("手がかりが少ないほど、平均が中央値から離れる")
    save(fig, "a2779_by_clues.png", SRC, y=-0.03)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
