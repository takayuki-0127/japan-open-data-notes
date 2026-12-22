"""2780 答えが1つに決まらない盤を捨てて作り直すと、手がかり24個の盤を100枚そろえるのに平均何枚作るのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）。1枚作る＝答えの盤を1枚作り、答えが1つに決まるまま消せるだけ消す。24個まで消せなければ捨てて作り直す。
1,000枚で24個まで消せた割合から、100枚そろうまでに作る枚数を数える（並べかえ1,000回、種2780）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, unique_rate, count_solutions, ladder, field_check, round_half_up, q_inv,
                    R_OF, C_OF, B_OF, ALL, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2780）。企画165の共通の場、乱数 seed 2769"
NEED = 100
SEEDS = [2780 * 100 + k for k in range(1, 6)]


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


def until(ok, need=NEED):
    """ok の並びで、need 枚目の True が出るまでの枚数（足りなければ None）"""
    pos = np.flatnonzero(ok)
    return int(pos[need - 1] + 1) if len(pos) >= need else None


def summ(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std()), "min": int(x.min()), "q10": int(q_inv(x, .1)), "median": float(np.median(x)),
            "q90": int(q_inv(x, .9)), "max": int(x.max())}


def main():
    t0 = time.time()
    B = make_field(); n = len(B)
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    LAD = [ladder(b) for b in B]
    out["ladder_quick_same_first200"] = all(ladder_quick(b) == (sn, mk) for b, (sn, mk, _) in zip(B[:200], LAD))
    assert out["ladder_quick_same_first200"]
    mins = np.array([mk for _, mk, _ in LAD])
    ok = mins <= 24
    assert all((24 in sn) == bool(o) for (sn, _, _), o in zip(LAD, ok))
    print("ladder", round(time.time() - t0, 1))

    # ---- 主：場の1,000枚の並べかえ（種2780）と、式 ----
    rng = np.random.default_rng(2780)
    need = np.array([until(ok[rng.permutation(n)]) for _ in range(1000)])
    p = float(ok.mean())
    out["main"] = {"boards": n, "reached24": int(ok.sum()), "reached24_pct": 100 * p, "formula_100_over_p": NEED / p,
                   "formula_shuffle": NEED * (n + 1) / (int(ok.sum()) + 1), "field_order": until(ok), "shuffle": summ(need),
                   "discarded_mean": float(need.mean()) - NEED}
    # 並べかえは同じ1,000枚を使い回すので振れが小さい。1枚ごとに独立に p で残る置き方（種2780 の続き）も数える
    ind = np.array([until(rng.random(2000) < p) for _ in range(1000)])
    out["independent"] = {**summ(ind), "formula_sd": float(np.sqrt(NEED * (1 - p)) / p)}

    # ---- 目当ての個数を変える ----
    byk = []
    for k in range(21, 29):
        q = float((mins <= k).mean())
        byk.append({"clues": k, "reached": int((mins <= k).sum()), "reached_pct": 100 * q, "formula_100_over_p": NEED / q, "field_order": until(mins <= k)})
    out["by_target"] = byk
    # ---- でたらめに24個残す作り方 ----
    r24, j24 = unique_rate(B, puzzle_random, 24)
    out["random_removal24"] = {"boards": n, "unique": len(j24), "unique_pct": r24}
    # ---- 選ばれ方：24個まで消せた盤と捨てた盤を、同じ30個の途中の盤で比べる ----
    c30 = np.array([count_solutions(sn[30], 2)[1] for sn, _, _ in LAD])
    out["selection_at_30"] = {"kept": summ(c30[ok]), "discarded": summ(c30[~ok])}
    print("main", round(time.time() - t0, 1))
    # ---- 盤を作り直す ----
    rob = [{"seed": 2769, "reached24_pct": 100 * p, "formula_100_over_p": NEED / p, "field_order": until(ok)}]
    for s in SEEDS:
        o = np.array([ladder_quick(b)[1] <= 24 for b in make_field(seed=s)])
        rob.append({"seed": s, "reached24_pct": 100 * float(o.mean()), "formula_100_over_p": NEED / float(o.mean()), "field_order": until(o)})
        print(s, round(time.time() - t0, 1))
    out["remake"] = {"rows": rob, **{f"{k}_{f.__name__}": f(q[k] for q in rob[1:]) for k in ("reached24_pct", "formula_100_over_p", "field_order") for f in (min, max)}}

    with open(RES / "a2780_main.json", "w", encoding="utf-8") as f:
        json.dump(conv(out), f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_target.csv", byk)
    wcsv(RES / "remake.csv", rob)
    wcsv(DATA / "boards_min_clues.csv", [{"board": j + 1, "min_clues": int(mins[j]), "reached24": int(ok[j]), "count_30": int(c30[j])} for j in range(n)])
    wcsv(DATA / "needed_runs.csv", [{"run": i + 1, "needed_shuffle": int(need[i]), "needed_independent": int(ind[i])} for i in range(1000)])

    # ---- 図1：100枚そろうまでの枚数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(142, 242, 4)
    assert need.min() >= bins[0] and need.max() < bins[-1]
    h = ax.hist(need, bins=bins, color=LIGHT, edgecolor="white")[0]
    ax.set_ylim(0, h.max() * 1.25)
    ax.axvline(need.mean(), color=INK, lw=1.5); ax.text(need.mean() + 1, h.max() * 1.15, f"平均 {fmt(need.mean(), 1)}枚", fontsize=10)
    ax.axvspan(q_inv(need, .1), q_inv(need, .9), color=BLUE, alpha=0.08, lw=0)
    ax.text(q_inv(need, .9) + 1, h.max() * 0.85, f"色の帯は10%点〜90%点\n{q_inv(need, .1)}〜{q_inv(need, .9)}枚", fontsize=9.5)
    ax.set_xlabel("100枚そろうまでに作った枚数"); ax.set_ylabel("回の数（1,000回のうち）")
    ax.set_title("手がかり24個の盤を100枚そろえるまでに作る枚数")
    save(fig, "a2780_needed.png", SRC + "、並べかえは seed 2780", y=-0.03)

    # ---- 図2：目当ての個数ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    s = [q for q in byk if 22 <= q["clues"] <= 27]
    ax.bar([q["clues"] for q in s], [q["reached_pct"] for q in s], color=[ORANGE if q["clues"] == 24 else LIGHT for q in s], width=0.6)
    for q in s:
        ax.text(q["clues"], q["reached_pct"] + 1.5, f"{fmt(q['reached_pct'], 1)}%\n→ {fmt(q['formula_100_over_p'], 1)}枚", ha="center", fontsize=9.5)
    ax.set_xticks([q["clues"] for q in s]); ax.set_xticklabels([f"{q['clues']}個" for q in s]); ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("目当ての手がかりの個数"); ax.set_ylabel("その個数まで消せた盤の割合（%）")
    ax.set_title("目当てを1個減らすごとに、100枚そろえる枚数（矢印の右）が増える")
    save(fig, "a2780_by_target.png", SRC + "。枚数は100÷割合", y=-0.03)

    # ---- 図3：作り直し ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = [q["formula_100_over_p"] for q in rob]
    ax.barh(range(len(rob)), y, color=[ORANGE] + [LIGHT] * 5, height=0.6)
    for i, q in enumerate(rob):
        ax.text(q["formula_100_over_p"] + 2, i, f"{fmt(q['formula_100_over_p'], 1)}枚（{fmt(q['reached24_pct'], 1)}%）", va="center", fontsize=9.5)
    ax.set_yticks(range(len(rob))); ax.set_yticklabels(["主な場"] + [f"作り直し{k}" for k in range(1, 6)]); ax.invert_yaxis()
    ax.set_xlim(0, 240); ax.set_xlabel("100枚そろえるのに作る枚数の平均（100÷24個まで消せた割合）")
    ax.set_title("盤を作り直したときの枚数（かっこ内は24個まで消せた割合）")
    save(fig, "a2780_remake.png", SRC + "、作り直しは seed 278001〜278005", y=-0.03)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
