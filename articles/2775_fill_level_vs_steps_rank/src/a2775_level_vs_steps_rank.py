"""2775 難しさの印を要る手順の段で付けるのと手順の数で付けるのとで、1,000枚の難しさの順位は何枚入れかわるのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769、答えの盤1,000枚）の、消せるだけ消した盤1,000枚。1枚ごとに、決まった手順で解いて
要る手順の段（1〜4）と手順の数を出す。段は4つしかないので、手順の数の多い順に並べて段の枚数と同じ大きさの4組に分け、
段と組が違う盤を「入れかわる盤」とする。段の違う2枚の組のうち手順の数で逆になる組も数える。
確かめ：同じ手順の数の並べ方を逆にする、手順の数から空きマスの数を引いて並べる、手がかり28個の途中の盤、
盤を作り直す（seed 2775×100＋1〜5、500枚ずつ）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, ladder, logic_solve, n_clues, field_check, FIELD_EXPECTED, LEVEL_NAMES,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2775
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画165の共通の場、乱数 seed 2769"
R = lambda x, nd=4: round_half_up(x, nd)
N_RE = 500


def solve_all(boards, puzzles):
    L, S, E = [], [], []
    for b, p in zip(boards, puzzles):
        ok, l, s, v = logic_solve(p); assert ok and v == b["grid"]
        L.append(l); S.append(s); E.append(81 - n_clues(p))
    return np.array(L), np.array(S), np.array(E)


def groups(level, score, later_first=False):
    """score の大きい順に並べ、段の枚数と同じ大きさの4組（4から）に分ける。同じ値は盤の番号の小さい方を上（later_first なら大きい方）"""
    n = len(level); sg = -1 if later_first else 1
    idx = sorted(range(n), key=lambda j: (-score[j], sg * j))
    g = np.zeros(n, int); pos = 0
    for lv in (4, 3, 2, 1):
        c = int((level == lv).sum()); g[idx[pos:pos + c]] = lv; pos += c
    return g


def avg_rank(x):
    """小さい順の順位。同じ値には順位の平均を付ける"""
    u, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(c)
    return (end - (c - 1) / 2)[inv]


def compare(label, L, score, later_first=False):
    g = groups(L, score, later_first)
    dl = np.sign(L[:, None] - L[None, :]); ds = np.sign(score[:, None] - score[None, :])
    up = np.triu(np.ones((len(L), len(L)), bool), 1)
    tot = int(((dl != 0) & up).sum()); rev = int(((dl * ds < 0) & up).sum()); tie = int(((dl != 0) & (ds == 0) & up).sum())
    return {"case": label, "n": len(L), **{f"level{k}": int((L == k).sum()) for k in (1, 2, 3, 4)},
            "moved": int((g != L).sum()), "moved_pct": R((g != L).mean() * 100),
            "pairs_diff_level": tot, "pairs_reversed": rev, "reversed_pct": R(rev / tot * 100), "pairs_tied": tie, "tied_pct": R(tie / tot * 100),
            "rank_corr": R(np.corrcoef(avg_rank(L), avg_rank(score))[0, 1])}, g


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    LAD = [ladder(b) for b in B]
    L, S, E = solve_all(B, [sn[mk] for sn, mk, _ in LAD])
    r0, g0 = compare("場（消せるだけ消した1,000枚）", L, S)
    r1, _ = compare("同じ手順の数は盤の番号の大きい方を上", L, S, later_first=True)
    r2, _ = compare("手順の数−空きマスの数で並べる", L, S - E)
    L28, S28, E28 = solve_all(B, [sn[28] for sn, _, _ in LAD])
    r3, _ = compare("手がかり28個の途中の盤1,000枚", L28, S28)
    rows = [r0, r1, r2, r3]
    for k in range(1, 6):
        sd = NO * 100 + k
        B2 = make_field(seed=sd, n=N_RE); lad = [ladder(b) for b in B2]
        l, s, _ = solve_all(B2, [sn[mk] for sn, mk, _ in lad])
        rows.append(compare(f"作り直し（seed {sd}）", l, s)[0])
    bylev = []
    for lv in (1, 2, 3, 4):
        m = L == lv; s = S[m]; x = s - E[m]
        bylev.append({"level": LEVEL_NAMES[lv], "n": int(m.sum()), "steps_mean": R(s.mean()), "steps_min": int(s.min()), "steps_max": int(s.max()),
                      "empty_mean": R(E[m].mean()), "over_empty_mean": R(x.mean()), "over_empty_min": int(x.min()), "over_empty_max": int(x.max()),
                      "steps_eq_empty": int((x == 0).sum())})
    cross = [{"level": LEVEL_NAMES[a], **{f"group{b}": int(((L == a) & (g0 == b)).sum()) for b in (1, 2, 3, 4)}} for a in (1, 2, 3, 4)]
    low = L <= 3
    # 組の境目の手順の数と、同じ値の枚数
    ss = np.sort(S)[::-1]; cut = []
    pos = 0
    for lv in (4, 3, 2):
        pos += int((L == lv).sum())
        cut.append({"border": f"上から{pos}枚目と{pos + 1}枚目", "steps_above": int(ss[pos - 1]), "steps_below": int(ss[pos]), "boards_same_steps": int((S == ss[pos]).sum())})
    d = g0 - L
    out["main"] = {**r0, "moved_up": int((d > 0).sum()), "moved_down": int((d < 0).sum()), "moved_by_1": int((abs(d) == 1).sum()),
                   "moved_by_2": int((abs(d) == 2).sum()), "moved_by_3": int((abs(d) == 3).sum()),
                   "by_level": bylev, "level_by_group": cross, "borders": cut,
                   "corr_steps_empty_level1to3": R(np.corrcoef(S[low], E[low])[0, 1]), "corr_steps_empty_level4": R(np.corrcoef(S[~low], E[~low])[0, 1]),
                   "n_level1to3": int(low.sum()), "over_empty_le1_level1to3": int(((S - E)[low] <= 1).sum()),
                   "corr_level_empty": R(np.corrcoef(L, E)[0, 1]),
                   "level4_steps_le_max_of_level1to3": int((S[~low] <= S[low].max()).sum())}
    out["clues28"] = {"empty": sorted({int(e) for e in E28}), "steps_by_level": [
        {"level": LEVEL_NAMES[lv], "n": int((L28 == lv).sum()), "mean": R(S28[L28 == lv].mean()), "min": int(S28[L28 == lv].min()), "max": int(S28[L28 == lv].max())}
        for lv in (1, 2, 3, 4)]}
    out["cases"] = rows
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", rows); write_csv(RES / "by_level.csv", bylev); write_csv(RES / "level_by_group.csv", cross)
    write_csv(DATA / "level_steps_per_board.csv", [{"board": j + 1, "clues": int(81 - E[j]), "empty": int(E[j]), "level": int(L[j]), "steps": int(S[j]),
                                                    "group_by_steps": int(g0[j]), "level_28": int(L28[j]), "steps_28": int(S28[j])} for j in range(len(B))])
    figs(L, S, E, cross, rows)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


COL = {1: GREEN, 2: BLUE, 3: GRAY, 4: ORANGE}


def figs(L, S, E, cross, rows):
    # 図1：段と、手順の数で分けた組の重なり
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    M = np.array([[c[f"group{b}"] for b in (1, 2, 3, 4)] for c in cross])
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.5, 3.5)
    for i in range(4):
        for j in range(4):
            col = LIGHT if i == j else ("#f7cdbb" if M[i, j] else "white")
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=col, ec="white", lw=2))
            ax.text(j, i, f"{M[i, j]}枚", ha="center", va="center", fontsize=12, color=INK if M[i, j] else GRAY)
    ax.set_xticks(range(4), ["組1（少ない）", "組2", "組3", "組4（多い）"]); ax.set_yticks(range(4), LEVEL_NAMES[1:])
    ax.set_xlabel("手順の数で分けた組（段と同じ枚数ずつ）"); ax.set_title(f"青は段と組が同じ盤、オレンジは入れかわる盤（{rows[0]['moved']}枚）", fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, f"a{NO}_level_by_group.png", SRC)
    # 図2：空きマスの数と手順の数
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    off = {1: -0.27, 2: -0.09, 3: 0.09, 4: 0.27}
    for lv in (4, 3, 2, 1):
        m = L == lv
        ax.plot(E[m] + off[lv], S[m], "o", color=COL[lv], ms=4, alpha=0.55 if lv != 1 else 1, mec="none", label=LEVEL_NAMES[lv])
    x = np.array([52.5, 60.5]); ax.plot(x, x, color=INK, lw=1, ls="--", label="手順の数＝空きマスの数")
    ax.set_yscale("log"); ax.set_yticks([55, 60, 80, 100, 150, 200, 300], ["55", "60", "80", "100", "150", "200", "300"]); ax.minorticks_off()
    ax.set_ylim(50, max(320, S.max() * 1.1)); ax.set_xticks(range(53, 61)); ax.set_xlabel("空きマスの数（81−手がかりの数）"); ax.set_ylabel("手順の数（対数の目もり）")
    h, l = ax.get_legend_handles_labels(); o = [3, 2, 1, 0, 4]
    ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, f"a{NO}_steps_vs_empty.png", SRC + "。点は段ごとに左右へずらして描いた")
    # 図3：置き方を変えたとき
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r["moved_pct"] for r in rows], color=[INK, GRAY, ORANGE, GREEN] + [BLUE] * 5, height=0.62)
    for yy, r in zip(y, rows):
        ax.text(r["moved_pct"] + 0.4, yy, f"{r['moved_pct']:.1f}%（{r['n']:,}枚のうち{r['moved']}枚）", va="center", fontsize=9)
    ax.set_yticks(y, [r["case"] for r in rows], fontsize=9); ax.set_xlim(0, max(r["moved_pct"] for r in rows) * 1.45)
    ax.set_xlabel("段と、手順の数で分けた組が違う盤の割合（%）")
    save(fig, f"a{NO}_cases.png", SRC + "。作り直しは seed 277501〜277505（500枚ずつ）")


if __name__ == "__main__":
    main()
