"""2771 答えが1つに決まる盤のうち、1つしか入らないマスを埋める手順だけで最後まで解ける盤は何%なのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚を、答えが1つのまま消していく途中の手がかり30個の盤（1,000枚）にし、
段1（1つしか入らないマス）だけで最後まで埋まるかを数える。
確かめ：手がかり25・35個の途中の盤、25個まで消せた盤だけでそろえた比べ、でたらめに30個残して答えが1つの盤、盤の作り直し5通り（種 277101〜277105）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, unique_rate, count_solutions, ladder, logic_solve, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2771
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。答えの盤1,000枚、場の種2769"


def r4(x):
    return round_half_up(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def remove_until(b, stop):
    """ladder と同じ順・同じ決まりで消し、手がかりが stop 個になったら止める（作り直しの30個の盤だけが要る時に使う）"""
    p = b["grid"][:]; k = 81
    for i in b["order"][::-1]:
        if k == stop:
            return p
        v = p[i]; p[i] = 0
        if count_solutions(p, 2)[0] != 1:
            p[i] = v
        else:
            k -= 1
    return p if k == stop else None


def single_only(p):
    """(段1 だけで解けたか, 段1 だけで埋まったマスの数)"""
    ok, _, steps, _ = logic_solve(p, max_level=1)
    return ok, steps


def share(res):
    n = len(res); s = sum(o for o, _ in res)
    return {"boards": n, "solved": int(s), "solved_pct": r4(s / n * 100)}


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    LAD = [ladder(b)[0] for b in B]
    print("ladder", round(time.time() - t0, 1))
    assert all(remove_until(b, 30) == sn[30] for b, sn in zip(B, LAD))

    R = {k: {j: single_only(sn[k]) for j, sn in enumerate(LAD) if k in sn} for k in (25, 30, 35)}
    for k in R:                                      # 段1 だけで解けた盤の答えは、もとの答えの盤と同じ
        for j, (ok, _) in R[k].items():
            assert not ok or logic_solve(LAD[j][k], max_level=1)[3] == B[j]["grid"]
    by_k = {k: share(list(R[k].values())) for k in R}
    same = sorted(R[25])                             # 25個まで消せた盤だけでそろえる
    by_k_same = {k: share([R[k][j] for j in same]) for k in R}
    rest = [j for j in range(len(B)) if j not in R[25]]
    ok30r = unique_rate(B, puzzle_random, 30)[1]
    rnd = share([single_only(puzzle_random(B[j], 30)) for j in ok30r])
    # 段1 だけでは止まる盤が、何マスまで埋まるか（空き51マスのうち）
    st = np.array([s for o, s in R[30].values() if not o])
    out["main"] = {"clues": 30, **by_k[30], "by_clues": {str(k): v for k, v in by_k.items()},
                   "same_boards_reach25": {str(k): v for k, v in by_k_same.items()},
                   "not_reach25_at30": share([R[30][j] for j in rest]),
                   "random30_unique": rnd,
                   "stuck30": {"boards": len(st), "empty_cells": 51, "filled_mean": r4(st.mean()), "filled_min": int(st.min()),
                               "filled_q10": int(q_inv(st, .1)), "filled_median": int(q_inv(st, .5)), "filled_q90": int(q_inv(st, .9)),
                               "filled_max": int(st.max()), "filled_0_boards": int((st == 0).sum()),
                               "filled_le10_boards": int((st <= 10).sum()), "filled_ge26_boards": int((st >= 26).sum())}}
    print("main", round(time.time() - t0, 1), out["main"])

    ref = []
    for s in range(1, 6):
        seed = NO * 100 + s; row = {"seed": seed}
        ps = [remove_until(b, 30) for b in make_field(seed=seed)]
        assert all(p is not None for p in ps)
        sh = share([single_only(p) for p in ps]); ref.append({"seed": seed, **sh})
        print("refield", round(time.time() - t0, 1), ref[-1])
    vs = [r["solved_pct"] for r in ref]
    out["refield"] = {"rows": ref, "min_pct": min(vs), "max_pct": max(vs), "remade5_mean_pct": r4(np.mean(vs)), "all6_mean_pct": r4(np.mean(vs + [by_k[30]["solved_pct"]])),
                      "one_field_se_pt": r4(np.sqrt(np.mean(vs) * (100 - np.mean(vs)) / len(B)))}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "share_by_clues.csv",
         [{"set": "all_reached", "clues": k, **by_k[k]} for k in (25, 30, 35)] +
         [{"set": "reached_25_only", "clues": k, **by_k_same[k]} for k in (25, 30, 35)] +
         [{"set": "random_30_unique", "clues": 30, **rnd}])
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "single_only_30.csv", [{"board": j + 1, "solved": int(o), "filled_cells": s} for j, (o, s) in R[30].items()])

    # ---- 図1：手がかりの数ごと ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    ks = (25, 30, 35); v = [by_k[k]["solved_pct"] for k in ks]; w = [by_k_same[k]["solved_pct"] for k in ks]
    x = np.arange(3)
    ax.bar(x - 0.19, v, width=0.36, color=[BLUE] * 3, label="その個数まで消せた盤ぜんぶ")
    ax.bar(x + 0.19, w, width=0.36, color=LIGHT, label="25個まで消せた843枚だけ")
    for i in range(3):
        ax.text(x[i] - 0.19, v[i] + 1.2, f"{v[i]:.1f}%", ha="center", fontsize=9.5)
        ax.text(x[i] + 0.19, w[i] + 1.2, f"{w[i]:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}個\n（{by_k[k]['boards']:,}枚）" for k in ks])
    ax.set_ylim(0, 100); ax.set_xlabel("手がかりの数（消していく途中の、答えが1つの盤）"); ax.set_ylabel("段1 だけで解ける盤（%）")
    ax.set_title("1つしか入らないマスだけで解ける盤は、30個で23.6%"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_share_by_clues.png", SRC, y=-0.07)

    # ---- 図2：段1 だけでどこまで埋まるか ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    allv = np.array([s for _, s in R[30].values()]); c = np.bincount(allv, minlength=52)
    ax.bar(range(52), c, color=[BLUE] * 51 + [ORANGE], width=0.85)
    ax.text(50.2, c[51], f"最後まで\n{c[51]}枚", ha="right", va="top", fontsize=9.5, color=ORANGE)
    ax.set_xlabel("段1 だけで埋まったマスの数（空き51マスのうち）"); ax.set_ylabel("盤の数（1,000枚のうち）")
    ax.set_xlim(-0.8, 52); ax.set_title("手がかり30個：段1 だけで埋まるマスの数")
    save(fig, f"a{NO}_filled_cells.png", SRC)

    # ---- 図3：作り直し ----
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    names = ["主な場"] + [f"作り直し{s}" for s in range(1, 6)]; vals = [by_k[30]["solved_pct"]] + vs
    ax.bar(range(6), vals, color=[BLUE] + [LIGHT] * 5, width=0.6)
    for i, y in enumerate(vals):
        ax.text(i, y + 0.5, f"{y:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(names, fontsize=9.5); ax.set_ylim(0, 32)
    ax.set_ylabel("段1 だけで解ける盤（%）"); ax.set_title("盤を作り直した時の割合（手がかり30個、各1,000枚）")
    save(fig, f"a{NO}_refield.png", SRC + "、作り直しの種は277101〜277105")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
