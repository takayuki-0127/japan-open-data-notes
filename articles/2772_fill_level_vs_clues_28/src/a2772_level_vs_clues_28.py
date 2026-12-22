"""2772 手がかりの少ない盤ほど要る手順の段が高いと言えるのは手がかり何個の範囲までで、同じ28個の盤で段はどれだけ散らばるのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚を、答えが1つのまま消せるだけ消し、途中の手がかり22〜40個の盤の要る段を数える。
手がかり k 個の盤は「k 個まで消せた答えの盤」だけにある（選ばれ方）。
「言える範囲」＝40個から1つずつ減らして、段の平均が前より高くなり続ける所まで。
確かめ：23個まで消せた盤だけで個数ごと、盤ごとに段が逆に動く所、止まった個数で分けた平均、盤の作り直し5通り（種 277201〜277205）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, ladder, count_solutions, logic_solve, field_check, FIELD_EXPECTED, q_inv, LEVEL_NAMES, PEERS,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2772
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。答えの盤1,000枚、場の種2769"
KS = list(range(22, 41))
LCOL = {1: LIGHT, 2: BLUE, 3: GREEN, 4: ORANGE}


def r4(x):
    return round_half_up(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def ladder_quick(b):
    """ladder と同じ結果を早く出す。消したマスにもとと違う数字を1つずつ置き、どれかで答えがあれば答えは1つでない"""
    p = b["grid"][:]; snaps = {81: p[:]}; k = 81
    for i in b["order"][::-1]:
        v = p[i]; used = {p[j] for j in PEERS[i]}; bad = False
        for d in range(1, 10):
            if d != v and d not in used:
                p[i] = d
                if count_solutions(p, 1)[0]:
                    bad = True; break
        if bad:
            p[i] = v
        else:
            p[i] = 0; k -= 1; snaps[k] = p[:]
    return snaps, k


def levels(B, LAD):
    """L[k][盤]＝要る段、S[k][盤]＝手順の数（k 個まで消せた盤だけ）"""
    L = {k: {} for k in KS}; S = {k: {} for k in KS}
    for j, (b, sn) in enumerate(zip(B, LAD)):
        for k in KS:
            if k in sn:
                ok, l, s, v = logic_solve(sn[k]); assert ok and v == b["grid"]
                L[k][j] = l; S[k][j] = s
    return L, S


def rising_until(mean):
    """40個から1つずつ減らし、段の平均が前より高くなり続けた最後の個数"""
    k = 40
    while k - 1 in mean and mean[k - 1] > mean[k]:
        k -= 1
    return k


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    LR = [ladder(b) for b in B]; LAD = [x[0] for x in LR]; MIN = np.array([x[1] for x in LR])
    print("ladder", round(time.time() - t0, 1))
    assert all(ladder_quick(b) == (sn, m) for b, sn, m in zip(B, LAD, MIN))
    print("quick same", round(time.time() - t0, 1))
    L, S = levels(B, LAD)
    mean = {k: float(np.mean(list(L[k].values()))) for k in KS}
    rows = []
    for k in KS:
        v = np.array(list(L[k].values())); c = np.bincount(v, minlength=5)[1:]
        rows.append({"clues": k, "boards": len(v), "mean_level": r4(v.mean()), "rise_when_one_fewer_pt": "" if k == 40 else r4(mean[k] - mean[k + 1]),
                     "se": r4(v.std() / np.sqrt(len(v))), **{f"level{l}_boards": int(c[l - 1]) for l in (1, 2, 3, 4)},
                     **{f"level{l}_pct": r4(c[l - 1] / len(v) * 100) for l in (1, 2, 3, 4)},
                     "within_level3_pct": r4((v <= 3).mean() * 100)})
    low = rising_until(mean)

    # ---- 28個 ----
    l28 = np.array(list(L[28].values())); s28 = np.array(list(S[28].values()))
    st28 = [{"level": l, "name": LEVEL_NAMES[l], "boards": int((l28 == l).sum()), "share_pct": r4((l28 == l).mean() * 100),
             "steps_mean": r4(s28[l28 == l].mean()), "steps_min": int(s28[l28 == l].min()), "steps_max": int(s28[l28 == l].max())} for l in (1, 2, 3, 4)]
    at28 = {"boards": len(l28), "mean_level": r4(l28.mean()), "sd_level": r4(l28.std()), "by_level": st28,
            "steps": {"mean": r4(s28.mean()), "min": int(s28.min()), "q10": int(q_inv(s28, .1)), "median": int(q_inv(s28, .5)),
                      "q90": int(q_inv(s28, .9)), "max": int(s28.max())}}

    # ---- 同じ盤だけ・逆に動く所・止まった個数で分ける ----
    same = [j for j in range(len(B)) if MIN[j] <= 23]
    same_mean = {str(k): r4(np.mean([L[k][j] for j in same])) for k in range(23, 41)}
    rev = sum(1 for j in range(len(B)) for k in range(max(22, MIN[j]), 40) if L[k + 1][j] > L[k][j])
    rev_boards = sum(1 for j in range(len(B)) if any(L[k + 1][j] > L[k][j] for k in range(max(22, MIN[j]), 40)))
    g22 = [j for j in same if MIN[j] <= 22]; g23 = [j for j in same if MIN[j] == 23]
    at23 = {"reach22_boards": len(g22), "reach22_mean_level_at23": r4(np.mean([L[23][j] for j in g22])),
            "reach22_mean_level_at22": r4(mean[22]), "stop23_boards": len(g23), "stop23_mean_level_at23": r4(np.mean([L[23][j] for j in g23]))}
    grp = []
    for name, f in [("22個以下", MIN <= 22), ("23個", MIN == 23), ("24個", MIN == 24), ("25個", MIN == 25), ("26個以上", MIN >= 26)]:
        js = np.flatnonzero(f); grp.append({"min_clues": name, "boards": len(js), "mean_level_at28": r4(np.mean([L[28][j] for j in js]))})
    small = [k for k in KS if k < 40 and mean[k] - mean[k + 1] < 0.1]
    out["main"] = {"clues_range": [22, 40], "rising_down_to": low, "by_clues": rows, "at28": at28,
                   "min_clues_max": int(MIN.max()), "rise_under_0_1_clues": small,
                   "same200": {"boards": len(same), "mean_level": same_mean},
                   "level_up_when_clue_added": {"boards": rev_boards, "steps": rev}, "reach22_vs_stop23": at23, "mean_level_at28_by_min_clues": grp}
    print("main", round(time.time() - t0, 1), json.dumps(out["main"], ensure_ascii=False))

    # ---- 作り直し ----
    ref = []; curves = []
    for s in range(1, 6):
        seed = NO * 100 + s; b2 = make_field(seed=seed)
        L2, S2 = levels(b2, [ladder_quick(b)[0] for b in b2])
        m2 = {k: float(np.mean(list(L2[k].values()))) for k in KS if L2[k]}; curves.append(m2)
        v = np.array(list(L2[28].values())); c = np.bincount(v, minlength=5)[1:]; s2 = np.array(list(S2[28].values()))
        ref.append({"seed": seed, "rising_down_to": rising_until(m2), "boards_22": len(L2[22]), "mean_22": r4(m2[22]), "boards_23": len(L2[23]), "mean_23": r4(m2[23]),
                    "mean_24": r4(m2[24]), "mean_25": r4(m2[25]), "mean_28": r4(m2[28]), "mean_30": r4(m2[30]), "mean_35": r4(m2[35]), "mean_40": r4(m2[40]),
                    "boards_28": len(v), "sd_28": r4(v.std()), **{f"level{l}_boards_28": int(c[l - 1]) for l in (1, 2, 3, 4)},
                    "steps_mean_28": r4(s2.mean()), "steps_max_28": int(s2.max())})
        print("refield", round(time.time() - t0, 1), ref[-1], {k: round(m2[k], 3) for k in range(22, 28)})
    out["refield"] = {"rows": ref, "mean_level_curves": [{str(k): r4(c[k]) for k in KS} for c in curves]}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "level_by_clues.csv", rows)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "board28.csv", [{"board": j + 1, "min_clues": int(MIN[j]), "level_28": L[28][j], "steps_28": S[28][j]} for j in L[28]])

    # ---- 図1：段の平均 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.fill_between(KS, [min(c[k] for c in curves) for k in KS], [max(c[k] for c in curves) for k in KS], color=LIGHT, alpha=0.6, lw=0, label="作り直した5通りの幅")
    ax.plot(KS, [mean[k] for k in KS], "o-", color=BLUE, lw=1.6, ms=5, label="その個数まで消せた盤ぜんぶ")
    ax.plot(range(23, 41), [same_mean[str(k)] for k in range(23, 41)], "--", color=ORANGE, lw=1.5, label=f"23個まで消せた{len(same)}枚だけ")
    ax.set_xlim(40.6, 21.4); ax.set_ylim(1, 3.6); ax.set_xticks(range(40, 21, -2))
    for k in (22, 23, 28):
        ax.annotate(f"{k}個 {mean[k]:.2f}\n（{len(L[k]):,}枚）", (k, mean[k]), textcoords="offset points", xytext={22: (0, -34), 23: (0, 22), 28: (-30, 14)}[k], ha="center", fontsize=8.5)
    ax.set_xlabel("手がかりの数（右へ行くほど少ない）"); ax.set_ylabel("要る手順の段の平均（1〜4）")
    ax.set_title("段の平均は40個から23個まで上がり続けた"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_mean_level.png", SRC)

    # ---- 図2：段の内訳 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    base = np.zeros(len(KS))
    for l in (1, 2, 3, 4):
        v = np.array([r[f"level{l}_pct"] for r in rows]); ax.bar(KS, v, bottom=base, color=LCOL[l], width=0.8, label=LEVEL_NAMES[l]); base += v
    ax.set_xlim(40.7, 21.3); ax.set_xticks(KS); ax.set_ylim(0, 100)
    ax.set_xlabel("手がかりの数（右へ行くほど少ない）"); ax.set_ylabel("盤の割合（%）")
    ax.set_title("手がかりの数ごとの、要る段の内訳", pad=44); ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, f"a{NO}_level_mix.png", SRC + "。その個数まで消せた盤だけ（22個39枚、28個以上1,000枚）")

    # ---- 図3：28個の段と手順の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]; ys = [x["boards"] for x in st28]
    ax.bar(range(4), ys, color=[LCOL[l] for l in (1, 2, 3, 4)], width=0.65)
    for i, y in enumerate(ys):
        ax.text(i, y + 10, f"{y}枚", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["段1", "段2", "段3", "段4"]); ax.set_ylim(0, 740)
    ax.set_ylabel("盤の数（1,000枚のうち）"); ax.set_title("要る段", fontsize=12)
    ax = axes[1]; s4 = s28[l28 == 4]; bins = np.arange(52.5, s28.max() + 5, 4)
    h, _, _ = ax.hist(s4, bins=bins, color=ORANGE)
    lo3, hi3 = s28[l28 <= 3].min(), s28[l28 <= 3].max()
    ax.text(0.97, 0.93, f"段1〜3 の{int((l28 <= 3).sum())}枚は、\nどれも{lo3}〜{hi3}（図に入れていない）", transform=ax.transAxes, ha="right", va="top", fontsize=9.5)
    ax.set_xlim(50, None); ax.set_ylim(0, h.max() * 1.1)
    ax.set_xlabel("手順の数（4ごと）"); ax.set_ylabel("盤の数"); ax.set_title(f"段4 の{len(s4)}枚の手順の数", fontsize=12)
    fig.suptitle("同じ手がかり28個でも、要る段は1から4まで散らばる", y=1.02); fig.tight_layout()
    save(fig, f"a{NO}_spread_28.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
