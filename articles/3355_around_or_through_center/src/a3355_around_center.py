"""3355 半径4の円に並ぶ16人が全員向かい側の場所へ移るとき、円に沿って回ると、真ん中を通るまっすぐな道の何倍歩くのか？（隊形の移り変わり）

歩く距離の倍率は式で決まる（円の半周÷直径）。行き先が何か所先かで変わる値、内側の小さい円まで入る場合も式で出す。
始めと次の場所がばらついたときの近づき方と、真ん中を通ったまま出る時を遅らせるときの着く時刻は、共通の場（場の種3345）で数える。
"""
import json
import numpy as np
from common import (circle, spread, near_pairs, closest, wait_times, mean_band, round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED,
                    MOVES, PEOPLE, RADIUS, NEAR, SIDE, RES, DATA, save, plt, BROWN, INK)

SRC = "出典：作成者が置いた架空の場（記事3355"
LATE = 2000                              # 出る時を遅らせる決まりを数える移り変わりの数


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def by_place(k, n=PEOPLE, r=RADIUS):
    """k か所先へ：円に沿う道・まっすぐの道・その倍率と、全員がまっすぐ移るときの隣との間のいちばん小さい値（式）"""
    a = np.pi * k / n; arc, line = 2 * r * a, 2 * r * np.sin(a); P = circle(n, r); E = P[(np.arange(n) + k) % n]
    return {"places": k, "around": float(arc), "straight": float(line), "times": float(arc / line), "straight_next_gap": float(2 * r * np.sin(np.pi / n) * abs(np.cos(a))),
            "straight_near_pairs": int(near_pairs(P[None], E[None])[0])}


def inner(q, r=RADIUS, n=PEOPLE):
    """半径 q の円までまっすぐ入り、そこで半周し、まっすぐ出る（式）"""
    return {"inner_radius": float(q), "distance": float(2 * (r - q) + np.pi * q), "times": float((2 * (r - q) + np.pi * q) / (2 * r)), "next_gap": float(2 * q * np.sin(np.pi / n))}


def shifted(seed, sd):
    z = np.random.default_rng([seed, 5]).standard_normal((4, MOVES, PEOPLE, 2)); C = circle(); E = C[(np.arange(PEOPLE) + PEOPLE // 2) % PEOPLE]
    A, B = spread(C) + sd * z[0], spread(E) + sd * z[1]
    return [near_pairs(A, B, how) for how in ("time", "speed")]


def one_by_one(seed):
    """真ん中を通ったまま、番号をでたらめに並べた順に出る時を遅らせる。全員が着く時刻÷8"""
    C = circle(); E = C[(np.arange(PEOPLE) + PEOPLE // 2) % PEOPLE]; o = np.argsort(np.random.default_rng([seed, 2]).random((MOVES, 32))[:LATE, :PEOPLE], 1)
    w, _ = wait_times(spread(C, LATE), spread(E, LATE), o); return (w + 2 * RADIUS).max(1) / (2 * RADIUS)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bp = [by_place(k) for k in range(1, 9)]; q0 = NEAR / 2 / np.sin(np.pi / PEOPLE); C = circle(); E = C[(np.arange(PEOPLE) + 8) % PEOPLE]
    inn = [inner(q) for q in (4., 3., 2., q0)]
    out["formula"] = {"around": np.pi * RADIUS, "straight": 2 * RADIUS, "times": np.pi / 2, "next_gap_on_circle": 2 * RADIUS * np.sin(np.pi / PEOPLE), "inner_radius_gap_just_near": float(q0),
                      "all_pairs": PEOPLE * (PEOPLE - 1) // 2, "straight_near_pairs": int(near_pairs(C[None], E[None])[0]), "straight_farthest_of_closest": float(closest(C[None], E[None]).max())}
    t = np.linspace(0, np.pi, 2001); out["around_checked"] = {"times_seen": len(t), "closest": float(min(np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))[np.triu_indices(16, 1)].min() for p in (circle(turn=x / (2 * np.pi) * PEOPLE) for x in t)))}
    out["by_place"] = bp; out["inner"] = inn; wcsv(DATA / "by_place.csv", bp); wcsv(DATA / "inner_circle.csv", inn)
    sh = []
    for sd in (0., .1, .2, .5):
        a, b = shifted(FIELD_SEED, sd)
        for nm, v in (("同じ時間", a), ("同じ速さ", b)):
            m = mean_band(v); sh.append({"shift": sd, "walk": nm, "near_pairs": m[0], "low": m[1], "high": m[2], "fewest": int(v.min())})
    out["shifted"] = sh; wcsv(RES / "shifted.csv", sh)
    v = one_by_one(FIELD_SEED); w, _ = wait_times(C[None], E[None], np.arange(16)[None])
    out["one_by_one"] = {"moves": LATE, "times": mean_band(v), "least": float(v.min()), "most": float(v.max()), "in_place_order": float((w[0] + 2 * RADIUS).max() / (2 * RADIUS)), "slower_than_around_pct": 100 * float((v > np.pi / 2).mean())}
    re = []
    for s in range(FIELD_SEED * 100 + 1, FIELD_SEED * 100 + 6):
        a, b = shifted(s, .2); re.append({"seed": s, "same_time": float(a.mean()), "same_speed": float(b.mean()), "one_by_one": float(one_by_one(s).mean())})
    out["remake"] = re; out["remake_range"] = {k: [min(r[k] for r in re), max(r[k] for r in re)] for k in ("same_time", "same_speed", "one_by_one")}
    with open(RES / "a3355_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：3つの道 ----
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.6)); a = np.linspace(0, np.pi, 100)
    arc = lambda r: (5 + r * np.cos(a), 5 + r * np.sin(a))
    P = [(np.array([9, 1]), np.array([5, 5]), INK, "まっすぐ真ん中を通る", 1.), (*arc(4), BROWN, "円に沿って回る", np.pi / 2),
         (np.r_[9, arc(q0)[0], 1], np.r_[5, arc(q0)[1], 5], BROWN, f"半径{lab(q0)}の円まで入って回る", inn[3]["times"])]
    for ax, (x, y, c, n, r) in zip(axs, P):
        ax.set_aspect("equal"); ax.set_xlim(-.2, SIDE + .2); ax.set_ylim(-.2, SIDE + .2); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(INK)
        ax.plot(x, y, color=c, lw=2.6, zorder=2); ax.scatter(C[1:, 0], C[1:, 1], s=60, fc="white", ec=INK, zorder=3); ax.scatter(C[:, 0], C[:, 1], s=12, marker="s", color=INK, zorder=4)
        ax.scatter(*C[0], s=60, fc="white", ec=INK, zorder=3); ax.text(9.1, 4.15, "始め", ha="center", fontsize=9.5); ax.text(.9, 4.15, "次", ha="center", fontsize=9.5)
        ax.set_title(f"{n}\n1人が歩く距離 {lab(8 * r)}（{lab(r, 4) if r > 1 else 1}倍）", fontsize=11.5)
    axs[0].text(5, 5.35, "全員が同時に真ん中に集まる", ha="center", fontsize=9.5)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=8, label="始めの場所（次の場所も同じ16か所。小さい四角）"), plt.Line2D([], [], color=INK, lw=2.6, label="まっすぐの道"), plt.Line2D([], [], color=BROWN, lw=2.6, label="円に沿う道")],
               loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.02))
    save(fig, "a3355_three_ways.png", SRC + "）。式で決まる値。16人のうち1人の道だけを描いた。ほかの人も同じ向きに同じ形で動く", y=-.04)

    # ---- 図2：倍率（式） ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"wspace": .25})
    ax.bar([r["places"] for r in bp], [r["times"] for r in bp], .66, color=BROWN); bx.bar(range(4), [r["times"] for r in inn], .6, color=BROWN)
    for r in bp:
        ax.text(r["places"], r["times"] + .02, lab(r["times"], 3), ha="center", fontsize=9.5)
    for i, r in enumerate(inn):
        bx.text(i, r["times"] + .02, f"{lab(r['times'], 3)}倍\n隣との間 {lab(r['next_gap'])}", ha="center", fontsize=9.5)
    ax.set_xticks(range(1, 9)); ax.set_xticklabels([str(k) for k in range(1, 8)] + ["8\n（向かい側）"]); ax.set_xlabel("何か所先へ移るか"); ax.set_ylabel("まっすぐな道の何倍か"); ax.set_title("行き先が近いほど、遠回りは小さい", fontsize=12)
    bx.set_xticks(range(4)); bx.set_xticklabels(["入らない\n（半径4）", "半径3まで", "半径2まで", f"半径{lab(q0)}まで"]); bx.set_xlabel("向かい側へ移るとき、内側のどこまで入って回るか"); bx.set_title("内側まで入ると、遠回りは小さく、隣は近い", fontsize=12)
    for z in (ax, bx):
        z.axhline(1, color=INK, ls=":", lw=1.2); z.set_ylim(0, 1.85)
    save(fig, "a3355_formula.png", SRC + "）。どれも式で決まる値。点線はまっすぐな道（1倍）", y=-.06)

    # ---- 図3：数えた値 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"wspace": .25})
    for j, nm in enumerate(("同じ時間", "同じ速さ")):
        v = [r for r in sh if r["walk"] == nm]; x = np.arange(4) + (j - .5) * .4
        ax.bar(x, [r["near_pairs"] for r in v], .38, fc="white", ec=INK, hatch="" if j == 0 else "////", label=nm)
        for a_, r in zip(x, v):
            ax.text(a_, r["near_pairs"] + 2, "120" if r["low"] == 120 else lab(r["near_pairs"]), ha="center", fontsize=8.5, zorder=5, bbox={"fc": "white", "ec": "none", "pad": .5})
    ax.axhline(120, color=INK, ls=":", lw=1.1, zorder=0); ax.set_ylim(0, 150); ax.set_xticks(range(4)); ax.set_xticklabels(["0", "0.1", "0.2", "0.5"]); ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_xlabel("始めと次の場所のばらつき（縦横それぞれ）"); ax.set_ylabel("途中で0.5より近づく組（全部で120組）"); ax.set_title("まっすぐ通ると、ばらついても多くが近づく", fontsize=12)
    O = out["one_by_one"]; val = [("まっすぐ\n同時に出る\n（真ん中に集まる）", 1., {"fc": "white", "ec": INK}), ("円に沿って回る", np.pi / 2, {"color": BROWN}), ("まっすぐ\n場所の順に\n遅らせて出る", O["in_place_order"], {"fc": "white", "ec": INK}), ("まっすぐ\nでたらめな順に\n遅らせて出る", O["times"][0], {"fc": "white", "ec": INK})]
    for i, (n, v, st) in enumerate(val):
        bx.bar(i, v, .6, **st); bx.text(i, v + .05, f"{lab(v)}倍", ha="center", fontsize=10)
    bx.set_xticks(range(4)); bx.set_xticklabels([n for n, _, _ in val], fontsize=8.3); bx.set_ylim(0, 3.4); bx.set_ylabel("全員が着く時刻（まっすぐ同時の何倍か）"); bx.set_title("同じ速さで歩くとき、全員が着く時刻", fontsize=12)
    save(fig, "a3355_counted.png", SRC + "。乱数の種 3345）。左は10,000通りの平均（点線は120組）、右のでたらめな順は2,000通りの平均、ほかは1つに決まる値", y=-.06)


if __name__ == "__main__":
    main()
