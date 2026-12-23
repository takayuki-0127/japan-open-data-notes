"""3240 同じ16枚を、入口の近くにまとめるのと、目的の所の手前にまとめるのとで、平均の歩数はどちらが何歩少ないか（案内板の置き場所）

目的の所が1か所のときの値は式で決まる。目的の所が分かれたときは、同じ近さの角の選び方を200通り引いて数える。
"""
import json, itertools
import numpy as np
import matplotlib.pyplot as plt
from common import (make_net, know_with, turn, mean_steps, mean_passes, walk, mean_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, KNOW, BOARD, BOARDS, START, GOAL, DATA, RES, INK, GREEN, PURPLE)

NO = 3240
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 歩かせ直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
MANY, DRAWS = 20000, 200                                # 歩かせる人数、同じ近さの角を選び直す数
G4, C4 = (63, 31, 59, 36), (63, 7, 56, 36)              # 目的の所4か所の2つの分かれ方
G8 = C4 + (31, 59, 39, 60)
NONE = np.empty((1, 0), int)                            # 板なし
NET = make_net()


def show(v, nd=2):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else f'"{r[k]}"' if "," in str(r[k]) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3237）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_at(corners, net=NET, start=START, base=KNOW, board=BOARD):
    """板を corners［置き方×枚数］に置いたときの、入口から着くまでの歩数の平均［置き方］（式で解く）"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def nearest(frm, m, avoid=(GOAL,)):
    """角 frm に近い順に m か所。最後の近さの角は一部しか選べないので、選び方を全部並べる［選び方×m］。avoid の角には置かない"""
    d = make_net(frm)["far"]; c = np.array([k for k in range(64) if k not in avoid]); d = d[c]; line = np.sort(d)[m - 1]; a = c[d < line].tolist()
    return np.array([a + list(t) for t in itertools.combinations(c[d == line].tolist(), m - len(a))])


def split(goals, m):
    """枚数を目的の所に等しく分け、それぞれの近くに置く。同じ近さの角はでたらめに選び、200通り引く［200×m］"""
    far = [make_net(t)["far"] for t in goals]; res = []
    for q in range(DRAWS):
        g = np.random.default_rng([NO, q]); c = []
        for f in far:
            c += [i for i in np.lexsort((g.random(64), f)) if i not in goals and i not in c][:m // len(goals)]
        res.append(c)
    return np.array(res)


def near_go(P, v, c):
    """板のない会場で、角 c を通る回数の合計と、その角で近づく向きへ進む割合"""
    go = (P * (NET["near"] > 0)).sum(1); return float(v[c].sum()), float((v[c] * go[c]).sum() / v[c].sum())


def one_goal(m=BOARDS, **k):
    a, b = steps_at(nearest(0, m), **k), steps_at(nearest(GOAL, m), **k)
    return {"entrance": float(a.mean()), "entrance_range": [float(a.min()), float(a.max())], "entrance_ways": len(a), "goal": float(b.mean()), "goal_range": [float(b.min()), float(b.max())], "goal_ways": len(b), "diff": float(b.mean() - a.mean())}


def many_goals(name, goals, m):
    """目的の所が分かれたとき。板には全部の行き先を書く。人は目的の所へ同じ割合で向かう"""
    nets = [make_net(t) for t in goals]; A, B = nearest(0, m, goals), split(goals, m); ea, eb = np.array([steps_at(A, n) for n in nets]), np.array([steps_at(B, n) for n in nets])
    a, b = ea.mean(0), eb.mean(0); d = mean_band(b); P = [turn(n, know_with(NONE)) for n in nets]; V = [mean_passes(n, p)[0] for n, p in zip(nets, P)]
    return {"goals": name, "boards": m, "none": float(np.mean([steps_at(NONE, n)[0] for n in nets])), "entrance": float(a.mean()), "entrance_range": [float(a.min()), float(a.max())], "goal": d[0], "goal_band": d[1:], "goal_range": [float(b.min()), float(b.max())],
            "diff": float(d[0] - a.mean()), "diff_band": [float(d[1] - a.mean()), float(d[2] - a.mean())], "goal_less_pairs_pct": float(100 * (b[:, None] < a[None]).mean()),
            "passes_entrance": float(np.mean([v[A].sum(1).mean() for v in V])), "passes_goal": float(np.mean([v[B].sum(1).mean() for v in V])),
            "each_goal": [{"goal": f"({t % 8},{t // 8})", "entrance": float(x.mean()), "goal_side": float(y.mean()), "diff": float(y.mean() - x.mean())} for t, x, y in zip(goals, ea, eb)]}


def walk_two(rng):
    """入口側・目的側を20,000人ずつ歩かせる（1人ごとに、同じ近さの選び方を1つ引く）"""
    res = []
    for frm in (0, GOAL):
        A = nearest(frm, BOARDS); res.append(walk(NET, turn(NET, know_with(A[rng.integers(0, len(A), MANY)])), MANY, rng)[0])
    return res


def main():
    out = {"field_check": check_field()}; out["steps0"] = float(steps_at(NONE)[0]); out["main"] = one_goal()
    P0 = turn(NET, know_with(NONE)); v = mean_passes(NET, P0)[0]
    out["why"] = {k: {"passes": float(np.mean([w[0] for w in q])), "near_step_pct": float(100 * np.mean([w[1] for w in q]))} for k, q in (("entrance", [near_go(P0[0], v, c) for c in nearest(0, BOARDS)]), ("goal", [near_go(P0[0], v, c) for c in nearest(GOAL, BOARDS)]))}
    e = steps_at(nearest(0, BOARDS, (GOAL, START))); out["entrance_without_corner0"] = {"steps": float(e.mean()), "range": [float(e.min()), float(e.max())], "goal_minus": float(out["main"]["goal"] - e.mean())}
    x, y = walk_two(np.random.default_rng([NO, 9000]))
    out["walk"] = {k: {"mean": mean_band(w), "q10_50_90": [int(q_inv(w, q)) for q in (.1, .5, .9)], "over28_pct": float(100 * (w > 28).mean())} for k, w in (("entrance", x), ("goal", y))}
    h = 1.96 * np.sqrt(x.var(ddof=1) / MANY + y.var(ddof=1) / MANY); m = float(y.mean() - x.mean()); out["walk"]["diff"] = [m, float(m - h), float(m + h)]
    out["remake"] = []
    for s in REMAKE:
        x, y = walk_two(np.random.default_rng([s, 9])); out["remake"].append({"seed": s, "entrance": float(x.mean()), "goal": float(y.mean()), "diff": float(y.mean() - x.mean())})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("entrance", "goal", "diff")}
    out["by_boards"] = [{"boards": m, **one_goal(m)} for m in (2, 4, 8, 16, 24, 32)]
    out["know"] = [{"know_pct": round(100 * k), **one_goal(base=k)} for k in (.4, .5, .6, .7, .8)]
    n1, n2, n3 = "(7,7)・(7,3)・(3,7)・(4,4)", "(7,7)・(7,0)・(0,7)・(4,4)", "8か所"
    out["many"] = [many_goals(n, g, m) for n, g in ((n1, G4), (n2, C4), (n3, G8)) for m in (8, 16, 24)]
    out["four_goals_all_near_77"] = float(np.mean([steps_at(nearest(GOAL, BOARDS, G4), make_net(t)).mean() for t in G4]))
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    one = [{"goals": "(7,7)", "boards": r["boards"], "none": out["steps0"], "entrance": r["entrance"], "goal": r["goal"], "diff": r["diff"]} for r in out["by_boards"]]
    write_csv(RES / "by_goals.csv", one + [{k: r[k] for k in ("goals", "boards", "none", "entrance", "goal", "diff")} for r in out["many"]])
    go = (P0[0] * (NET["near"] > 0)).sum(1); A, B = nearest(0, BOARDS), nearest(GOAL, BOARDS)
    write_csv(DATA / "corners.csv", [{"corner": k, "x": k % 8, "y": k // 8, "passes": float(v[k]), "near_step_pct": float(100 * go[k]), "entrance_side_pct": float(100 * (A == k).any(1).mean()), "goal_side_pct": float(100 * (B == k).any(1).mean())} for k in range(63)])

    # 図1：目的の所の分かれ方で向きが変わる
    f = lambda g, m: next(r for r in out["many"] if r["goals"] == g and r["boards"] == m)
    rows = [("(7,7) の1か所\n16枚", out["main"]), ("4か所\n(7,7)・(7,3)\n(3,7)・(4,4)\n16枚", f(n1, 16)), ("同じ4か所\n24枚", f(n1, 24)), ("4か所\n(7,7)・(7,0)\n(0,7)・(4,4)\n16枚", f(n2, 16)), ("8か所\n16枚", f(n3, 16))]
    fig, ax = plt.subplots(figsize=(9.6, 5))
    for i, (_, r) in enumerate(rows):
        for dx, k, col, lab in ((-.2, "entrance", GREEN, "入口の近くにまとめる"), (.2, "goal", PURPLE, "目的の所の手前にまとめる（分かれるときは等分）")):
            ax.bar(i + dx, r[k], width=.38, color=col, label=lab if i == 0 else None); ax.text(i + dx, r[k] + .25, show(r[k]), ha="center", fontsize=9)
        ax.text(i, max(r["entrance"], r["goal"]) + 1.7, "差 " + ("＋" if r["diff"] > 0 else "") + show(r["diff"], 4), ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, _ in rows], fontsize=9); ax.set_ylim(0, 27); ax.set_ylabel("着くまでの歩数の平均"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("目的の所が1か所なら手前側が少なく、分かれると入口側が少ないことがある", fontsize=12); save(fig, f"a{NO}_goals.png", SRC + "差＝目的側−入口側（歩）。0に近い24枚はほぼ同じ", y=-.05)

    # 図2：見取り図と、近づく向きへ進む割合
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.2))
    for ax, C, col, ttl, k in ((axs[0], A[0], GREEN, "入口の近くに16枚", "entrance"), (axs[1], B[0], PURPLE, "目的の所の手前に16枚", "goal")):
        for q in range(8):
            ax.plot([0, 7], [q, q], color=INK, lw=.4, alpha=.35, zorder=1); ax.plot([q, q], [0, 7], color=INK, lw=.4, alpha=.35, zorder=1)
        for q in range(63):
            ax.scatter(q % 8, q // 8, s=40 + 330 * v[q], color=col if q in C else "white", edgecolor=INK, lw=.8, zorder=2)
        ax.scatter(7, 7, s=60, marker="s", color="white", edgecolor=INK, zorder=2); ax.text(0, -.68, "入口", ha="center", va="top", fontsize=9); ax.text(7, 7.45, "目的の所", ha="center", fontsize=9)
        ax.set_xlim(-.8, 7.9); ax.set_ylim(-1.3, 8); ax.set_aspect("equal"); ax.axis("off"); w = out["why"][k]
        ax.set_title(f"{ttl}\n板なしで通る回数の合計 {show(w['passes'], 4)}回\n近づく向きへ進む割合 {show(w['near_step_pct'])}%", fontsize=10.5)
    save(fig, f"a{NO}_maps.png", SRC + "塗った丸が板のある角（同じ近さの選び方の1つ目）。丸の大きさは板なしで1人が通る回数の平均。題の値は選び方の全部の平均", y=.1)

    # 図3：1か所のときの差を、枚数と道が分かる割合で
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, rs, names, ttl in ((axs[0], out["by_boards"], [f"{r['boards']}枚" for r in out["by_boards"]], "枚数を変える（道が分かる割合60%）"), (axs[1], out["know"], [f"{r['know_pct']}%" for r in out["know"]], "道が分かる割合を変える（16枚）")):
        low = min(r["diff"] for r in rs)
        for i, r in enumerate(rs):
            ax.bar(i, r["diff"], width=.6, color="white", edgecolor=INK, lw=1.2); ax.text(i, r["diff"] + low * .02, show(r["diff"], 4), ha="center", va="top", fontsize=9)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_ylim(low * 1.15, -low * .05); ax.set_xticks(range(len(rs))); ax.set_xticklabels(names, fontsize=9); ax.set_title(ttl, fontsize=11)
    axs[0].set_ylabel("目的側 − 入口側（歩。0より下は目的側が少ない）"); fig.tight_layout(); save(fig, f"a{NO}_boards_and_know.png", SRC + "目的の所は (7,7) の1か所。左右で縦の目盛りが違う")


if __name__ == "__main__":
    main()
