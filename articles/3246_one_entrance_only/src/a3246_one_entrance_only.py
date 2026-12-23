"""3246 1つの入口の人通りだけを見て16枚を置くと、3つの入口の人通りを合わせて置くのにくらべて、残り2つの入口からの平均の歩数は何歩多いか（案内板の置き場所）

歩いた記録から角を選び、選んだあとの歩数の平均は連立の式で出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_net, turn, know_with, mean_steps, mean_passes, walk, busy_order, make_field, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SIDE, KNOW, BOARD, BOARDS, PLACES, START, STARTS, GOAL, DATA, RES, ORANGE, GRAY, INK)

NO = 3246
NONE = np.empty((1, 0), int)                # 板を置かない置き方
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空の会場（乱数の種 3237）。"


def show(v, nd=2, sign=False):
    """図の数字（四捨五入）"""
    s = f"{round_half_up(abs(v), nd):.{nd}f}"
    return ("−" if v < 0 and float(s) else "+" if sign and float(s) else "") + s


def band(v):
    """値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(v):
    """［いちばん小さい, いちばん大きい］"""
    return [float(min(v)), float(max(v))]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_of(net, corners, start=START, base=KNOW, board=BOARD):
    """板を置いた角ごとの、入口 start から出た人の歩数の平均［置き方］。連立の式で解く"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def order_of(seed):
    """でたらめな置き方ごとの角の順［置き方×63］"""
    return np.random.default_rng([seed, 0]).random((PLACES, SIDE * SIDE - 1)).argsort(1)



OTHERS = {"3_0": (0, 3, 24), "1_0": (0, 1, 8), "6_0_and_7_6": (0, 6, 55)}      # 入口の場所を変える確かめ（はじめの1つが、見た入口）


def weigh(net, one, all3, starts, base=KNOW):
    """2つの置き方の、入口ごとの歩数の平均と、残り2つの入口・見た入口での差（1つだけ見た置き方−合わせた置き方）"""
    a, b = ([float(steps_of(net, np.array([c]), s, base)[0]) for s in starts] for c in (one, all3))
    return {"one": a, "all": b, "one_other2": float(np.mean(a[1:])), "all_other2": float(np.mean(b[1:])), "diff_other2": float(np.mean(a[1:]) - np.mean(b[1:])), "diff_seen": a[0] - b[0],
            "one_mean3": float(np.mean(a)), "all_mean3": float(np.mean(b)), "same_corners": int(np.isin(one, all3).sum())}


def by_formula(net, starts, m=BOARDS, base=KNOW):
    """通る回数を式で出して角を選ぶ比べ（記録の振れが入らない）"""
    P = turn(net, know_with(NONE, base=base)); v = np.round([mean_passes(net, P, s)[0] for s in starts], 9)
    return weigh(net, busy_order(v[0])[0, :m], busy_order(v.sum(0))[0, :m], starts, base)


def from_record(net, seen, m=BOARDS):
    """記録の通った回数で角を選ぶ比べ"""
    one, all3 = busy_order(seen[0])[0, :m], busy_order(seen.sum(0))[0, :m]
    return {"one_corners": sorted(int(k) for k in one), "all_corners": sorted(int(k) for k in all3), **weigh(net, one, all3, STARTS)}


def place_map(ax, size, corners, hatch, marks):
    """会場の見取り図。丸の大きさ＝通った回数、色を塗った丸＝板のある角"""
    for k in range(SIDE):
        ax.plot([0, SIDE - 1], [k, k], color=GRAY, lw=.8, zorder=1); ax.plot([k, k], [0, SIDE - 1], color=GRAY, lw=.8, zorder=1)
    for k in range(GOAL):
        on = k in corners; r = .13 + .27 * np.sqrt(size[k] / size.max())
        ax.add_patch(plt.Circle((k % SIDE, k // SIDE), r, facecolor=ORANGE if on else "white", edgecolor=INK, hatch=hatch if on else None, lw=.9, zorder=2))
    ax.add_patch(plt.Circle((SIDE - 1, SIDE - 1), .13, facecolor=INK, zorder=3)); ax.text(SIDE - 1, SIDE - .45, "目的の所", ha="center", fontsize=9.5)
    for k, nm in marks:
        x, y = k % SIDE, k // SIDE; ax.text(x, y + (.5 if y else -.75), nm, ha="center", fontsize=9.5)
    ax.set_xlim(-.9, 7.9); ax.set_ylim(-1.05, 7.95); ax.set_aspect("equal"); ax.axis("off")


def main():
    out = {"field_check": check_field()}; net = make_net(); F = make_field(places=1); M = out["main"] = from_record(net, F["seen"])
    out["none"] = [float(steps_of(net, NONE, s)[0]) for s in STARTS]; out["one_cut_other2"] = out["none"][1] - M["one_other2"]; out["all_cut_other2"] = out["none"][1] - M["all_other2"]
    out["counts"] = {str(m): by_formula(net, STARTS, m) for m in (4, 8, 16, 24, 32)}; out["counts_record"] = {str(m): from_record(net, F["seen"], m) for m in (4, 8, 16, 24, 32)}
    out["entrances"] = {"7_0": by_formula(net, STARTS), **{k: by_formula(net, s) for k, s in OTHERS.items()}}
    out["know"] = {str(int(round(100 * b))): by_formula(net, STARTS, base=b) for b in (.5, .6, .7)}
    keys = ("one_other2", "all_other2", "diff_other2", "diff_seen", "one_mean3", "all_mean3")
    out["remake"] = [{"seed": s, **{k: e[k] for k in keys + ("same_corners",)}} for s in REMAKE for e in [from_record(net, make_field(s, places=1)["seen"])]]
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in keys}
    out["walk_check"] = {}
    for i, k in enumerate(("one", "all")):
        P = turn(net, know_with(np.array([M[k + "_corners"]]))); out["walk_check"][k + "_from_7_0"] = {"formula": M[k][1], **{f"walk_{n}": band(walk(net, P, n, np.random.default_rng(q), STARTS[1])[0]) for n, q in ((20000, [NO, i]), (200000, [NO, i, 1]))}}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pick = ("one_other2", "all_other2", "diff_other2", "diff_seen", "same_corners")
    write_csv(RES / "cases.csv", [{"case": f"{g}_{k}", **{q: e[q] for q in pick}} for g in ("counts", "entrances", "know") for k, e in out[g].items()])
    write_csv(DATA / "corners.csv", [{"corner": k, "x": k % SIDE, "y": k // SIDE, "passes_from_0_0": int(F["seen"][0][k]), "passes_from_7_0": int(F["seen"][1][k]), "passes_from_0_7": int(F["seen"][2][k]), "board_one": int(k in M["one_corners"]), "board_all": int(k in M["all_corners"])} for k in range(GOAL)])

    # ---- 図1：入口ごとの歩数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); plt.rcParams["hatch.linewidth"] = .8
    for j, (v, col, hatch, nm) in enumerate(((out["none"], GRAY, None, "板なし"), (M["one"], ORANGE, None, "入口(0,0)の人通りだけを見て16枚"), (M["all"], ORANGE, "///", "3つの入口の人通りを合わせて16枚"))):
        for i in range(3):
            ax.bar(i + .27 * (j - 1), v[i], width=.25, color=col, hatch=hatch, edgecolor=INK, lw=.7, label=nm if i == 0 else None); ax.text(i + .27 * (j - 1), v[i] + .35, show(v[i]), ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(("(0,0) から\n（見た入口）", "(7,0) から", "(0,7) から")); ax.set_ylim(0, 27); ax.set_ylabel("平均の歩数（歩）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title(f"残り2つの入口からは{show(M['diff_other2'])}歩多く、見た入口からは{show(-M['diff_seen'])}歩少ない")
    save(fig, f"a{NO}_by_entrance.png", SRC + "目的の所は (7,7)", y=-.05)

    # ---- 図2：板を置く角 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.3))
    place_map(axs[0], F["seen"][0], M["one_corners"], None, ((0, "見た入口(0,0)"),)); axs[0].set_title("入口(0,0)の人通りだけで選ぶ", fontsize=12)
    place_map(axs[1], F["seen"].sum(0), M["all_corners"], "////", ((0, "入口(0,0)"), (7, "入口(7,0)"), (56, "入口(0,7)"))); axs[1].set_title("3つの入口の人通りを合わせて選ぶ", fontsize=12)
    fig.legend(handles=[Patch(facecolor=ORANGE, edgecolor=INK, label="板を置く角（1つの入口だけ）"), Patch(facecolor=ORANGE, edgecolor=INK, hatch="////", label="板を置く角（3つを合わせて）"), Patch(facecolor="white", edgecolor=INK, label="板のない角")], frameon=False, ncol=3, fontsize=10, loc="lower center", bbox_to_anchor=(.5, .0))
    fig.suptitle(f"2つの置き方で同じ角は、16か所のうち{M['same_corners']}か所", fontsize=13, y=.98); fig.subplots_adjust(wspace=.04, bottom=.08)
    save(fig, f"a{NO}_corner_map.png", SRC + "丸の大きさは、選ぶのに使った記録で通った回数（左右それぞれの中で比べる）", y=-.0)

    # ---- 図3：入口の場所と枚数を変えた差 ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    E = out["entrances"]; groups = ([(n, E[k]) for n, k in (("(7,0)\n(0,7)", "7_0"), ("(6,0)\n(7,6)", "6_0_and_7_6"), ("(3,0)\n(0,3)", "3_0"), ("(1,0)\n(0,1)", "1_0"))], [(f"{m}枚", out["counts"][str(m)]) for m in (4, 8, 16, 24, 32)])
    for ax, G, xl, tt in zip(axs, groups, ("残り2つの入口の場所（16枚）", "板の枚数（残り2つは (7,0)・(0,7)）"), ("入口の場所を変える", "枚数を変える")):
        for i, (_, e) in enumerate(G):
            for d, k, hatch in ((-.2, "diff_other2", None), (.2, "diff_seen", "....")):
                v = e[k] if abs(e[k]) > 1e-9 else 0.; ax.bar(i + d, v, width=.38, facecolor="white", edgecolor=INK, hatch=hatch, lw=1, label={"diff_other2": "残り2つの入口から", "diff_seen": "見た入口(0,0)から"}[k] if i == 0 else None); ax.text(i + d, v + (.08 if v >= 0 else -.3), show(v, sign=True), ha="center", fontsize=9.5)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(len(G))); ax.set_xticklabels([g[0] for g in G]); ax.set_xlabel(xl); ax.set_title(tt, fontsize=12)
    axs[0].set_ylim(-1.7, 4.4); axs[0].set_ylabel("歩数の差（1つだけ見る−3つを合わせる、歩）"); axs[1].legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
    fig.suptitle("差は入口の場所で0にもなり、4枚・8枚では見た入口からも合わせる方が少ない", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, f"a{NO}_other_cases.png", SRC + "角は、通る回数を式で出して選んだ")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
