"""3007 20本のうち5本だけが残るとき、もとの文から直に写した1回目の写しが1本も残らない割合は何%で、12本残れば何%に下がるのか？（写しの系統）

直に写した写しは20本のうち3本。どの写しも同じように残るなら、1本も残らない割合は組み合わせの式で決まる。
同じ割合で残るときを10,000回数えて式と照らし、式だけでは出ない3つ（残りやすさがちがうとき・枝が消える割合・残った写しの写しの回数）を数える。
"""
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3007
SRC = "出典：作成者が置いた架空の場（記事3007、乱数の種 2997・3007）"
N = 10000                      # 数える回数
MS = (3, 5, 8, 10, 12, 15)     # 残る本数
REMAKE = (299701, 299702, 299703, 299704, 299705)      # 場を作り直す確かめの種


def m3(v):
    """1回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回ごとの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(vals):
    """［平均, 下, 上］の並びから、平均と、下・上への長さ"""
    a = np.array(vals); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=1):
    """図の中の数字（四捨五入）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def spread(vals):
    """作り直しの値のいちばん小さいものと大きいもの"""
    return [min(vals), max(vals)]


EB = {"ecolor": INK, "elinewidth": 1, "capsize": 3}

def formula(m, k=FIRST):
    """直に写したもの k 本が、残る m 本に1本も入らない割合（%）"""
    return 100 * comb(COPIES - k, m) / comb(COPIES, m)


def count(par, order, m):
    """残った m 本について、回ごとの 100・0（直の写しが0本／枝が1つ以上まるごと消えた／3回目以上の写ししかない）と、残った枝の数・いちばん少ない写しの回数"""
    w = order[:, :m]; least = np.take_along_axis(depth(par), w, 1).min(1); br = np.take_along_axis(first_branch(par), w, 1)
    n = sum((br == b).any(1).astype(int) for b in range(FIRST))
    return {"none": 100. * (w >= FIRST).all(1), "branch_lost": 100. * (n < FIRST), "third_or_later": 100. * (least >= 3), "branches": n, "least": least}


def make(seed):
    return pick_parent(seed, N), np.random.default_rng([seed, 2]).random((N, COPIES)).argsort(1)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    par, order = make(FIELD_SEED); rows = []; keep = {}
    for m in MS:
        c = count(par, order, m); keep[m] = c
        rows.append({"kept": m, "formula_pct": formula(m), "counted_pct": m3(c["none"]), "branch_lost_pct": m3(c["branch_lost"]), "third_or_later_pct": m3(c["third_or_later"]), "least_steps_mean": m3(c["least"]),
                     "branches_1_pct": m3(100. * (c["branches"] == 1)), "branches_2_pct": m3(100. * (c["branches"] == 2)), "branches_3_pct": m3(100. * (c["branches"] == 3)),
                     "second_best_when_none_pct": m3(100. * (c["least"][c["none"] > 0] == 2)) if (c["none"] > 0).sum() > 1 else None, "none_runs": int((c["none"] > 0).sum())})
    res["by_kept"] = rows
    res["formula_first"] = [{"first": k, "kept_5_pct": formula(5, k), "kept_12_pct": formula(12, k)} for k in (1, 2, 3, 5)]
    res["formula_all"] = [{"kept": m, "formula_pct": formula(m)} for m in range(1, 21)]
    # 残りやすさを、写し1から写し20へまっすぐ変える
    g = np.random.default_rng([NO, 4]).exponential(size=(N, COPIES)); s = np.arange(COPIES) / (COPIES - 1); res["weights"] = []
    for nm, w in (("古いほど残りやすい（写し1が写し20の2倍）", 2 - s), ("新しいほど残りやすい（写し20が写し1の2倍）", 1 + s), ("新しいほど残りやすい（写し20が写し1の5倍）", 1 + 4 * s)):
        o = (g / w).argsort(1); r = {"weight": nm}
        for m in (5, 12):
            c = count(par, o, m); r[f"none_{m}"] = m3(c["none"]); r[f"branch_lost_{m}"] = m3(c["branch_lost"]); r[f"third_or_later_{m}"] = m3(c["third_or_later"])
        res["weights"].append(r)
    res["remake"] = []
    for sd in REMAKE:
        p, o = make(sd); r = {"seed": sd}
        for m in (5, 12):
            c = count(p, o, m); r[f"none_{m}"] = m3(c["none"]); r[f"branch_lost_{m}"] = m3(c["branch_lost"]); r[f"third_or_later_{m}"] = m3(c["third_or_later"])
        res["remake"].append(r)
    res["remake_range"] = {k: spread([r[k][0] for r in res["remake"]]) for k in res["remake"][0] if k != "seed"}
    json.dump(res, open(RES / "a3007_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_kept.csv", [{k: v for k, v in r.items() if k != "second_best_when_none_pct"} for r in rows]); write_csv(RES / "weights.csv", res["weights"]); write_csv(RES / "remake.csv", res["remake"])
    write_csv(DATA / "formula_all.csv", res["formula_all"])

    # 図1：残る本数と式
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); x = [r["kept"] for r in res["formula_all"]]; ax.plot(x, [r["formula_pct"] for r in res["formula_all"]], color=GRAY, lw=2, label="組み合わせの式", zorder=1)
    y, e = err([r["counted_pct"] for r in rows]); ax.scatter(MS, y, s=60, color=LIGHT, edgecolor=INK, lw=1, zorder=3, label="10,000回を数えた割合")
    for r in rows: ax.annotate(f"{r['kept']}本：{t(r['formula_pct'])}%", (r["kept"], r["formula_pct"]), xytext=(9, 7), textcoords="offset points", fontsize=10)
    ax.set_xticks(range(1, 21)); ax.set_ylim(0, 100); ax.set_xlabel("20本のうち残った写しの本数"); ax.set_ylabel("直に写した写しが1本も残らない割合（%）"); ax.legend(frameon=False); ax.set_title("どの写しも同じように残るなら、割合は組み合わせの式で決まる")
    save(fig, "a3007_formula.png", SRC + "。点のわきの数字は式の値")

    # 図2：残りやすさを変える
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); lab = ["古いほど\n2倍", "どれも\n同じ", "新しいほど\n2倍", "新しいほど\n5倍"]
    for q, m in zip(ax, (5, 12)):
        v = [res["weights"][0][f"none_{m}"], rows[MS.index(m)]["counted_pct"], res["weights"][1][f"none_{m}"], res["weights"][2][f"none_{m}"]]; y, e = err(v)
        B = q.bar(range(4), y, .62, yerr=e, color=[PURPLE, LIGHT, PURPLE, PURPLE], edgecolor=["white", INK, "white", "white"], error_kw=EB)
        for i in (0, 2, 3): B[i].set_hatch("//")
        f = formula(m)
        for i in range(4): u = y[i] + e[1, i]; q.text(i, (f if u < f < u + 6 else u) + 1.2, t(y[i]) + "%", ha="center", fontsize=11)
        q.axhline(f, color=GRAY, ls="--", lw=1.5); q.set_xticks(range(4)); q.set_xticklabels(lab); q.set_title(f"{m}本残るとき（破線は式の{t(f)}%）", fontsize=12); q.set_ylim(0, 82)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="どの写しも同じように残る"), Patch(facecolor=PURPLE, edgecolor="white", hatch="//", label="残りやすさを変えた")], frameon=False, loc="upper left")
    ax[0].set_ylabel("直に写した写しが1本も残らない割合（%）"); fig.suptitle("残りやすさがちがうと、式の値から大きく離れる", fontsize=13); fig.tight_layout()
    save(fig, "a3007_weights.png", SRC + "。細い線は10,000回の平均の幅")

    # 図3：何が失われるか
    fig, ax = plt.subplots(figsize=(9.4, 4.4)); ks = ("branch_lost_pct", "counted_pct", "third_or_later_pct"); yy = np.arange(3)[::-1]
    for m, dy, ht in ((5, .2, None), (12, -.2, "..")):
        r = rows[MS.index(m)]; v, e = err([r[k] for k in ks]); ax.barh(yy + dy, v, .36, xerr=e, color=LIGHT, edgecolor=INK, hatch=ht, error_kw=EB, label=f"{m}本残るとき")
        for a, b, c in zip(yy + dy, v, e[1]): ax.text(b + c + .9, a, t(b, 2) + "%", va="center", fontsize=10.5)
    ax.set_yticks(yy); ax.set_yticklabels(["枝が1つ以上\nまるごと消える", "直に写した写しが\n1本も残らない", "3回目以上の写ししか\n残らない"]); ax.set_xlim(0, 75); ax.set_xlabel("割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("どの写しも同じように残るときは、枝の消えることの方が多い")
    save(fig, "a3007_what_is_lost.png", SRC + "。細い線は10,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
