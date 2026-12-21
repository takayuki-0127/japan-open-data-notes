"""2509 珍しい特徴を2つ持つ子を作るのに、1つずつそろえてから合わせる順と、最初から両方を狙う順とで、要る代の数は何代違うのか？（掛け合わせ）

企画143の共通の場（場の種2505）で、狙う特徴を色と模様の2つにし、見た目で選ぶ決まりで、
「最初から両方を狙う」（点数＝色＋模様）と「1つずつ」（手もとに色の珍しい見た目がまだなければ色だけ、
あれば色を守りながら模様）の2つの順を、野生の弱い印の割合0.15で10,000回ずつ比べる。
確かめ（置き方を変える）は2,000回で数える。場を作り直す確かめは seed 250901〜250905。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (breed, summarize, field_check, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2509
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画143の共通の場（乱数 seed 2505）"
GOAL = (0, 1)
P_MAIN = 0.15
MAXG = 12


def stats(gen):
    s = summarize(gen)
    s["start0"] = float((gen == 0).mean())
    s["n_runs"] = int(len(gen))
    return s


def dist(gen, maxg=MAXG):
    """代の数の内わけ：0〜maxg−1 代、maxg 代以上（そろった回）、そろわない"""
    c = [int((gen == g).sum()) for g in range(maxg)]
    c.append(int((np.isfinite(gen) & (gen >= maxg)).sum()))
    c.append(int(np.isinf(gen).sum()))
    return c


def run_pair(runs, seed=2505, p_weak=P_MAIN, **kw):
    a = breed("look", runs=runs, seed=seed, goal=GOAL, p_weak=p_weak, **kw)["gen"]
    b = breed("look", runs=runs, seed=seed, goal=GOAL, p_weak=p_weak, order="one_by_one", **kw)["gen"]
    return a, b


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：10,000回、野生の弱い印0.15 ----
    rb = breed("look", goal=GOAL, p_weak=P_MAIN)
    ro = breed("look", goal=GOAL, p_weak=P_MAIN, order="one_by_one")
    both, obo = rb["gen"], ro["gen"]
    sb, so = stats(both), stats(obo)
    fb, fo = np.isfinite(both), np.isfinite(obo)
    pos = fb & fo & (both > 0)
    d = obo[pos] - both[pos]
    cross_tab = {"both_reached_obo_reached": int((fb & fo).sum()), "both_reached_obo_never": int((fb & ~fo).sum()),
                 "both_never_obo_reached": int((~fb & fo).sum()), "both_never_obo_never": int((~fb & ~fo).sum())}
    lost_b, lost_o = rb["lost_gen"][np.isinf(both)], ro["lost_gen"][np.isinf(obo)]
    out["main"] = {
        "p_weak": P_MAIN, "runs": int(len(both)),
        "formula_rare_share_one_trait": P_MAIN ** 2, "formula_rare_per40_one_trait": 40 * P_MAIN ** 2,
        "both": sb, "one_by_one": so,
        "diff_median_all": so["median_all"] - sb["median_all"],
        "diff_never_pt": 100 * (so["never"] - sb["never"]), "ratio_never": so["never"] / sb["never"],
        "diff_mean_reached": so["mean_reached"] - sb["mean_reached"],
        "paired_both_reached_gen_gt0": {"n": int(pos.sum()), "mean_diff": float(d.mean()),
                                         "share_obo_later": float((d > 0).mean()), "share_same": float((d == 0).mean()),
                                         "share_obo_earlier": float((d < 0).mean())},
        "cross_reached_never": cross_tab,
        "lost_gen_median": {"both": float(np.median(lost_b)), "one_by_one": float(np.median(lost_o))},
        "lost_by_gen1_share_of_never": {"both": float((lost_b <= 1).mean()), "one_by_one": float((lost_o <= 1).mean())},
        "dist_labels": [str(g) for g in range(MAXG)] + [f"{MAXG}以上", "そろわない"],
        "dist_both": dist(both), "dist_one_by_one": dist(obo),
    }
    del rb, ro

    # ---- 確かめ（2,000回） ----
    var = []
    def add(name, a, b, **info):
        x, y = summarize(a), summarize(b)
        var.append(dict(variant=name, runs=int(len(a)), **info,
                        both_median_all=x["median_all"], obo_median_all=y["median_all"],
                        both_never=x["never"], obo_never=y["never"],
                        both_mean_reached=x["mean_reached"], obo_mean_reached=y["mean_reached"],
                        both_median_reached=x["median_reached"], obo_median_reached=y["median_reached"],
                        both_start0=float((a == 0).mean()), obo_start0=float((b == 0).mean())))
    a, b = run_pair(2000)
    add("主な置き方を2,000回", a, b, p_weak=0.15, n=40, kids=4, seed=2505)
    a, b = run_pair(2000, p_weak=0.25)
    add("共通の場の0.25", a, b, p_weak=0.25, n=40, kids=4, seed=2505)
    a, b = run_pair(2000, kids=2)
    add("1組2匹", a, b, p_weak=0.15, n=40, kids=2, seed=2505)
    a, b = run_pair(2000, n=20)
    add("手もと20匹", a, b, p_weak=0.15, n=20, kids=4, seed=2505)
    for k in range(1, 6):
        sd = NO * 100 + k
        a, b = run_pair(2000, seed=sd)
        add(f"場を作り直す {sd}", a, b, p_weak=0.15, n=40, kids=4, seed=sd)
    out["variants"] = var

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(var[0].keys())
    with open(RES / "variants.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in var:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    m = out["main"]
    with open(DATA / "gen_dist.csv", "w", encoding="utf-8") as f:
        f.write("gen,count_both,count_one_by_one\n")
        for lab, c1, c2 in zip(m["dist_labels"], m["dist_both"], m["dist_one_by_one"]):
            f.write(f"{lab},{c1},{c2}\n")

    # ---- 図1：代の数の内わけ ----
    n = len(both)
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(m["dist_labels"]))
    ax.bar(x - 0.2, np.array(m["dist_both"]) / n * 100, width=0.4, color=BLUE, label="最初から両方を狙う")
    ax.bar(x + 0.2, np.array(m["dist_one_by_one"]) / n * 100, width=0.4, color=ORANGE, label="1つずつ（色→模様）")
    ax.set_xticks(x); ax.set_xticklabels([l.replace("以上", "\n以上").replace("そろわない", "そろわ\nない") for l in m["dist_labels"]], fontsize=9)
    ax.set_xlabel("色と模様の両方が珍しい子が初めて生まれた代"); ax.set_ylabel("10,000回のうちの割合（%）")
    ax.set_ylim(0, max(max(m["dist_both"]), max(m["dist_one_by_one"])) / n * 100 * 1.18)
    for xi, v in [(x[-1] - 0.2, m["dist_both"][-1]), (x[-1] + 0.2, m["dist_one_by_one"][-1])]:
        ax.text(xi, v / n * 100 + 0.4, f"{v / n * 100:.2f}%", ha="center", fontsize=8.5)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("2つの順の代の数（野生の弱い印0.15、見た目で選ぶ）")
    save(fig, f"a{NO}_gen_dist.png", SRC + "。野生の弱い印の割合を0.15に置いた", y=-0.06)

    # ---- 図2：そろった割合の積み上がり ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    gg = np.arange(0, 21)
    for g, c, lab in [(both, BLUE, "最初から両方を狙う"), (obo, ORANGE, "1つずつ（色→模様）")]:
        ax.step(gg, [100 * np.mean(g <= t) for t in gg], where="post", color=c, lw=2, label=lab)
    ax.axhline(50, color=GRAY, lw=1, ls="--")
    ax.text(20, 51.5, "半分の回", ha="right", fontsize=9, color=GRAY)
    ax.set_xlim(0, 20); ax.set_ylim(0, 100); ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("代の数"); ax.set_ylabel("その代までにそろった回（%）")
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("その代までに両方が珍しい子が生まれた回の割合（10,000回）")
    save(fig, f"a{NO}_cum_reached.png", SRC + "。野生の弱い印の割合を0.15に置いた")

    # ---- 図3：置き方を変えた確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    labs = [v["variant"].replace("場を作り直す ", "作り直し\n").replace("主な置き方を2,000回", "主な置き方\n（2,000回）")
            .replace("共通の場の0.25", "弱い印\n0.25").replace("1組2匹", "1組\n2匹").replace("手もと20匹", "手もと\n20匹") for v in var]
    y = np.arange(len(var))
    axes[0].barh(y - 0.2, [v["both_never"] * 100 for v in var], height=0.4, color=BLUE, label="最初から両方")
    axes[0].barh(y + 0.2, [v["obo_never"] * 100 for v in var], height=0.4, color=ORANGE, label="1つずつ")
    axes[0].set_yticks(y); axes[0].set_yticklabels(labs, fontsize=8); axes[0].invert_yaxis()
    axes[0].set_xlabel("そろわない回（%）"); axes[0].set_title("そろわない回", fontsize=12)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fin = lambda v: v if np.isfinite(v) else 0.0
    xmax = max(max(fin(v["both_median_all"]), fin(v["obo_median_all"])) for v in var) * 1.25
    axes[1].barh(y - 0.2, [fin(v["both_median_all"]) for v in var], height=0.4, color=BLUE)
    axes[1].barh(y + 0.2, [fin(v["obo_median_all"]) for v in var], height=0.4, color=ORANGE)
    for yi, v in zip(y, var):
        for dy, key in [(-0.2, "both_median_all"), (0.2, "obo_median_all")]:
            t = f"{v[key]:.0f}" if np.isfinite(v[key]) else "なし（半分以上そろわない）"
            axes[1].text(fin(v[key]) + xmax * 0.01, yi + dy, t, va="center", fontsize=8)
    axes[1].set_yticks(y); axes[1].set_yticklabels([]); axes[1].invert_yaxis()
    axes[1].set_xlim(0, xmax)
    axes[1].set_xlabel("代の数の中央値（そろわない回を含む）"); axes[1].set_title("中央値", fontsize=12)
    fig.suptitle("置き方を変えた確かめ（各2,000回）", y=1.01)
    save(fig, f"a{NO}_variants.png", SRC + "。確かめは各2,000回")
    print(json.dumps({k: out["main"][k] for k in ("both", "one_by_one", "diff_median_all")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
