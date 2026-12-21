"""2512 遊ぶ人の選び方3通り（見た目で選ぶ／子の出方から親の印を見抜いて選ぶ／でたらめ）で、4つの特徴がそろうまでの代の数の中央値は何代違うのか？（掛け合わせ）

企画143の共通の場（場の種2505）のまま、選び方の決まり3通りで、4つの特徴とも珍しい子が初めて生まれる代を10,000回ずつ数える。
中央値は、そろわない回をいちばん遅いとして含めた全10,000回の中央値。「でたらめに組む」は組をでたらめにし、残す子は見た目で選ぶ。
確かめ（置き方を変える）は2,000回。場を作り直す確かめは seed 251201〜251205。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (breed, summarize, field_check, FIELD_EXPECTED, RULES, RULE_JP, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2512
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画143の共通の場（乱数 seed 2505）"
MAXG = 12
COL = {"look": BLUE, "infer": GREEN, "random": ORANGE}


def stats(gen):
    s = summarize(gen)
    s["start0"] = float((gen == 0).mean())
    s["q25_all"] = float(q_inv(np.where(np.isnan(gen), np.inf, gen), 0.25))
    s["q75_all"] = float(q_inv(np.where(np.isnan(gen), np.inf, gen), 0.75))
    s["q90_all"] = float(q_inv(np.where(np.isnan(gen), np.inf, gen), 0.9))
    for t in (4, 5, 6, 7):
        s[f"share_le_{t}"] = float(np.mean(gen <= t))
    s["n_runs"] = int(len(gen))
    return s


def dist(gen, maxg=MAXG):
    c = [int((gen == g).sum()) for g in range(maxg)]
    c.append(int((np.isfinite(gen) & (gen >= maxg)).sum()))
    c.append(int(np.isinf(gen).sum()))
    return c


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な比べ：3通り、10,000回 ----
    G = {}
    for r in RULES:
        G[r] = breed(r)["gen"]
    S = {r: stats(G[r]) for r in RULES}
    big = lambda g: np.where(np.isinf(g), 1e9, g)
    pair = {}
    for a, b in [("look", "infer"), ("look", "random"), ("infer", "random")]:
        x, y = big(G[a]), big(G[b])
        pair[f"{a}_vs_{b}"] = {"share_a_earlier": float(np.mean(x < y)), "share_same": float(np.mean(x == y)),
                               "share_a_later": float(np.mean(x > y))}
    out["main"] = {
        "stats": S,
        "diff_median_all": {"random_minus_look": S["random"]["median_all"] - S["look"]["median_all"],
                            "random_minus_infer": S["random"]["median_all"] - S["infer"]["median_all"],
                            "look_minus_infer": S["look"]["median_all"] - S["infer"]["median_all"]},
        "diff_mean_reached": {"random_minus_look": S["random"]["mean_reached"] - S["look"]["mean_reached"],
                              "look_minus_infer": S["look"]["mean_reached"] - S["infer"]["mean_reached"]},
        "never_pt": {"look_minus_infer": 100 * (S["look"]["never"] - S["infer"]["never"]),
                     "random_minus_infer": 100 * (S["random"]["never"] - S["infer"]["never"])},
        "never_ratio": {"look_over_infer": S["look"]["never"] / S["infer"]["never"],
                        "random_over_infer": S["random"]["never"] / S["infer"]["never"]},
        "paired_same_run": pair,
        "dist_labels": [str(g) for g in range(MAXG)] + [f"{MAXG}以上", "そろわない"],
        "dist": {r: dist(G[r]) for r in RULES},
    }

    # ---- 確かめ（2,000回） ----
    var = []
    def add(name, rule, gen, **info):
        s = summarize(gen)
        var.append(dict(variant=name, rule=rule, runs=int(len(gen)), **info, median_all=s["median_all"],
                        median_reached=s["median_reached"], mean_reached=s["mean_reached"], q90_reached=s["q90_reached"],
                        never=s["never"], capped=s["capped"], share_le_5=float(np.mean(gen <= 5))))
    for r in RULES:
        add("主な置き方を2,000回", r, breed(r, runs=2000)["gen"], kids=4, keep="既定", seed=2505)
    add("残す子まででたらめ", "random", breed("random", runs=2000, keep_rule="random")["gen"], kids=4, keep="でたらめ", seed=2505)
    for r in RULES:
        add("1組2匹", r, breed(r, runs=2000, kids=2)["gen"], kids=2, keep="既定", seed=2505)
    for j in range(1, 6):
        sd = NO * 100 + j
        for r in RULES:
            add(f"作り直す {sd}", r, breed(r, runs=2000, seed=sd)["gen"], kids=4, keep="既定", seed=sd)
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
        f.write("gen," + ",".join(f"count_{r}" for r in RULES) + "\n")
        for i, lab in enumerate(m["dist_labels"]):
            f.write(lab + "," + ",".join(str(m["dist"][r][i]) for r in RULES) + "\n")

    # ---- 図1：代の数の内わけ ----
    n = 10000
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(m["dist_labels"]))
    for i, r in enumerate(RULES):
        ax.bar(x + (i - 1) * 0.27, np.array(m["dist"][r]) / n * 100, width=0.27, color=COL[r], label=RULE_JP[r])
    ax.set_xticks(x); ax.set_xticklabels([l.replace("以上", "\n以上").replace("そろわない", "そろわ\nない") for l in m["dist_labels"]], fontsize=9)
    ax.set_xlabel("4つの特徴とも珍しい子が初めて生まれた代"); ax.set_ylabel("10,000回のうちの割合（%）")
    ax.set_ylim(0, max(max(v) for v in m["dist"].values()) / n * 100 * 1.15)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("選び方3通りの代の数（10,000回ずつ）")
    save(fig, f"a{NO}_gen_dist.png", SRC, y=-0.06)

    # ---- 図2：中央値・平均・そろわない ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    lab = [RULE_JP[r] for r in RULES]
    x = np.arange(3)
    axes[0].bar(x - 0.2, [S[r]["median_all"] for r in RULES], width=0.4, color=[COL[r] for r in RULES], label="中央値（全回）")
    axes[0].bar(x + 0.2, [S[r]["mean_reached"] for r in RULES], width=0.4, color=[COL[r] for r in RULES], alpha=0.45, label="平均（そろった回）")
    for xi, r in zip(x, RULES):
        axes[0].text(xi - 0.2, S[r]["median_all"] + 0.15, f"{S[r]['median_all']:.0f}", ha="center", fontsize=9)
        axes[0].text(xi + 0.2, S[r]["mean_reached"] + 0.15, f"{S[r]['mean_reached']:.3f}", ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(lab, fontsize=9.5); axes[0].set_ylim(0, 9.5)
    axes[0].set_ylabel("代の数"); axes[0].set_title("濃い棒＝中央値（全回）、薄い棒＝平均（そろった回）", fontsize=10.5)
    axes[1].bar(x, [S[r]["never"] * 100 for r in RULES], width=0.55, color=[COL[r] for r in RULES])
    for xi, r in zip(x, RULES):
        axes[1].text(xi, S[r]["never"] * 100 + 0.15, f"{S[r]['never'] * 100:.2f}%", ha="center", fontsize=9)
    axes[1].set_xticks(x); axes[1].set_xticklabels(lab, fontsize=9.5); axes[1].set_ylim(0, 9)
    axes[1].set_ylabel("10,000回のうちの割合（%）"); axes[1].set_title("そろわない回", fontsize=11)
    save(fig, f"a{NO}_summary.png", SRC)

    # ---- 図3：場を作り直した確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    names = ["主な置き方を2,000回"] + [f"作り直す {NO * 100 + j}" for j in range(1, 6)]
    xx = np.arange(len(names))
    for i, r in enumerate(RULES):
        vals = [next(v for v in var if v["variant"] == nm and v["rule"] == r)["median_all"] for nm in names]
        ax.bar(xx + (i - 1) * 0.27, vals, width=0.27, color=COL[r], label=RULE_JP[r])
        for xi, vv in zip(xx, vals):
            ax.text(xi + (i - 1) * 0.27, vv + 0.1, f"{vv:.0f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels([nm.replace("主な置き方を2,000回", "場の種2505\n（2,000回）").replace("作り直す ", "作り直し\n") for nm in names], fontsize=9)
    ax.set_ylim(0, 9); ax.set_ylabel("代の数の中央値（全回）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title("場を作り直しても中央値は同じか（各2,000回）")
    save(fig, f"a{NO}_rebuild_median.png", SRC + "。確かめは各2,000回", y=-0.07)
    print(json.dumps({r: S[r] for r in RULES}, ensure_ascii=False))


if __name__ == "__main__":
    main()
