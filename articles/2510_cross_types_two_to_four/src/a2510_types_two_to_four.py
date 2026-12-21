"""2510 どの特徴も印の種類が2から4に増えると、狙った組み合わせの子が出る割合は何分の1になり、そろうまでの代の数はどれだけ延びるのか？（掛け合わせ）

企画143の共通の場（場の種2505）で、4つの特徴とも印の種類 k を2・4（種類ごとの野生の割合 1/k）にし、
見た目で選ぶ決まりで、4つの特徴ともいちばん弱い印が2つそろった子が初めて生まれる代を10,000回数える。
でたらめな2匹の子の割合は、場面の種2510で100万組を掛け合わせて式（1/k²）と照らす。
確かめ（置き方を変える）は2,000回。場を作り直す確かめは seed 251001〜251005。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (breed, summarize, field_check, FIELD_EXPECTED, make_freqs, wild, cross, is_rare, N_TRAITS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2510
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画143の共通の場（乱数 seed 2505）"
MAXG = 12


def ALL(k):
    return {t: k for t in range(N_TRAITS)}


def stats(gen):
    s = summarize(gen)
    s["start0"] = float((gen == 0).mean())
    for t in (1, 2, 4, 5, 6):
        s[f"share_le_{t}"] = float(np.mean(gen <= t))
    s["n_runs"] = int(len(gen))
    return s


def dist(gen, maxg=MAXG):
    c = [int((gen == g).sum()) for g in range(maxg)]
    c.append(int((np.isfinite(gen) & (gen >= maxg)).sum()))
    c.append(int(np.isinf(gen).sum()))
    return c


def pair_check(k, rng, n=1_000_000):
    """野生のでたらめな2匹の子 n 匹で、1つの特徴・4つとも狙った組み合わせになる割合"""
    fr = make_freqs(k_types=ALL(k))
    GA = wild(rng.random((n, N_TRAITS, 2)), fr)
    GB = wild(rng.random((n, N_TRAITS, 2)), fr)
    kid = cross(GA, GB, rng.random((n, N_TRAITS, 2)))
    r = is_rare(kid, fr)
    return {"k": k, "n_kids": n, "formula_one_trait": 1 / k ** 2, "sim_one_trait_by_trait": r.mean(0).tolist(),
            "sim_one_trait_mean": float(r.mean()), "formula_all4": (1 / k ** 2) ** 4,
            "sim_all4": float(r.all(1).mean()), "sim_all4_count": int(r.all(1).sum())}


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 式とでたらめな2匹の子（場面の種2510） ----
    rng = np.random.default_rng(NO)
    pc = [pair_check(k, rng) for k in (2, 3, 4)]
    out["formula"] = {"one_trait_k2": 1 / 4, "one_trait_k4": 1 / 16, "ratio_one_trait": (1 / 16) / (1 / 4),
                      "all4_k2": (1 / 4) ** 4, "all4_k4": (1 / 16) ** 4, "ratio_all4": (1 / 16) ** 4 / (1 / 4) ** 4,
                      "inv_all4_k2": 4 ** 4, "inv_all4_k4": 16 ** 4, "pair_sim": pc}

    # ---- 主な比べ：4つの特徴とも k＝2・4、10,000回 ----
    g2 = breed("look", k_types=ALL(2))["gen"]
    g4 = breed("look", k_types=ALL(4))["gen"]
    gc = breed("look")["gen"]
    same = bool(np.array_equal(np.nan_to_num(g4, nan=-2, posinf=-1), np.nan_to_num(gc, nan=-2, posinf=-1)))
    del gc
    s2, s4 = stats(g2), stats(g4)
    out["main"] = {"k2": s2, "k4": s4, "k4_equals_common_look_all_runs": same,
                   "diff_median_all": s4["median_all"] - s2["median_all"],
                   "diff_mean_reached": s4["mean_reached"] - s2["mean_reached"],
                   "ratio_mean_reached": s4["mean_reached"] / s2["mean_reached"],
                   "diff_never_pt": 100 * (s4["never"] - s2["never"]),
                   "share_k4_later_than_k2": float(np.mean(np.where(np.isinf(g4), 1e9, g4) > np.where(np.isinf(g2), 1e9, g2))),
                   "dist_labels": [str(g) for g in range(MAXG)] + [f"{MAXG}以上", "そろわない"],
                   "dist_k2": dist(g2), "dist_k4": dist(g4)}

    # ---- 確かめ（2,000回） ----
    var = []
    def add(name, gen, **info):
        s = summarize(gen)
        var.append(dict(variant=name, runs=int(len(gen)), **info, median_all=s["median_all"], mean_reached=s["mean_reached"],
                        q90_reached=s["q90_reached"], never=s["never"], start0=float((gen == 0).mean()),
                        share_le_5=float(np.mean(gen <= 5))))
    add("4つとも2種", breed("look", k_types=ALL(2), runs=2000)["gen"], kinds="all", k=2, seed=2505)
    add("4つとも3種", breed("look", k_types=ALL(3), runs=2000)["gen"], kinds="all", k=3, seed=2505)
    add("4つとも4種", breed("look", k_types=ALL(4), runs=2000)["gen"], kinds="all", k=4, seed=2505)
    add("色だけ2種", breed("look", k_types={0: 2}, runs=2000)["gen"], kinds="color", k=2, seed=2505)
    add("色だけ4種", breed("look", k_types={0: 4}, runs=2000)["gen"], kinds="color", k=4, seed=2505)
    for kk in (2, 4):
        for j in range(1, 6):
            sd = NO * 100 + j
            add(f"4つとも{kk}種・作り直す {sd}", breed("look", k_types=ALL(kk), runs=2000, seed=sd)["gen"], kinds="all", k=kk, seed=sd)
    out["variants"] = var

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(var[0].keys())
    with open(RES / "variants.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in var:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "pair_check.csv", "w", encoding="utf-8") as f:
        f.write("k,formula_one_trait,sim_one_trait_mean,formula_all4,sim_all4,sim_all4_count,n_kids\n")
        for p in pc:
            f.write(f"{p['k']},{p['formula_one_trait']:.6f},{p['sim_one_trait_mean']:.6f},{p['formula_all4']:.8f},"
                    f"{p['sim_all4']:.8f},{p['sim_all4_count']},{p['n_kids']}\n")
    m = out["main"]
    with open(DATA / "gen_dist.csv", "w", encoding="utf-8") as f:
        f.write("gen,count_k2,count_k4\n")
        for lab, c1, c2 in zip(m["dist_labels"], m["dist_k2"], m["dist_k4"]):
            f.write(f"{lab},{c1},{c2}\n")

    # ---- 図1：子の割合（式と100万匹） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ks_ = [p["k"] for p in pc]
    x = np.arange(len(ks_))
    axes[0].bar(x - 0.2, [p["formula_one_trait"] * 100 for p in pc], width=0.4, color=LIGHT, label="式 1/k²")
    axes[0].bar(x + 0.2, [p["sim_one_trait_mean"] * 100 for p in pc], width=0.4, color=BLUE, label="100万匹で数えた値")
    for xi, p in zip(x, pc):
        axes[0].text(xi, p["formula_one_trait"] * 100 + 0.8, f"1/{p['k'] ** 2}", ha="center", fontsize=10)
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"{k}種" for k in ks_])
    axes[0].set_ylim(0, 30); axes[0].set_ylabel("子の割合（%）"); axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title("1つの特徴で狙った組み合わせ", fontsize=12)
    inv = [(p["k"] ** 2) ** 4 for p in pc]
    axes[1].bar(x, inv, color=[BLUE, GRAY, ORANGE], width=0.55)
    axes[1].set_yscale("log"); axes[1].set_ylim(10, 4e5)
    for xi, v in zip(x, inv):
        axes[1].text(xi, v * 1.3, f"{v:,}匹に1匹", ha="center", fontsize=9.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"{k}種" for k in ks_])
    axes[1].set_ylabel("何匹に1匹か（式、対数の目盛り）"); axes[1].set_title("4つの特徴とも狙った組み合わせ", fontsize=12)
    fig.suptitle("野生のでたらめな2匹の子（種類ごとの割合 1/k）", y=1.02)
    save(fig, f"a{NO}_kid_share.png", SRC + "。でたらめな2匹の子は場面の種2510で100万組")

    # ---- 図2：代の数の内わけ ----
    n = len(g2)
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(m["dist_labels"]))
    ax.bar(x - 0.2, np.array(m["dist_k2"]) / n * 100, width=0.4, color=BLUE, label="4つとも2種（1/2ずつ）")
    ax.bar(x + 0.2, np.array(m["dist_k4"]) / n * 100, width=0.4, color=ORANGE, label="4つとも4種（1/4ずつ）")
    ax.set_xticks(x); ax.set_xticklabels([l.replace("以上", "\n以上").replace("そろわない", "そろわ\nない") for l in m["dist_labels"]], fontsize=9)
    ax.set_xlabel("4つの特徴とも狙った組み合わせの子が初めて生まれた代"); ax.set_ylabel("10,000回のうちの割合（%）")
    ax.axvline(s2["median_all"], color=BLUE, ls="--", lw=1); ax.axvline(s4["median_all"], color=ORANGE, ls="--", lw=1)
    ymax = max(max(m["dist_k2"]), max(m["dist_k4"])) / n * 100
    ax.set_ylim(0, ymax * 1.15)
    ax.text(s2["median_all"] + 0.1, ymax * 1.08, f"中央値{s2['median_all']:.0f}代", color=BLUE, fontsize=9)
    ax.text(s4["median_all"] + 0.1, ymax * 1.08, f"中央値{s4['median_all']:.0f}代", color=ORANGE, fontsize=9)
    ax.legend(frameon=False, fontsize=9.5, loc="center right")
    ax.set_title("そろうまでの代の数（見た目で選ぶ、10,000回）")
    save(fig, f"a{NO}_gen_dist.png", SRC, y=-0.06)

    # ---- 図3：確かめ ----
    sel = var[:5]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(sel))
    ax.barh(y, [v["mean_reached"] for v in sel], color=[BLUE, GRAY, ORANGE, LIGHT, LIGHT], height=0.55)
    for yi, v in zip(y, sel):
        ax.text(v["mean_reached"] + 0.08, yi, f"平均{v['mean_reached']:.3f}代・中央値{v['median_all']:.0f}代・そろわない{v['never'] * 100:.2f}%",
                va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in sel]); ax.invert_yaxis()
    ax.set_xlim(0, max(v["mean_reached"] for v in sel) * 2.0)
    ax.set_xlabel("代の数の平均（そろった回）")
    ax.set_title("種類を変える特徴の数で比べる（各2,000回）")
    save(fig, f"a{NO}_variants.png", SRC + "。確かめは各2,000回")
    print(json.dumps({k: m[k] for k in ("k2", "k4", "k4_equals_common_look_all_runs")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
