"""2511 ゲームの中の突然の変わり1%を入れると、弱い印を持つ親が1匹もいない始めから、珍しい特徴の子が初めて出るまでに平均何代かかるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の始めの40匹の色の印を全部強い印にし、狙う特徴を色だけにして、
子が受け取った強い印が1%でいちばん弱い印に変わる置き方で、見た目で選ぶ決まりで10,000回数える。
確かめ（置き方を変える）は2,000回。場を作り直す確かめは seed 251101〜251105。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (breed, summarize, field_check, FIELD_EXPECTED, start_pool, p_at_least_one, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2511
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画143の共通の場（乱数 seed 2505）"
GOAL = (0,)


def no_weak_start(runs, n, seed=2505):
    p = start_pool(seed=seed, runs=runs, n=n)
    p[:, :, 0, :] = 0
    return p


def stats(gen):
    s = summarize(gen)
    g = gen[np.isfinite(gen)]
    s.update(median_all=float(s["median_all"]), q10_reached=float(q_inv(g, 0.1)), q75_reached=float(q_inv(g, 0.75)),
             q99_reached=float(q_inv(g, 0.99)), max_reached=float(g.max()), min_reached=float(g.min()), n_runs=int(len(gen)))
    return s


def run(mut, runs, n=40, kids=4, seed=2505):
    st = no_weak_start(runs, n, seed)
    return breed("look", runs=runs, seed=seed, goal=GOAL, n=n, kids=kids, mut=mut, start=st)["gen"]


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な数え：突然の変わり1%、10,000回 ----
    st = no_weak_start(10000, 40)
    start_weak_color = int((st[:, :, 0, :] == 1).sum())
    del st
    g1 = run(0.01, 10000)
    s1 = stats(g1)
    n_letters = 40 // 2 * 4 * 2
    out["formula"] = {"kids_per_gen": 80, "letters_per_gen": n_letters, "mut": 0.01,
                      "expected_changes_gen1": n_letters * 0.01,
                      "p_at_least_one_change_gen1": p_at_least_one(0.01, n_letters),
                      "p_one_kid_rare_gen1": 0.01 ** 2,
                      "p_any_of80_rare_gen1": p_at_least_one(0.01 ** 2, 80),
                      "sim_share_gen1": float(np.mean(g1 == 1))}
    hist_max = int(s1["max_reached"])
    out["main"] = {"start_weak_color_letters": start_weak_color, "mut1": s1,
                   "hist_gen": list(range(1, hist_max + 1)),
                   "hist_count": [int((g1 == g).sum()) for g in range(1, hist_max + 1)],
                   "share_by_gen5": float(np.mean(g1 <= 5)), "share_by_gen10": float(np.mean(g1 <= 10)),
                   "share_by_gen20": float(np.mean(g1 <= 20))}

    # ---- 確かめ（2,000回） ----
    var = []
    def add(name, gen, **info):
        s = stats(gen)
        var.append(dict(variant=name, runs=int(len(gen)), **info, mean_reached=s["mean_reached"], median_all=s["median_all"],
                        q90_reached=s["q90_reached"], reached=s["reached"], capped=s["capped"], max_reached=s["max_reached"]))
        return gen
    add("1%（主な置き方を2,000回）", run(0.01, 2000), mut=0.01, n=40, kids=4, seed=2505)
    g05 = add("0.5%", run(0.005, 2000), mut=0.005, n=40, kids=4, seed=2505)
    add("2%", run(0.02, 2000), mut=0.02, n=40, kids=4, seed=2505)
    add("手もと20匹", run(0.01, 2000, n=20), mut=0.01, n=20, kids=4, seed=2505)
    add("1組2匹", run(0.01, 2000, kids=2), mut=0.01, n=40, kids=2, seed=2505)
    for j in range(1, 6):
        sd = NO * 100 + j
        add(f"作り直す {sd}", run(0.01, 2000, seed=sd), mut=0.01, n=40, kids=4, seed=sd)
    for v in var:
        v["ratio_mean_to_1pct_2000"] = v["mean_reached"] / var[0]["mean_reached"]
    out["variants"] = var
    out["cum_mut05_2000"] = [float(np.mean(g05 <= t)) for t in range(0, 61)]
    out["cum_mut1_10000"] = [float(np.mean(g1 <= t)) for t in range(0, 61)]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(var[0].keys())
    with open(RES / "variants.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in var:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    m = out["main"]
    with open(DATA / "first_rare_gen.csv", "w", encoding="utf-8") as f:
        f.write("gen,count_mut1_10000\n")
        for g, c in zip(m["hist_gen"], m["hist_count"]):
            f.write(f"{g},{c}\n")
    with open(DATA / "cum_reached.csv", "w", encoding="utf-8") as f:
        f.write("gen,share_mut1_10000,share_mut05_2000\n")
        for t in range(61):
            f.write(f"{t},{out['cum_mut1_10000'][t]:.6f},{out['cum_mut05_2000'][t]:.6f}\n")

    # ---- 図1：初めて出た代の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.bar(m["hist_gen"], np.array(m["hist_count"]) / 100, color=BLUE, width=0.85)
    ax.axvline(s1["mean_reached"], color=ORANGE, lw=1.6)
    ax.axvline(s1["median_all"], color=INK, lw=1.2, ls="--")
    ax.axvline(s1["q90_reached"], color=GRAY, lw=1.2, ls=":")
    top = max(m["hist_count"]) / 100
    ax.text(s1["mean_reached"] + 0.3, top * 1.08, f"平均 {s1['mean_reached']:.3f}代", color=ORANGE, fontsize=9)
    ax.text(s1["median_all"] - 0.3, top * 1.08, f"中央値 {s1['median_all']:.0f}代", color=INK, fontsize=9, ha="right")
    ax.text(s1["q90_reached"] + 0.3, top * 0.6, f"90%点 {s1['q90_reached']:.0f}代", color=GRAY, fontsize=9)
    ax.set_xlim(0, min(hist_max, 45) + 1); ax.set_ylim(0, top * 1.16)
    ax.set_xlabel("色の珍しい見た目の子が初めて生まれた代"); ax.set_ylabel("10,000回のうちの割合（%）")
    ax.set_title("突然の変わり1%：弱い印がない始めから初めて出るまで")
    save(fig, f"a{NO}_first_rare_hist.png", SRC + "。突然の変わり1%、見た目で選ぶ" +
         (f"。{min(hist_max, 45)}代より後（最大{hist_max}代）は図の外" if hist_max > 45 else ""))

    # ---- 図2：その代までに出た割合（1%と0.5%） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    t = np.arange(61)
    ax.step(t, np.array(out["cum_mut1_10000"]) * 100, where="post", color=BLUE, lw=2, label="1%（10,000回）")
    ax.step(t, np.array(out["cum_mut05_2000"]) * 100, where="post", color=ORANGE, lw=2, label="0.5%（2,000回）")
    ax.axhline(50, color=GRAY, lw=1, ls="--"); ax.axhline(90, color=GRAY, lw=1, ls=":")
    ax.text(60, 51.5, "半分の回", ha="right", fontsize=9, color=GRAY); ax.text(60, 91.5, "9割の回", ha="right", fontsize=9, color=GRAY)
    ax.set_xlim(0, 60); ax.set_ylim(0, 102)
    ax.set_xlabel("代の数"); ax.set_ylabel("その代までに出た回（%）")
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("その代までに色の珍しい見た目の子が出た回の割合")
    save(fig, f"a{NO}_cum_reached.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(var))
    cols = [BLUE, ORANGE, GREEN, GRAY, GRAY] + [LIGHT] * 5
    ax.barh(y, [v["mean_reached"] for v in var], color=cols, height=0.6)
    for yi, v in zip(y, var):
        ax.text(v["mean_reached"] + 0.2, yi, f"{v['mean_reached']:.3f}代（中央値{v['median_all']:.0f}・90%点{v['q90_reached']:.0f}）",
                va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in var], fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, max(v["mean_reached"] for v in var) * 1.55)
    ax.set_xlabel("初めて出るまでの代の数の平均")
    ax.set_title("置き方を変えた確かめ（各2,000回）")
    save(fig, f"a{NO}_variants.png", SRC + "。確かめは各2,000回")
    print(json.dumps(s1, ensure_ascii=False))


if __name__ == "__main__":
    main()
