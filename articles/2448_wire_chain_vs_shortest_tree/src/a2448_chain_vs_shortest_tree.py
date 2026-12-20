"""2448 1か所から近い機器を1つずつつなぎ足していくのと、全体で短い線から順に足していくのとで、線の合計は違うのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、真ん中 (50,30) に親の盤。
一様の置き方200通りの先頭100か所で、通路に沿う長さ（|dx|+|dy|）を使い、次の3つのつなぎ方の合計を数える。
 ① 木のどこからでも：親の盤から始め、まだつないでいない機器のうち、木のどこかにいちばん近いものを足す（common.mst）
 ② 数珠つなぎ：親の盤から始め、最後につないだ機器から、まだつないでいない機器のうちいちばん近いものへ足す
 全体の決まり：全部の組の線を短い順に並べ、輪を作らないものを足す（いちばん短い木）
主な数える量は②が全体の決まりより何%長いか。①と全体の決まりの差（作りどおり0）も出す。
確かめ：塊の置き方、機器30・300か所、出発を親の盤でなく機器1にした場合。
この場面は場面の乱数を使わない（場面の種2448は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, dmat, field_check, q_inv, FIELD_EXPECTED, HUB, W, H, N_DEF,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2448
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画138の共通の場（架空の平面100m×60m、場の種2445）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def chain(P, start=0, D=None):
    """② 数珠つなぎ：最後につないだ点から、まだつないでいない点のうちいちばん近い点へ足す。
    返り値：合計、足した順の線の長さ、足した順の点の番号（出発点を含む）"""
    D = dmat(P) if D is None else D
    m = len(P); used = np.zeros(m, bool); used[start] = True; cur = start
    steps = np.empty(m - 1); order = [start]
    for t in range(m - 1):
        c = np.where(used, np.inf, D[cur]); j = int(np.argmin(c))
        steps[t] = c[j]; used[j] = True; cur = j; order.append(j)
    return float(steps.sum()), steps, order


def shortest_first(P, D=None):
    """全体の決まり：全部の組の線を短い順に並べ、輪を作らないものを足す"""
    D = dmat(P) if D is None else D
    m = len(P); iu = np.triu_indices(m, 1); w = D[iu]; o = np.argsort(w, kind="stable")
    par = list(range(m))

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    tot = 0.0; cnt = 0; used_w = []
    for e in o:
        a, b = root(int(iu[0][e])), root(int(iu[1][e]))
        if a != b:
            par[a] = b; tot += float(w[e]); used_w.append(float(w[e])); cnt += 1
            if cnt == m - 1:
                break
    return tot, np.array(used_w)


def run(P, n, with_global=False):
    """置き方ごとの ① と ②（親の盤から・機器1から）の合計。with_global なら全体の決まりも"""
    t1, t2, t2d, gl, lg1, lg2, top1, top2 = [], [], [], [], [], [], [], []
    for r in range(len(P)):
        Q = with_hub(P[r, :n]); D = dmat(Q)
        tot, par, el = mst(Q, D=D)
        c, steps, _ = chain(Q, 0, D)
        cd, _, _ = chain(Q, 1, D)
        t1.append(tot); t2.append(c); t2d.append(cd)
        lg1.append(el[1:].max()); lg2.append(steps.max())
        top1.append(np.sort(el[1:])[-10:].sum()); top2.append(np.sort(steps)[-10:].sum())
        if with_global:
            gl.append(shortest_first(Q, D)[0])
    return {k: np.array(v) for k, v in dict(tree=t1, chain=t2, chain_dev1=t2d, glob=gl, long_tree=lg1, long_chain=lg2,
                                             top10_tree=top1, top10_chain=top2).items()}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = make_field()

    u = run(uni, N_DEF, with_global=True)
    print("main", round(time.time() - t0, 1))
    longer = (u["chain"] / u["tree"] - 1) * 100
    out["main"] = {
        "tree_rule1_anywhere": summ(u["tree"]), "global_shortest_first": summ(u["glob"]),
        "rule1_minus_global_maxabs": float(np.max(np.abs(u["tree"] - u["glob"]))),
        "chain_rule2": summ(u["chain"]),
        "chain_longer_pct_of_means": float((u["chain"].mean() / u["tree"].mean() - 1) * 100),
        "chain_longer_pct_per_layout": summ(longer),
        "chain_minus_tree_m": summ(u["chain"] - u["tree"]),
        "layouts_chain_longer_pct": float(np.mean(u["chain"] > u["tree"]) * 100),
        "longest_edge_tree": summ(u["long_tree"]), "longest_edge_chain": summ(u["long_chain"]),
        "top10_edges_tree": summ(u["top10_tree"]), "top10_edges_chain": summ(u["top10_chain"]),
        "chain_from_device1": summ(u["chain_dev1"]),
        "chain_from_device1_longer_pct_of_means": float((u["chain_dev1"].mean() / u["tree"].mean() - 1) * 100),
    }

    rob = []

    def add(name, place, n, start, res, key="chain"):
        lp = (res[key] / res["tree"] - 1) * 100
        rob.append({"variant": name, "placement": place, "n": n, "start": start,
                    "tree_mean": float(res["tree"].mean()), "chain_mean": float(res[key].mean()),
                    "longer_pct_of_means": float((res[key].mean() / res["tree"].mean() - 1) * 100),
                    "longer_pct_per_layout_mean": float(lp.mean()),
                    "longer_pct_q10": float(q_inv(lp, 0.1)), "longer_pct_q90": float(q_inv(lp, 0.9))})

    add("一様・100か所・親の盤から（主な比べ）", "uniform", 100, "hub", u)
    add("一様・100か所・機器1から", "uniform", 100, "device1", u, "chain_dev1")
    c = run(clu, N_DEF)
    add("塊・100か所・親の盤から", "clustered", 100, "hub", c)
    add("塊・100か所・機器1から", "clustered", 100, "device1", c, "chain_dev1")
    print("clustered", round(time.time() - t0, 1))
    for n in (30, 300):
        add(f"一様・{n}か所・親の盤から", "uniform", n, "hub", run(uni, n))
        add(f"塊・{n}か所・親の盤から", "clustered", n, "hub", run(clu, n))
        print("n", n, round(time.time() - t0, 1))
    out["robust"] = rob

    # 足した順の線の長さ（②、200通りの平均）
    step_mean = np.zeros(N_DEF)
    for r in range(len(uni)):
        step_mean += chain(with_hub(uni[r, :N_DEF]))[1]
    step_mean /= len(uni)
    out["chain_step_mean_first10"] = float(step_mean[:10].mean())
    out["chain_step_mean_last10"] = float(step_mean[-10:].mean())
    out["chain_step_mean_last1"] = float(step_mean[-1])
    out["tree_edge_mean"] = float(u["tree"].mean() / N_DEF)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "layouts_totals.csv", "w", encoding="utf-8") as f:
        f.write("layout,tree_rule1,global_shortest_first,chain_rule2,chain_longer_pct,chain_from_device1\n")
        for r in range(len(uni)):
            f.write(f"{r + 1},{u['tree'][r]:.6f},{u['glob'][r]:.6f},{u['chain'][r]:.6f},{longer[r]:.6f},{u['chain_dev1'][r]:.6f}\n")
    with open(DATA / "chain_step_mean.csv", "w", encoding="utf-8") as f:
        f.write("step,chain_edge_mean_m\n")
        for i, v in enumerate(step_mean):
            f.write(f"{i + 1},{v:.6f}\n")

    # ---- 図1：置き方1のいちばん短い木と数珠つなぎ ----
    Q = with_hub(uni[0, :N_DEF]); tot, par, el = mst(Q); ctot, steps, order = chain(Q)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, kind in zip(axes, ["tree", "chain"]):
        if kind == "tree":
            segs = [(Q[par[i]], Q[i]) for i in range(1, len(Q))]
            col, ttl = ORANGE, f"①木のどこからでも足す＝いちばん短い木　{tot:,.1f}m"
        else:
            segs = [(Q[order[t]], Q[order[t + 1]]) for t in range(len(order) - 1)]
            col, ttl = BLUE, f"②最後の1か所から足す（数珠つなぎ）　{ctot:,.1f}m"
        for a, b in segs:
            ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=col, lw=0.8)
        ax.scatter(Q[1:, 0], Q[1:, 1], s=9, color=INK, zorder=3)
        ax.scatter([HUB[0]], [HUB[1]], s=60, marker="s", color=GREEN, zorder=4)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_title(ttl, fontsize=10.5)
    fig.suptitle("一様の置き方1・100か所（■は親の盤、線は縦と横の通路に沿う）", y=1.02)
    save(fig, f"a{NO}_layout1_tree_vs_chain.png", SRC + "。置き方1の図")

    # ---- 図2：置き方ごとの長くなる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(longer, bins=np.arange(np.floor(longer.min() / 2) * 2, longer.max() + 2, 2), color=BLUE, alpha=0.85)
    ax.annotate(f"平均 {longer.mean():.2f}%", xy=(longer.mean(), ax.get_ylim()[1] * 0.8),
                xytext=(longer.mean() + 7, ax.get_ylim()[1] * 0.8), fontsize=9, va="center",
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.axvline(longer.mean(), color=INK, lw=1.2)
    ax.set_xlabel("②数珠つなぎが、いちばん短い木より長い割合（%）"); ax.set_ylabel("置き方の数")
    ax.set_title("置き方200通りごとの長くなる割合（一様・100か所）")
    save(fig, f"a{NO}_longer_hist.png", SRC + "。①木のどこからでも足す決まりは、全体の決まりと同じ合計（差0）")

    # ---- 図3：数珠つなぎの、足した順の線の長さ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(np.arange(1, N_DEF + 1), step_mean, color=BLUE, lw=1.4, label="②数珠つなぎの t 本目の線（200通りの平均）")
    ax.axhline(out["tree_edge_mean"], color=ORANGE, ls="--", lw=1.2,
               label=f"いちばん短い木の線1本の平均（{out['tree_edge_mean']:.2f}m）")
    ax.set_xlim(0, N_DEF + 1); ax.set_ylim(0, step_mean.max() * 1.1)
    ax.set_xlabel("足した順（本目）"); ax.set_ylabel("線の長さ（m）")
    ax.set_title("数珠つなぎは、終わり近くで遠くへ飛ぶ線が増える")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_chain_steps.png", SRC + "。一様の置き方・100か所")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
