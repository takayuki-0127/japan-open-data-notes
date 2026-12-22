"""2684 10,000場面のうち消える割合がいちばん高い1%の場面では、全場面の平均の何倍の音が消えるのか？（同時に鳴る音）

企画157の共通の場（場の種2673、1秒に40・上限32・新しい音を鳴らさない・10,000場面）。どの場面も同じ置き方。
場面ごとの消える割合（scene_pct）の高い順に100場面（同じ値は場面の番号の小さい順）を取り、
「何倍」＝その100場面の割合の平均÷全場面の割合の平均。
確かめ：合計どうしの比、上位5%・0.1%、場を作り直す（2684×100＋1）、
場面ごとに速さを変える場（速さ＝np.random.default_rng(2684).uniform(5, 80, 10000)、場の種2673）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, scene_pct, q_inv, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2684。企画157の共通の場、乱数 seed 2673）"
SHARES = (0.05, 0.01, 0.001)


def top_stats(o, rates=None):
    sp = scene_pct(o)
    N = len(sp)
    order = np.argsort(-sp, kind="stable")
    allm = float(np.nanmean(sp))
    pooled = float(loss_pct(o))
    res = {"all_scene_mean_pct": allm, "all_pooled_pct": pooled, "q99_pct": float(q_inv(sp, 0.99)),
           "q50_pct": float(q_inv(sp, 0.5)), "min_pct": float(np.nanmin(sp)), "max_pct": float(np.nanmax(sp)),
           "n_mean_all": float(o["n"].mean()), "corr_n_vs_scene_pct": float(np.corrcoef(o["n"], sp)[0, 1]), "tops": []}
    if rates is not None:
        res["rate_mean_all"] = float(np.mean(rates))
    for s in SHARES:
        k = int(round(N * s))
        top = order[:k]
        r = {"share": s, "k": k, "top_scene_mean_pct": float(sp[top].mean()),
             "ratio_scene_mean": float(sp[top].mean() / allm),
             "top_pooled_pct": float(o["lost"][top].sum() / o["n"][top].sum() * 100),
             "ratio_pooled": float(o["lost"][top].sum() / o["n"][top].sum() * 100 / pooled),
             "top_min_pct": float(sp[top].min()), "n_mean_top": float(o["n"][top].mean())}
        if rates is not None:
            r["rate_mean_top"] = float(np.mean(np.asarray(rates)[top]))
        res["tops"].append(r)
    return res, sp, order


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    F = make_field()
    o = simulate(F["t"], F["dur"], 32)
    del F
    main_, sp, order = top_stats(o)
    n_all = o["n"].copy()
    top100 = order[:100]
    out["main"] = main_
    print("main", round(time.time() - t0, 1), flush=True)

    # 来た音の数ごとの消える割合（図2・data）
    nb = np.arange(320, 520, 10)
    by_n = []
    for a, b in zip(nb[:-1], nb[1:]):
        msk = (n_all >= a) & (n_all < b)
        if msk.sum() > 0:
            by_n.append({"n_from": int(a), "n_to": int(b), "scenes": int(msk.sum()), "scene_pct_mean": float(sp[msk].mean()),
                         "top1_scenes": int(np.isin(np.nonzero(msk)[0], top100).sum())})
    out["by_n"] = by_n

    # 場の作り直し
    F2 = make_field(seed=2684 * 100 + 1)
    o2 = simulate(F2["t"], F2["dur"], 32)
    del F2
    r2, _, _ = top_stats(o2)
    out["refield_268401"] = r2
    print("refield", round(time.time() - t0, 1), flush=True)

    # 場面ごとに速さを変える場
    rates = np.random.default_rng(2684).uniform(5, 80, 10000)
    Fv = make_field(rate=rates)
    ov = simulate(Fv["t"], Fv["dur"], 32)
    del Fv
    rv, spv, orderv = top_stats(ov, rates)
    out["varying_rate"] = rv
    print("varying", round(time.time() - t0, 1), flush=True)

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    tops = [dict(field="same_rate_2673", **r) for r in main_["tops"]] + \
           [dict(field="refield_268401", **r) for r in r2["tops"]] + \
           [dict(field="varying_rate_5_80", **{k: v for k, v in r.items() if k != "rate_mean_top"}) for r in rv["tops"]]
    wcsv(RES / "tops.csv", tops)
    wcsv(RES / "by_n.csv", by_n)
    with open(DATA / "scene_loss.csv", "w", encoding="utf-8") as f:
        f.write("scene,n,lost,scene_pct,top1\n")
        flag = np.zeros(len(sp), dtype=int); flag[top100] = 1
        for i in range(len(sp)):
            f.write(f"{i + 1},{int(o['n'][i])},{int(o['lost'][i])},{sp[i]:.6f},{flag[i]}\n")
    with open(RES / "a2684_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    t1 = main_["tops"][1]
    # ---- 図1：場面ごとの消える割合の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    edges = np.arange(0, 27, 0.5)
    ax.hist(sp, edges, color=LIGHT, label="全10,000場面")
    ax.hist(sp[top100], edges, color=ORANGE, label="消える割合が高い1%（100場面）")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.axvline(main_["all_scene_mean_pct"], color=INK, lw=1, ls="--")
    ax.text(main_["all_scene_mean_pct"] - 0.3, ax.get_ylim()[1] * 0.985, f"全場面の平均\n{main_['all_scene_mean_pct']:.3f}%",
            ha="right", va="top", fontsize=8.5)
    ax.axvline(t1["top_scene_mean_pct"], color=ORANGE, lw=1, ls="--")
    ax.text(t1["top_scene_mean_pct"] + 0.3, ax.get_ylim()[1] * 0.5, f"上位1%の平均\n{t1['top_scene_mean_pct']:.3f}%\n（{t1['ratio_scene_mean']:.3f}倍）",
            ha="left", fontsize=8.5)
    ax.set_xlabel("場面ごとの鳴らずに消えた音の割合（%、0.5%ごと）"); ax.set_ylabel("場面の数")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.set_title("どの場面も同じ置き方（1秒に40・上限32）でも、場面ごとに振れる", fontsize=11.5)
    save(fig, "a2684_scene_hist.png", SRC)

    # ---- 図2：来た音の数と消える割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rest = np.setdiff1d(np.arange(len(sp)), top100)
    ax.scatter(n_all[rest], sp[rest], s=3, color=LIGHT, alpha=0.6, label="ほかの場面", rasterized=True)
    ax.scatter(n_all[top100], sp[top100], s=10, color=ORANGE, label="消える割合が高い1%")
    ax.plot([(r["n_from"] + r["n_to"]) / 2 for r in by_n], [r["scene_pct_mean"] for r in by_n], color=INK, lw=1.2,
            label="来た音の数10個ごとの平均")
    ax.set_xlabel("その場面に来た音の数（0〜10秒）"); ax.set_ylabel("場面ごとの鳴らずに消えた音の割合（%）")
    ax.set_ylim(0, None)
    ax.legend(fontsize=9, frameon=False, loc="upper left", markerscale=2)
    ax.set_title("たまたま多く来た場面ほど、消える割合が高い", fontsize=11.5)
    save(fig, "a2684_n_vs_loss.png", SRC)

    # ---- 図3：上位の割合ごとの何倍か（同じ速さの場と、場面ごとに速さを変える場） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3); w = 0.38
    va = [r["ratio_scene_mean"] for r in main_["tops"]]
    vb = [r["ratio_scene_mean"] for r in rv["tops"]]
    ax.bar(x - w / 2, va, w, color=BLUE, label="どの場面も1秒に40")
    ax.bar(x + w / 2, vb, w, color=GRAY, label="場面ごとに1秒に5〜80（確かめ）")
    for i in range(3):
        ax.text(x[i] - w / 2, va[i] + 0.05, f"{va[i]:.2f}倍", ha="center", fontsize=8.5)
        ax.text(x[i] + w / 2, vb[i] + 0.05, f"{vb[i]:.2f}倍", ha="center", fontsize=8.5)
    ax.axhline(1, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(["上位5%（500場面）", "上位1%（100場面）", "上位0.1%（10場面）"])
    ax.set_ylabel("全場面の平均の何倍か（場面ごとの割合の平均どうし）"); ax.set_ylim(0, max(vb) * 1.18)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("上位を狭く取るほど倍は大きく、場面の置き方が違うとさらに大きい", fontsize=11)
    save(fig, "a2684_ratio_by_share.png", SRC + "。倍は小数2桁に丸めた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
