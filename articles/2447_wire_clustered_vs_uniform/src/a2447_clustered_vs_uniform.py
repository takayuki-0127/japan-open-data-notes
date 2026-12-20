"""2447 機器がいくつかの塊に集まっていると、同じ数が一様に散らばるときより、木の形の線の合計は何%短いのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、真ん中 (50,30) に親の盤。
一様の置き方と塊の置き方（どちらも先頭100か所、置き方 r どうしを組にする）で、いちばん短い木（親の盤を含む）の合計を
通路に沿う長さ（|dx|+|dy|）で数え、（1−塊の平均÷一様の平均）×100 と、置き方ごとの短くなる割合の平均を出す。
放射状の合計も参考に並べる。
確かめ：塊の振れ3m・12m、塊の数3・10（場面の種2447で、共通の場と同じ引く順で置き方を引き直す）、機器50・300か所。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, radial, field_check, q_inv, _reflect, FIELD_EXPECTED, HUB, W, H, N_DEF,
                    K_CLU, CLU_SD, CLU_MARGIN, LAYOUTS, N_MAX, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2447
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画138の共通の場（架空の平面100m×60m、場の種2445）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def make_variant(seed, k_clu, sd, layouts=LAYOUTS, n=N_MAX):
    """共通の場の make_field と同じ引く順（置き方ごとに500か所）で、塊の数と振れだけを変えて引き直す。
    一様の置き方も同じ順で引く。場面では先頭100か所を使う"""
    rng = np.random.default_rng(seed)
    uni = np.empty((layouts, n, 2)); clu = np.empty((layouts, n, 2))
    for r in range(layouts):
        uni[r, :, 0] = rng.uniform(0, W, n)
        uni[r, :, 1] = rng.uniform(0, H, n)
        cx = rng.uniform(CLU_MARGIN, W - CLU_MARGIN, k_clu)
        cy = rng.uniform(CLU_MARGIN, H - CLU_MARGIN, k_clu)
        k = rng.integers(0, k_clu, n)
        zx = rng.standard_normal(n); zy = rng.standard_normal(n)
        clu[r, :, 0] = _reflect(cx[k] + sd * zx, 0, W)
        clu[r, :, 1] = _reflect(cy[k] + sd * zy, 0, H)
    return uni, clu


def trees(P, n):
    return np.array([mst(with_hub(P[r, :n]))[0] for r in range(len(P))])


def rads(P, n):
    return np.array([radial(P[r, :n]) for r in range(len(P))])


def compare(tu, tc):
    return {"tree_uni": summ(tu), "tree_clu": summ(tc),
            "shorter_pct_of_means": float((1 - tc.mean() / tu.mean()) * 100),
            "shorter_pct_per_layout": summ((1 - tc / tu) * 100),
            "layouts_clu_shorter_pct": float(np.mean(tc < tu) * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = make_field()

    tu, tc = trees(uni, N_DEF), trees(clu, N_DEF)
    ru, rc = rads(uni, N_DEF), rads(clu, N_DEF)
    out["main"] = compare(tu, tc)
    out["main"]["radial_uni"] = summ(ru); out["main"]["radial_clu"] = summ(rc)
    out["main"]["radial_shorter_pct_of_means"] = float((1 - rc.mean() / ru.mean()) * 100)
    # 1か所あたりの木の線（親の盤を含む100本）
    out["main"]["tree_per_edge_uni"] = float(tu.mean() / N_DEF); out["main"]["tree_per_edge_clu"] = float(tc.mean() / N_DEF)
    print("main", round(time.time() - t0, 1))

    rob = []

    def add(name, kind, n, k_clu, sd, tu_, tc_):
        c = compare(tu_, tc_)
        rob.append({"variant": name, "field": kind, "n": n, "k_clu": k_clu, "clu_sd": sd,
                    "tree_uni_mean": c["tree_uni"]["mean"], "tree_clu_mean": c["tree_clu"]["mean"],
                    "shorter_pct_of_means": c["shorter_pct_of_means"],
                    "shorter_pct_per_layout_mean": c["shorter_pct_per_layout"]["mean"],
                    "shorter_pct_q10": c["shorter_pct_per_layout"]["q10"], "shorter_pct_q90": c["shorter_pct_per_layout"]["q90"],
                    "layouts_clu_shorter_pct": c["layouts_clu_shorter_pct"]})

    add("共通の場・塊5つ・振れ6m・100か所（主な比べ）", "共通の場（種2445）", 100, K_CLU, CLU_SD, tu, tc)
    for n in (50, 300):
        add(f"共通の場・塊5つ・振れ6m・{n}か所", "共通の場（種2445）", n, K_CLU, CLU_SD, trees(uni, n), trees(clu, n))
    print("robust n", round(time.time() - t0, 1))
    for k_clu, sd in [(K_CLU, CLU_SD), (K_CLU, 3.0), (K_CLU, 12.0), (3, CLU_SD), (10, CLU_SD)]:
        u2, c2 = make_variant(NO, k_clu, sd)
        nm = f"引き直し・塊の数{k_clu}・振れ{sd:g}m・100か所" + ("（引き直しの基準）" if (k_clu, sd) == (K_CLU, CLU_SD) else "")
        add(nm, "場面の種2447で引き直し", 100, k_clu, sd, trees(u2, N_DEF), trees(c2, N_DEF))
    print("robust variants", round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "layouts_trees.csv", "w", encoding="utf-8") as f:
        f.write("layout,tree_uni,tree_clu,shorter_pct,radial_uni,radial_clu\n")
        for r in range(len(tu)):
            f.write(f"{r + 1},{tu[r]:.6f},{tc[r]:.6f},{(1 - tc[r] / tu[r]) * 100:.6f},{ru[r]:.6f},{rc[r]:.6f}\n")

    # ---- 図1：置き方1の一様と塊のいちばん短い木 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, P0, ttl, col, tot in [(axes[0], uni[0, :N_DEF], "一様の置き方1", BLUE, tu[0]),
                                  (axes[1], clu[0, :N_DEF], "塊の置き方1（塊5つ）", ORANGE, tc[0])]:
        P = with_hub(P0); _, par, el = mst(P)
        for i in range(1, len(P)):
            a, b = P[par[i]], P[i]
            ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=col, lw=0.8)
        ax.scatter(P[1:, 0], P[1:, 1], s=9, color=INK, zorder=3)
        ax.scatter([HUB[0]], [HUB[1]], s=60, marker="s", color=GREEN, zorder=4)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）")
        ax.set_title(f"{ttl}　いちばん短い木 {tot:,.1f}m", fontsize=11)
    fig.suptitle("同じ100か所でも、塊に集まると木の線は短い（■は親の盤）", y=1.02)
    save(fig, f"a{NO}_layout1_uni_vs_clu.png", SRC + "。置き方1の図、線は縦と横の通路に沿う")

    # ---- 図2：置き方ごとの短くなる割合 ----
    sp = (1 - tc / tu) * 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(sp, bins=np.arange(np.floor(sp.min() / 2) * 2, sp.max() + 2, 2), color=ORANGE, alpha=0.85)
    ax.axvline(sp.mean(), color=INK, lw=1.2)
    ax.annotate(f"平均 {sp.mean():.2f}%", xy=(sp.mean(), ax.get_ylim()[1] * 0.8), xytext=(sp.mean() + 6, ax.get_ylim()[1] * 0.8),
                fontsize=9, va="center", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xlabel("塊の置き方の木が、組にした一様の置き方の木より短い割合（%）"); ax.set_ylabel("置き方の数")
    ax.set_title("置き方200通りごとの短くなる割合（100か所）")
    save(fig, f"a{NO}_shorter_hist.png", SRC + "。置き方 r どうしを組にした")

    # ---- 図3：塊の数・振れ・機器の数を変えた割合 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels = ["共通の場\n100か所", "共通の場\n50か所", "共通の場\n300か所", "引き直し\n塊5・6m", "引き直し\n振れ3m",
              "引き直し\n振れ12m", "引き直し\n塊3つ", "引き直し\n塊10個"]
    v = [x["shorter_pct_of_means"] for x in rob]
    cols = [ORANGE, LIGHT, LIGHT, GRAY, BLUE, BLUE, BLUE, BLUE]
    ax.bar(range(len(v)), v, color=cols, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1, f"{vv:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(v))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("木の合計が短い割合（平均どうし、%）")
    ax.set_title("塊の数・振れ・機器の数を変えたとき")
    save(fig, f"a{NO}_shorter_by_variant.png", SRC + "。「引き直し」は場面の種2447で塊の数・振れを変えて引き直した置き方")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
