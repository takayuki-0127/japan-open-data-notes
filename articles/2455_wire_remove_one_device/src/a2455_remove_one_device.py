"""2455 木の形から機器を1か所外すと、線の合計はその機器へつないでいた線の長さだけ減るのか、つなぎ直しで何m戻るのか？（配線の長さ）

企画138の共通の場（場の種2445）：一様の置き方の先頭50通りの先頭100か所、通路に沿う長さ（|dx|+|dy|）。
100か所のいちばん短い木から機器を1か所ずつ外し（100通り）、残りでいちばん短い木を作り直す。
つないでいた線＝外した機器の親への1本と、子からの線の合計。減り＝もとの合計−作り直した合計。戻り＝つないでいた線−減り。
2か所を外す確かめだけ、場面の種2455を使う（置き方ごとに2か所の組を100組引く）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, dmat, field_check, FIELD_EXPECTED, q_inv,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2455
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の会場・工場の平面 100m×60m、企画138の共通の場（場の種2445）"
MAIN_LAYOUTS = 50


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"n": int(len(x)), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def remove_rows(layouts, n_layouts, sets=None):
    """置き方ごとに外す機器（の組）を変えて作り直す。返り値は1回ごとの行"""
    rows = []
    for r in range(n_layouts):
        P = with_hub(layouts[r, :N_DEF]); D = dmat(P)
        tot, par, el = mst(P, D=D)
        nchild = np.bincount(par[1:], minlength=N_DEF + 1)
        idx = np.arange(N_DEF + 1)
        cand = [(v,) for v in range(1, N_DEF + 1)] if sets is None else sets[r]
        for vs in cand:
            vs = tuple(int(v) for v in vs)
            vv = np.array(vs)
            touch = np.flatnonzero(np.isin(idx, vv) | np.isin(par, vv))
            inc = float(el[touch].sum())
            keep = np.delete(idx, vv)
            t2 = mst(P[keep], D=D[np.ix_(keep, keep)])[0]
            dec = tot - t2
            nn = float(np.min(D[vv[0], keep])) if len(vs) == 1 else np.nan   # 外した機器から残りの点までのいちばん近い長さ
            rows.append({"layout": r + 1, "devices": vs, "children": int(sum(nchild[v] for v in vs)),
                         "inc": inc, "dec": dec, "back": inc - dec, "lines_touch": len(touch), "nn": nn})
    return rows


def pack(rows):
    inc = np.array([r["inc"] for r in rows]); dec = np.array([r["dec"] for r in rows]); back = np.array([r["back"] for r in rows])
    ch = np.array([r["children"] for r in rows]); leaf = ch == 0
    res = {"count": len(rows), "inc_m": summ(inc), "dec_m": summ(dec), "back_m": summ(back),
           "back_share_of_inc_pct": float(100 * back.sum() / inc.sum()),
           "leaf_share_pct": float(100 * leaf.mean()), "nonleaf_share_pct": float(100 * (~leaf).mean()),
           "leaf_back_maxabs_m": float(np.abs(back[leaf]).max()) if leaf.any() else None,
           "nonleaf_back_m": summ(back[~leaf]), "nonleaf_inc_m": summ(inc[~leaf]), "nonleaf_dec_m": summ(dec[~leaf]),
           "leaf_inc_m": summ(inc[leaf]) if leaf.any() else None,
           "back_min_m": float(back.min()),
           "share_total_increased_pct": float(100 * np.mean(dec < -1e-9)), "dec_min_m": float(dec.min())}
    nn = np.array([r["nn"] for r in rows])
    if not np.isnan(nn).any():
        res["dec_minus_nearest_max_m"] = float(np.max(dec - nn))
        res["nearest_mean_m"] = float(nn.mean())
    by = {}
    for lab_, m in (("0", ch == 0), ("1", ch == 1), ("2", ch == 2), ("3+", ch >= 3)):
        if m.any():
            by[lab_] = {"share_pct": float(100 * m.mean()), "inc_mean_m": float(inc[m].mean()),
                        "dec_mean_m": float(dec[m].mean()), "back_mean_m": float(back[m].mean()),
                        "back_q90_m": float(q_inv(back[m], 0.9))}
    res["by_children"] = by
    return res


def main():
    t0 = time.time()
    uni, clu, lab = make_field()
    fc = field_check((uni, clu, lab))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}

    rows = remove_rows(uni, MAIN_LAYOUTS)
    out["main"] = pack(rows); out["main"]["layouts"] = MAIN_LAYOUTS
    out["main"]["formula_leaf_back"] = 0.0

    rob = {}
    rows200 = remove_rows(uni, 200)
    rob["uniform_200layouts"] = pack(rows200)
    rob["cluster_50layouts"] = pack(remove_rows(clu, MAIN_LAYOUTS))
    rng = np.random.default_rng(NO)
    pairs = [[tuple(int(v) for v in rng.choice(np.arange(1, N_DEF + 1), 2, replace=False)) for _ in range(100)]
             for _ in range(MAIN_LAYOUTS)]
    rows2 = remove_rows(uni, MAIN_LAYOUTS, pairs)
    p2 = pack(rows2)
    p2["note"] = "children は2か所の子の数の合計（外す2か所どうしの線も入る）。0 は2か所とも端の機器"
    rob["uniform_remove2_50layouts"] = p2
    out["robust"] = rob

    with open(DATA / "removals_main.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout", "device", "children", "lines_touching", "lines_touching_m", "decrease_m", "back_m"])
        for r in rows:
            w.writerow([r["layout"], r["devices"][0], r["children"], r["lines_touch"], f"{r['inc']:.6f}", f"{r['dec']:.6f}",
                        f"{r['back']:.6f}"])
    with open(RES / "by_children.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "children", "share_pct", "lines_touching_mean_m", "decrease_mean_m", "back_mean_m", "back_q90_m"])
        for k, d in (("main_uniform_50", out["main"]), ("uniform_200", rob["uniform_200layouts"]),
                     ("cluster_50", rob["cluster_50layouts"]), ("uniform_remove2_50", p2)):
            for c, v in d["by_children"].items():
                w.writerow([k, c, f"{v['share_pct']:.6f}", f"{v['inc_mean_m']:.6f}", f"{v['dec_mean_m']:.6f}",
                            f"{v['back_mean_m']:.6f}", f"{v['back_q90_m']:.6f}"])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "count", "lines_touching_mean_m", "decrease_mean_m", "back_mean_m", "leaf_share_pct",
                    "nonleaf_back_mean_m", "nonleaf_back_q90_m", "leaf_back_maxabs_m"])
        for k, d in (("main_uniform_50", out["main"]), ("uniform_200", rob["uniform_200layouts"]),
                     ("cluster_50", rob["cluster_50layouts"]), ("uniform_remove2_50", p2)):
            w.writerow([k, d["count"], f"{d['inc_m']['mean']:.6f}", f"{d['dec_m']['mean']:.6f}", f"{d['back_m']['mean']:.6f}",
                        f"{d['leaf_share_pct']:.6f}", f"{d['nonleaf_back_m']['mean']:.6f}", f"{d['nonleaf_back_m']['q90']:.6f}",
                        "" if d["leaf_back_maxabs_m"] is None else f"{d['leaf_back_maxabs_m']:.3e}"])

    # 図1：子の数ごとの、つないでいた線・減り・戻り
    by = out["main"]["by_children"]; keys = list(by.keys())
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(keys)); wd = 0.26
    for o, k_, col, lab_ in ((-wd, "inc_mean_m", GRAY, "つないでいた線"), (0, "dec_mean_m", BLUE, "合計の減り"),
                             (wd, "back_mean_m", ORANGE, "つなぎ直しで戻った長さ")):
        vals = [by[k][k_] for k in keys]
        ax.bar(x + o, vals, wd, color=col, label=lab_)
        for xi, v in zip(x + o, vals):
            ax.text(xi, max(v, 0) + 0.3, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"子{k}本\n（{by[k]['share_pct']:.1f}%）" if k != "0" else f"端の機器（子0本）\n（{by[k]['share_pct']:.1f}%）"
                        for k in keys])
    ax.set_ylabel("1回あたりの平均（m）")
    ax.set_xlabel("外した機器につながっていた子の線の本数（かっこは5,000回のうちの割合）")
    ax.set_title("機器を1か所外したとき：つないでいた線のうち、どれだけ戻るか", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_ylim(0, max(by[k]["inc_mean_m"] for k in keys) * 1.15)
    save(fig, f"a{NO}_by_children.png", SRC, y=-0.06)

    # 図2：間の機器での戻りの分かれ方
    back = np.array([r["back"] for r in rows if r["children"] > 0])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(back, bins=np.arange(0, np.ceil(back.max() / 2) * 2 + 2, 2), color=BLUE, edgecolor="white")
    m = out["main"]["nonleaf_back_m"]
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    for v, lab_, col in ((m["mean"], "平均", ORANGE), (m["q90"], "90%点", INK)):
        ax.axvline(v, color=col, lw=1.6, ls="-" if lab_ == "平均" else "--")
        ax.text(v, ax.get_ylim()[1] * 0.98, f" {lab_} {v:.1f}m", color=col, va="top", fontsize=9.5)
    ax.set_xlabel("子のある機器（間の機器）を外したとき、つなぎ直しで戻った長さ（m）")
    ax.set_ylabel(f"回数（{m['n']:,}回）")
    ax.set_title("間の機器を外したときの戻りの分かれ方（端の機器は全部0）", fontsize=12)
    save(fig, f"a{NO}_back_hist.png", SRC)

    # 図3：置き方1で戻りがいちばん大きい機器を外す前と後
    r1 = [r for r in rows if r["layout"] == 1]
    v = max(r1, key=lambda r: r["back"])["devices"][0]
    P = with_hub(uni[0, :N_DEF]); D = dmat(P)
    tot, par, el = mst(P, D=D)
    keep = np.array([i for i in range(N_DEF + 1) if i != v])
    t2, par2, _ = mst(P[keep], D=D[np.ix_(keep, keep)])
    old = {frozenset((i, int(par[i]))) for i in range(1, N_DEF + 1)}
    new = {frozenset((int(keep[i]), int(keep[par2[i]]))) for i in range(1, len(keep))}
    rv = [r for r in r1 if r["devices"][0] == v][0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, edges, hl, col, title in (
            (axes[0], old, old - new, ORANGE, f"外す前（合計 {tot:.1f}m）：外す機器につながる線（橙）{rv['inc']:.1f}m"),
            (axes[1], new, new - old, GREEN, f"外して作り直した後（合計 {t2:.1f}m）：新しく引いた線（緑）")):
        for e in edges:
            a, b = sorted(e)
            pa, pb = P[a], P[b]
            on = e in hl
            ax.plot([pa[0], pb[0], pb[0]], [pa[1], pa[1], pb[1]], color=col if on else LIGHT, lw=2.4 if on else 1.0,
                    zorder=3 if on else 1)
        pts = P[1:] if ax is axes[0] else P[keep[1:]]
        ax.scatter(pts[:, 0], pts[:, 1], s=9, color=INK, zorder=4)
        ax.scatter([HUB[0]], [HUB[1]], s=60, marker="s", color=INK, zorder=5)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.set_xlabel("横 x（m）")
        ax.set_title(title, fontsize=9.5)
    axes[0].scatter([P[v, 0]], [P[v, 1]], s=90, facecolor="none", edgecolor=ORANGE, lw=2, zorder=6)
    axes[1].scatter([P[v, 0]], [P[v, 1]], s=90, marker="x", color=ORANGE, lw=2, zorder=6)
    axes[0].set_ylabel("縦 y（m）")
    chg = f"合計は {-rv['dec']:.1f}m 増え" if rv["dec"] < 0 else f"合計は {rv['dec']:.1f}m 減り"
    fig.suptitle(f"置き方1で戻りがいちばん大きい機器（機器{v}）を外す：{chg}、戻りは {rv['back']:.1f}m",
                 fontsize=11.5)
    save(fig, f"a{NO}_remove_example.png", SRC)
    out["example_layout1"] = {"device": int(v), "children": rv["children"], "inc_m": rv["inc"], "dec_m": rv["dec"],
                              "back_m": rv["back"], "total_before_m": tot, "total_after_m": t2}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
