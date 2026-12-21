"""2553 弱い所が1mあたり平均0.5か所なら、10cmの試験の糸に弱い所が入る割合は約5%なのに、使う長さ10mの糸では何%に入るのか？（糸の強さ）

企画147の共通の場（場の種2553）：架空の糸10,000本×1cmの区間1,000個。
長さ L の片（1本の糸を端から重ならずに切り分けた片）のうち、弱い所を1つ以上含む片の割合を数え、
式 1−(1−p)^(L/1cm) と比べる。確かめに弱い所の割合（1mあたり0.3・1.0）と、場の作り直し（seed 255301〜255305）。
場面の乱数は使わない（場面の種2553は場の種と同じで、場を作るのに使うだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, round_half_up, FIELD_EXPECTED, WEAK_P, N_THREADS, CELLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2553）。企画147の共通の場、乱数 seed 2553"
LENGTHS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)   # cm
MAIN_L = (10, 100, 1000)


def weak_share(W, L):
    """長さ L cm の片のうち、弱い所を1つ以上含む片の割合と片の数"""
    k = W.shape[1] // L
    has = W[:, :k * L].reshape(W.shape[0], k, L).any(axis=2)
    return float(has.mean()), int(has.size)


def formula(L, p=WEAK_P):
    return 1 - (1 - p) ** L


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S, W = F["S"], F["weak"]

    p_field = float(W.mean())   # 場で数えた弱い所の割合（区間あたり）
    rows = []
    for L in LENGTHS:
        sh, n = weak_share(W, L)
        rows.append({"length_cm": L, "pieces": n, "share_sim": sh, "share_formula": formula(L),
                     "diff_pt": 100 * (sh - formula(L)), "share_formula_field_p": formula(L, p_field),
                     "diff_field_p_pt": 100 * (sh - formula(L, p_field))})
    main_rows = {str(L): r for r in rows for L in MAIN_L if r["length_cm"] == L}
    # 10cm の片の強さ：弱い所が入った片と入らない片（次の場面へのつなぎ）
    P10 = pieces(S, 10)
    k = CELLS // 10
    has10 = W.reshape(N_THREADS, k, 10).any(axis=2)
    out["main"] = {
        "weak_count": int(W.sum()), "weak_per_m_field": float(W.sum() / (N_THREADS * CELLS / 100)), "weak_per_m_true": 100 * WEAK_P, "p_field": p_field,
        "by_length": main_rows,
        "ratio_10m_over_10cm_sim": main_rows["1000"]["share_sim"] / main_rows["10"]["share_sim"],
        "threads_without_weak": int((~W.any(axis=1)).sum()),
        "mean_10cm_with_weak": float(P10[has10].mean()), "mean_10cm_without_weak": float(P10[~has10].mean()),
        "n_10cm_with_weak": int(has10.sum()),
    }
    del F, S, W, P10, has10
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：弱い所の割合を変える・場を作り直す ----
    rob = []
    for name, kw in [("1mあたり0.3か所（p=0.003）", {"p": 0.003}), ("1mあたり1.0か所（p=0.010）", {"p": 0.010})]:
        G = make_field(**kw)
        r = {"variant": name, "seed": 2553, "p": kw["p"]}
        for L in MAIN_L:
            r[f"sim_{L}"] = weak_share(G["weak"], L)[0]
            r[f"formula_{L}"] = formula(L, kw["p"])
        rob.append(r); del G
    for k in range(1, 6):
        sd = 2553 * 100 + k
        G = make_field(seed=sd)
        r = {"variant": f"場を作り直す（seed {sd}）", "seed": sd, "p": WEAK_P}
        for L in MAIN_L:
            r[f"sim_{L}"] = weak_share(G["weak"], L)[0]
            r[f"formula_{L}"] = formula(L)
        rob.append(r); del G
    out["robust"] = rob
    re = [r for r in rob if r["p"] == WEAK_P]
    out["reseed_range"] = {str(L): [min(r[f"sim_{L}"] for r in re), max(r[f"sim_{L}"] for r in re)] for L in MAIN_L}
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2553_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "share_by_length.csv", rows)

    # ---- 図1：10cm・1m・10m の割合（場と式） ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(3)
    sim = [100 * main_rows[str(L)]["share_sim"] for L in MAIN_L]
    fml = [100 * formula(L) for L in MAIN_L]
    ax.bar(x - 0.18, sim, width=0.34, color=BLUE, label="場で数えた割合")
    ax.bar(x + 0.18, fml, width=0.34, color=LIGHT, label="式 1−(1−0.005)^区間の数")
    for i in range(3):
        ax.text(x[i] - 0.18, sim[i] + 1.5, f"{sim[i]:.3f}%", ha="center", fontsize=9, color=INK)
        ax.text(x[i] + 0.18, fml[i] + 1.5, f"{fml[i]:.3f}%", ha="center", fontsize=9, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(["10cm（試験）\n100万片", "1m\n10万片", "10m（使う長さ）\n10,000本"])
    ax.set_ylim(0, 112); ax.set_ylabel("弱い所を1つ以上含む割合（%）")
    ax.set_title("弱い所が1mあたり平均0.5か所の糸")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2553_share_10cm_1m_10m.png", SRC)

    # ---- 図2：長さと割合（対数の横軸） ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    Ls = np.array(LENGTHS)
    grid = np.logspace(0, 3, 200)
    ax.plot(grid, 100 * formula(grid), color=GRAY, lw=1.5, label="式")
    ax.plot(Ls, [100 * r["share_sim"] for r in rows], "o", color=BLUE, ms=6, label="場で数えた割合")
    for L in MAIN_L:
        v = 100 * main_rows[str(L)]["share_sim"]
        ax.annotate(f"{round_half_up(v, 2):.2f}%", (L, v), textcoords="offset points", xytext=(-38, 8), fontsize=9, color=BLUE)
    ax.set_xscale("log"); ax.set_xticks(Ls); ax.set_xticklabels(["1cm", "2", "5", "10cm", "20", "50", "1m", "2", "5", "10m"])
    ax.set_ylim(0, 105); ax.set_xlabel("片の長さ（対数の目盛り）"); ax.set_ylabel("弱い所を1つ以上含む割合（%）")
    ax.set_title("片の長さと、弱い所を含む割合")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2553_share_by_length.png", SRC)

    # ---- 図3：弱い所の割合を変える ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    vs = [("1mあたり0.3か所", rob[0]), ("0.5か所（共通の場）", {f"sim_{L}": main_rows[str(L)]["share_sim"] for L in MAIN_L}),
          ("1.0か所", rob[1])]
    cols = [LIGHT, BLUE, ORANGE]
    for j, (nm, r) in enumerate(vs):
        v = [100 * r[f"sim_{L}"] for L in MAIN_L]
        ax.bar(x + (j - 1) * 0.26, v, width=0.25, color=cols[j], label=nm)
        for i in range(3):
            ax.text(x[i] + (j - 1) * 0.26, v[i] + 1.5, f"{v[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["10cm", "1m", "10m"])
    ax.set_ylim(0, 112); ax.set_ylabel("弱い所を1つ以上含む割合（%）")
    ax.set_title("弱い所の割合を変えても、10mではほとんどの糸に入る")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2553_share_by_density.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
