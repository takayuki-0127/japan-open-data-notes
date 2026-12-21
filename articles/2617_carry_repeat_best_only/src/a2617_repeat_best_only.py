"""2617 同じ物を何個でも持てる場合、軽さあたりがいちばん良い物だけを詰める決め方は、最良より何%少なくなりうるのか？（持ち物の重さ）

企画152の共通の場（場の種2613、物20種・上限50・10,000組）を使い、持ち方だけを「同じ物を何個でも」に変える。
最良は重さごとの表で出す（dp_unbounded）。決め方は、軽さあたり（働き÷重さ）がいちばん良い物
（同じ値は番号の小さい物）を floor(上限÷重さ) 個だけ持ち、残りの重さには何も詰めない。
確かめ：残りの重さに次の順の物を詰める置き方、関係ごと、上限20・100、物の組の作り直し（2617×100＋1〜5）。
場面の乱数は使わない（場面の種2617は、作り直しの種 261701〜261705 にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dp_unbounded, order_ratio, gap_pct, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2617
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（乱数 seed 2613）、同じ物を何個でも持てる置き方"


def best_only(F, cap):
    """軽さあたりがいちばん良い物だけを floor(cap÷重さ) 個持つ"""
    o = order_ratio(F)
    ar = np.arange(F["w"].shape[0])
    ib = o[:, 0]
    wb, vb = F["w"][ar, ib], F["v"][ar, ib]
    k = np.floor(cap / wb + 1e-9)
    return {"value": k * vb, "weight": k * wb, "item": ib, "w_best": wb, "v_best": vb, "count": k}


def fill_next(F, cap):
    """確かめ：軽さあたりの順に、残りの重さに入るだけ（何個でも）詰める"""
    o = order_ratio(F)
    N, n = F["w"].shape
    ar = np.arange(N)
    rem = np.full(N, float(cap)); val = np.zeros(N)
    for j in range(n):
        i = o[:, j]
        wi, vi = F["w"][ar, i], F["v"][ar, i]
        k = np.floor(rem / wi + 1e-9)
        val += k * vi; rem -= k * wi
    return {"value": val, "weight": cap - rem}


def unbounded_choice(w, v, cap):
    """1つの組の、何個でも持てるときの最良の選び方（物の番号→個数）。表を戻して1つ決める"""
    w = [int(x) for x in w]; v = [int(x) for x in v]
    best = [0] * (cap + 1); pick = [-1] * (cap + 1)
    for c in range(1, cap + 1):
        best[c], pick[c] = best[c - 1], -1
        for i in range(len(w)):
            if w[i] <= c and best[c - w[i]] + v[i] > best[c]:
                best[c], pick[c] = best[c - w[i]] + v[i], i
    c, cnt = cap, {}
    while c > 0:
        if pick[c] < 0:
            c -= 1; continue
        cnt[pick[c]] = cnt.get(pick[c], 0) + 1; c -= w[pick[c]]
    return best[cap], cnt


def stats(g):
    g = np.asarray(g, float)
    return {"mean": float(g.mean()), "max": float(g.max()), "equal_share_pct": float((g == 0).mean() * 100),
            "q50": float(q_inv(g, 0.5)), "q90": float(q_inv(g, 0.9)), "q99": float(q_inv(g, 0.99))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    rel = F["rel"]

    # ---- 主な比べ：上限50 ----
    U = dp_unbounded(F["wu"], F["v"], W_CAP)
    G = best_only(F, W_CAP)
    g = gap_pct(U, G["value"])
    main_ = stats(g)
    main_.update({
        "best_mean": float(U.mean()), "best_only_mean": float(G["value"].mean()),
        "gap_of_means_pct": float((1 - G["value"].mean() / U.mean()) * 100),
        "leftover_mean": float((W_CAP - G["weight"]).mean()),
        "count_mean": float(G["count"].mean()),
        "by_rel": [{"rel": RELS[k], "n_sets": int((rel == k).sum()), **stats(g[rel == k]),
                    "leftover_mean": float((W_CAP - G["weight"])[rel == k].mean()),
                    "best_mean": float(U[rel == k].mean()), "best_only_mean": float(G["value"][rel == k].mean()),
                    "best_item_w_mean": float(G["w_best"][rel == k].mean())} for k in range(3)],
    })
    k = int(np.argmax(g))
    bv, cnt = unbounded_choice(F["w"][k], F["v"][k], W_CAP)
    main_["worst_set"] = {
        "set_no": k + 1, "rel": RELS[int(rel[k])], "best": float(U[k]), "best_only": float(G["value"][k]),
        "gap_pct": float(g[k]), "best_item_no": int(G["item"][k]) + 1, "best_item_w": int(G["w_best"][k]),
        "best_item_v": int(G["v_best"][k]), "best_item_count": int(G["count"][k]),
        "best_choice": [{"item_no": i + 1, "w": int(F["w"][k, i]), "v": int(F["v"][k, i]), "count": c}
                        for i, c in sorted(cnt.items())],
        "best_check_by_single_table": float(bv),
    }
    # 最良の物の重さごとの差（図2のもと）
    by_w = []
    for wv in range(1, 31):
        m = G["w_best"] == wv
        if m.any():
            by_w.append({"w_best": wv, "n_sets": int(m.sum()), "gap_mean": float(g[m].mean()), "gap_max": float(g[m].max()),
                         "leftover_mean": float((W_CAP - G["weight"])[m].mean())})
    main_["by_best_item_weight"] = by_w
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：残りに次の順を詰める・上限20・100 ----
    rob = []
    for cap in (20, 50, 100):
        Uc = U if cap == W_CAP else dp_unbounded(F["wu"], F["v"], cap)
        Gc = G if cap == W_CAP else best_only(F, cap)
        Fc = fill_next(F, cap)
        g1, g2 = gap_pct(Uc, Gc["value"]), gap_pct(Uc, Fc["value"])
        for name, gg, lw in (("いちばん良い物だけ", g1, cap - Gc["weight"]), ("残りに次の順を詰める", g2, cap - Fc["weight"])):
            rob.append({"cap": cap, "rule": name, "gap_mean": float(gg.mean()), "gap_max": float(gg.max()),
                        "equal_share_pct": float((gg == 0).mean() * 100), "q90": float(q_inv(gg, 0.9)),
                        "gap_mean_rel0": float(gg[rel == 0].mean()), "gap_mean_rel1": float(gg[rel == 1].mean()),
                        "gap_mean_rel2": float(gg[rel == 2].mean()), "leftover_mean": float(np.mean(lw))})
    out["robust_cap_rule"] = rob
    # 物の組を作り直す（2617×100＋1〜5）
    reg = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk)
        Uk = dp_unbounded(Fk["wu"], Fk["v"], W_CAP)
        gk = gap_pct(Uk, best_only(Fk, W_CAP)["value"])
        reg.append({"seed": NO * 100 + kk, "gap_mean": float(gk.mean()), "gap_max": float(gk.max()),
                    "equal_share_pct": float((gk == 0).mean() * 100)})
    out["robust_refield"] = reg
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[q]:.6f}" if isinstance(x[q], float) else str(x[q]) for q in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "refield.csv", reg)
    wcsv(DATA / "gap_by_best_item_weight.csv", by_w)
    with open(DATA / "sets_gap.csv", "w", encoding="utf-8") as f:
        f.write("set_no,rel,best,best_only,gap_pct,best_item_w\n")
        for i in range(len(g)):
            f.write(f"{i + 1},{int(rel[i])},{int(U[i])},{int(G['value'][i])},{g[i]:.6f},{int(G['w_best'][i])}\n")

    # ---- 図1：組ごとの差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, 50, 1.0)
    ax.hist(g[g > 0], bins=bins, color=BLUE)
    ax.axvline(g.mean(), color=ORANGE, lw=1.5)
    ax.text(g.mean() + 0.6, ax.get_ylim()[1] * 0.9, f"平均 {round_half_up(g.mean(), 3):.3f}%", color=ORANGE, fontsize=9)
    ax.text(40, ax.get_ylim()[1] * 0.55, f"最良と同じ組 {round_half_up((g == 0).mean() * 100, 2):.2f}%\n（0%、図には入れていない）",
            ha="center", fontsize=9, color=INK)
    ax.annotate(f"最悪 {round_half_up(g.max(), 3):.3f}%", xy=(g.max(), 1), xytext=(g.max() - 8, ax.get_ylim()[1] * 0.25),
                arrowprops=dict(arrowstyle="->", color=GRAY), fontsize=9)
    ax.set_xlim(0, 50)
    ax.set_xlabel("最良より少ない割合（%）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.set_title("いちばん良い物だけを詰めると、最良より何%少ないか（上限50）")
    save(fig, f"a{NO}_gap_hist.png", SRC)

    # ---- 図2：いちばん良い物の重さごとの差 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    xs = [r["w_best"] for r in by_w]
    ax.bar(xs, [r["gap_mean"] for r in by_w], color=LIGHT, width=0.7, label="差の平均")
    ax.plot(xs, [r["gap_max"] for r in by_w], "o-", color=ORANGE, ms=3.5, lw=1, label="差の最悪")
    ax.set_xlabel("軽さあたりがいちばん良い物の重さ"); ax.set_ylabel("最良より少ない割合（%）")
    ax.set_xticks(range(1, 31, 2)); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("いちばん良い物が重いほど、余りが出て差が開きやすい")
    save(fig, f"a{NO}_gap_by_weight.png", SRC + "。重さごとの組の数は data/gap_by_best_item_weight.csv")

    # ---- 図3：上限と決め方ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    caps = [20, 50, 100]
    x = np.arange(3); wdt = 0.36
    for ax, key, tt in ((axes[0], "gap_mean", "差の平均"), (axes[1], "gap_max", "差の最悪")):
        a = [r[key] for r in rob if r["rule"] == "いちばん良い物だけ"]
        b = [r[key] for r in rob if r["rule"] == "残りに次の順を詰める"]
        ax.bar(x - wdt / 2, a, wdt, color=BLUE, label="いちばん良い物だけ")
        ax.bar(x + wdt / 2, b, wdt, color=GREEN, label="残りに次の順を詰める")
        for xi, va, vb in zip(x, a, b):
            ax.text(xi - wdt / 2, va, f"{round_half_up(va, 2):.2f}", ha="center", va="bottom", fontsize=8)
            ax.text(xi + wdt / 2, vb, f"{round_half_up(vb, 2):.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([f"上限{c}" for c in caps])
        ax.set_ylim(0, max(a + b) * 1.18); ax.set_ylabel("最良より少ない割合（%）"); ax.set_title(tt)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("上限と詰め方を変えた確かめ（10,000組）", y=1.02)
    save(fig, f"a{NO}_by_cap_rule.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
