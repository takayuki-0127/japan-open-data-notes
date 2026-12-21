"""2621 作り手が1つの物の働きを10%上げると、最良の選び方にその物が入る組の割合は何%から何%に変わるのか？（持ち物の重さ）

企画152の共通の場（場の種2613、物20種・各1個まで・上限50・10,000組）。
各組の物1（番号0）の働きを1.1倍（小数のまま）にし、最良の選び方（重さごとの表を作って調べ、dp_choice の決まりで1つに決める）
に物1が入る組の割合を前後で比べる。確かめ：20種それぞれを1.1倍、1.05倍・1.2倍ほか、関係ごと、物の組の作り直し（2621×100＋k）。
この場面は場面の乱数を使わない（場面の種2621は物の組の作り直しの種 2621×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dp_best, dp_choice, best_set, field_check, FIELD_EXPECTED, W_CAP, N_ITEMS, RELS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2621
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場、乱数 seed 2613"


def chosen_after(F, item, mult, cap=W_CAP):
    v = F["v"].astype(float).copy()
    v[:, item] *= mult
    best, take = dp_best(F["wu"], v, cap)
    sel = dp_choice(take, F["wu"], cap)
    return sel, best[:, cap]


def share(x):
    return float(np.mean(x) * 100)


def one_item(F, b_sel, item, mult):
    s, _ = chosen_after(F, item, mult)
    before, after = b_sel[:, item], s[:, item]
    return {"item": item + 1, "mult": mult, "before_pct": share(before), "after_pct": share(after),
            "diff_pt": share(after) - share(before),
            "entered_pct": share(~before & after), "left_pct": share(before & ~after),
            "by_rel_before": [share(before[F["rel"] == k]) for k in range(3)],
            "by_rel_after": [share(after[F["rel"] == k]) for k in range(3)]}, s


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    b = best_set(F)
    bsel = b["sel"]

    # ---- 主な比べ：物1 を1.1倍 ----
    m, s1 = one_item(F, bsel, 0, 1.1)
    _, v_after = chosen_after(F, 0, 1.1)
    before, after = bsel[:, 0], s1[:, 0]
    m["rel_change_pct"] = (m["after_pct"] / m["before_pct"] - 1) * 100
    m["n_before"] = int(before.sum()); m["n_after"] = int(after.sum())
    m["entered_n"] = int((~before & after).sum()); m["left_n"] = int((before & ~after).sum())
    m["choice_changed_pct"] = share((bsel != s1).any(1))
    m["value_up_pct"] = share(v_after > b["value"] + 1e-9)
    # 入った組での物1 の重さ・働き（もとの値）
    ent = ~before & after
    m["entered_item1_w_mean"] = float(F["w"][ent, 0].mean())
    m["entered_item1_v_mean"] = float(F["v"][ent, 0].mean())
    m["item1_w_mean_all"] = float(F["w"][:, 0].mean())
    m["item1_v_mean_all"] = float(F["v"][:, 0].mean())
    m["by_rel_n_sets"] = [int((F["rel"] == k).sum()) for k in range(3)]
    m["by_rel_diff_pt"] = [m["by_rel_after"][k] - m["by_rel_before"][k] for k in range(3)]
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：20種それぞれを1.1倍 ----
    items = []
    for i in range(N_ITEMS):
        r, _ = one_item(F, bsel, i, 1.1)
        items.append({"item": i + 1, "before_pct": r["before_pct"], "after_pct": r["after_pct"], "diff_pt": r["diff_pt"],
                      "entered_pct": r["entered_pct"], "left_pct": r["left_pct"]})
    dif = np.array([x["diff_pt"] for x in items])
    out["all_items"] = {"rows": items, "before_mean": float(np.mean([x["before_pct"] for x in items])),
                        "after_mean": float(np.mean([x["after_pct"] for x in items])),
                        "diff_min": float(dif.min()), "diff_max": float(dif.max()),
                        "diff_min_item": int(dif.argmin() + 1), "diff_max_item": int(dif.argmax() + 1),
                        "left_pct_max": float(max(x["left_pct"] for x in items))}
    print("items", round(time.time() - t0, 1))

    # ---- 確かめ2：上げ幅を変える（物1） ----
    mults = []
    for mu in (1.05, 1.1, 1.2, 1.3, 1.5, 2.0):
        r = m if mu == 1.1 else one_item(F, bsel, 0, mu)[0]
        mults.append({"mult": mu, "up_pct": round((mu - 1) * 100), "before_pct": r["before_pct"], "after_pct": r["after_pct"],
                      "diff_pt": r["diff_pt"], "entered_pct": r["entered_pct"], "left_pct": r["left_pct"],
                      "after_rel0": r["by_rel_after"][0], "after_rel1": r["by_rel_after"][1], "after_rel2": r["by_rel_after"][2]})
    out["mults"] = mults
    print("mults", round(time.time() - t0, 1))

    # ---- 確かめ3：物の組を作り直す（2621×100＋k） ----
    reb = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        gb = best_set(G)
        r, _ = one_item(G, gb["sel"], 0, 1.1)
        reb.append({"seed": NO * 100 + k, "before_pct": r["before_pct"], "after_pct": r["after_pct"], "diff_pt": r["diff_pt"]})
    out["rebuild"] = reb
    print("rebuild", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust_mult.csv", mults)
    wcsv(RES / "robust_rebuild.csv", reb)
    wcsv(DATA / "items_up10.csv", items)
    rel_rows = [{"rel": k, "rel_name": RELS[k], "n_sets": m["by_rel_n_sets"][k], "before_pct": m["by_rel_before"][k],
                 "after_pct": m["by_rel_after"][k], "diff_pt": m["by_rel_diff_pt"][k]} for k in range(3)]
    wcsv(DATA / "item1_by_rel.csv", rel_rows)

    # ---- 図1：前後の割合（全体と関係ごと） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    labs = ["全体"] + [f"{RELS[k]}" for k in range(3)]
    bv = [m["before_pct"]] + m["by_rel_before"]
    av = [m["after_pct"]] + m["by_rel_after"]
    x = np.arange(4); wd = 0.36
    ax.bar(x - wd / 2, bv, wd, color=LIGHT, label="もとの働き")
    ax.bar(x + wd / 2, av, wd, color=BLUE, label="物1 の働きを1.1倍")
    for i in range(4):
        ax.text(x[i] - wd / 2, bv[i] + 0.8, f"{bv[i]:.2f}%", ha="center", fontsize=8.5)
        ax.text(x[i] + wd / 2, av[i] + 0.8, f"{av[i]:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, max(av) * 1.22); ax.set_ylabel("最良の選び方に物1 が入る組（%）")
    ax.set_title("物1 の働きを10%上げる前と後（10,000組）")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, f"a{NO}_item1_before_after.png", SRC)

    # ---- 図2：上げ幅と入る割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    xs = [0] + [r["up_pct"] for r in mults]
    ys = [m["before_pct"]] + [r["after_pct"] for r in mults]
    ax.plot(xs, ys, "-o", color=BLUE, label="全体")
    for k, c in zip(range(3), [GRAY, ORANGE, GREEN]):
        yk = [m["by_rel_before"][k]] + [r[f"after_rel{k}"] for r in mults]
        ax.plot(xs, yk, "--", marker=".", color=c, label=RELS[k], lw=1.2)
    for xx, yy in zip(xs, ys):
        if xx == 5:
            continue
        ax.text(xx + 1.5, yy - 5, f"{yy:.2f}", ha="left", fontsize=8, color=BLUE)
    ax.set_xticks(xs); ax.set_xlabel("物1 の働きを上げる割合（%）")
    ax.set_ylim(0, 100); ax.set_ylabel("最良の選び方に物1 が入る組（%）")
    ax.set_title("上げ幅ごとの、物1 が入る組の割合")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_mult_curve.png", SRC)

    # ---- 図3：20種それぞれを1.1倍にしたときの増え（ポイント） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    xi = np.arange(1, N_ITEMS + 1)
    ax.bar(xi, dif, color=[ORANGE if i == 0 else BLUE for i in range(N_ITEMS)], width=0.65)
    ax.set_xticks(xi); ax.set_xlabel("働きを1.1倍にした物の番号（ほかの19種はそのまま）")
    ax.set_ylim(0, dif.max() * 1.25); ax.set_ylabel("入る組の割合の増え（ポイント）")
    ax.set_title("20種それぞれを1.1倍にしたとき、その物が入る組の割合の増え")
    for xx, d in zip(xi, dif):
        ax.text(xx, d + 0.15, f"{d:.2f}", ha="center", fontsize=6.8, rotation=90, va="bottom")
    save(fig, f"a{NO}_items_diff.png", SRC + "。橙は主な比べの物1")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
