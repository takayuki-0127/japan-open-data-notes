"""2615 上限を50から51に1つ上げるだけで、最良の選び方の中身が入れかわる組は10,000通りのうち何%あるのか？（持ち物の重さ）

企画152の共通の場（場の種2613）の10,000組。1つの表（上限51まで）から、上限50 と51 の最良の選び方を
dp_choice の決まりで1つずつ戻し、1つでも物が違えば「入れかわった」とする。働きの合計が上がった組と、
同じ働きのまま中身だけ入れかわった組に分ける。確かめに、上限20→21・100→101、関係ごと、
物の組の作り直し（seed 2615×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dp_best, dp_choice, field_check, q_inv,
                    FIELD_EXPECTED, RELS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2615
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（物20種・10,000組、乱数 seed 2613）"


def swap(F, c0):
    """上限 c0 と c0+1 の最良の選び方を比べる"""
    best, take = dp_best(F["wu"], F["v"], c0 + 1)
    a = dp_choice(take, F["wu"], c0)
    b = dp_choice(take, F["wu"], c0 + 1)
    v0, v1 = best[:, c0], best[:, c0 + 1]
    chg = (a != b).any(1)
    up = v1 > v0
    nd = (a != b).sum(1)
    w0 = (F["w"] * a).sum(1); w1 = (F["w"] * b).sum(1)

    def part(m):
        cm = chg & m
        return {"n_sets": int(m.sum()), "changed_pct": float(cm.sum() / m.sum() * 100),
                "value_up_pct": float((up & m).sum() / m.sum() * 100),
                "changed_same_value_pct": float((chg & ~up & m).sum() / m.sum() * 100),
                "unchanged_pct": float((~chg & m).sum() / m.sum() * 100),
                "items_differ_mean_when_changed": float(nd[cm].mean()) if cm.any() else 0.0,
                "value_up_mean_when_up": float((v1 - v0)[up & m].mean()) if (up & m).any() else 0.0,
                "value_up_pct_of_value_when_up": float(((v1 - v0) / v0 * 100)[up & m].mean()) if (up & m).any() else 0.0,
                "weight_up_mean_when_changed": float((w1 - w0)[cm].mean()) if cm.any() else 0.0}
    res = {"cap_from": c0, "cap_to": c0 + 1, "all": part(np.ones(len(v0), bool)),
           "by_rel": [dict(rel=r, rel_name=RELS[r], **part(F["rel"] == r)) for r in range(3)]}
    return res, a, b, v0, v1, chg, up, nd


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    res, a, b, v0, v1, chg, up, nd = swap(F, 50)
    # 違う物の数の分かれ方・上がり幅の分かれ方
    nd_c = nd[chg]
    res["all"]["items_differ_dist"] = {int(k): int((nd_c == k).sum()) for k in range(1, int(nd_c.max()) + 1)}
    res["all"]["items_differ_q50"] = float(q_inv(nd_c, 0.5)); res["all"]["items_differ_q90"] = float(q_inv(nd_c, 0.9))
    res["all"]["items_differ_max"] = int(nd_c.max())
    du = (v1 - v0)[up]
    res["all"]["value_up_q50"] = float(q_inv(du, 0.5)); res["all"]["value_up_q90"] = float(q_inv(du, 0.9))
    res["all"]["value_up_max"] = float(du.max())
    # 例：違う物の数がいちばん多い組
    k = int(np.argmax(np.where(chg, nd, -1)))
    res["example_most_items_differ"] = {
        "set_no": k + 1, "rel": int(F["rel"][k]), "value_50": float(v0[k]), "value_51": float(v1[k]),
        "items_50": [int(i) + 1 for i in np.where(a[k])[0]], "items_51": [int(i) + 1 for i in np.where(b[k])[0]],
        "w_50": [int(F["w"][k, i]) for i in np.where(a[k])[0]], "w_51": [int(F["w"][k, i]) for i in np.where(b[k])[0]],
        "v_50": [int(F["v"][k, i]) for i in np.where(a[k])[0]], "v_51": [int(F["v"][k, i]) for i in np.where(b[k])[0]]}
    out["main"] = res
    print("main", round(time.time() - t0, 1))

    robust = []

    def row(name, r):
        x = r["all"]
        return {"variant": name, "cap_from": r["cap_from"], "cap_to": r["cap_to"], "changed_pct": x["changed_pct"],
                "value_up_pct": x["value_up_pct"], "changed_same_value_pct": x["changed_same_value_pct"],
                "items_differ_mean_when_changed": x["items_differ_mean_when_changed"],
                "value_up_mean_when_up": x["value_up_mean_when_up"],
                **{f"changed_pct_rel{q}": r["by_rel"][q]["changed_pct"] for q in range(3)}}
    robust.append(row("共通の場（50→51）", res))
    for c in (20, 100):
        robust.append(row(f"{c}→{c + 1}", swap(F, c)[0]))
    for kk in range(1, 6):
        robust.append(row(f"物の組を作り直す（seed {NO * 100 + kk}）", swap(make_field(seed=NO * 100 + kk), 50)[0]))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rel.csv", res["by_rel"])
    wcsv(RES / "robust.csv", robust)
    drow = [{"items_differ": kk, "sets": cnt, "sets_value_up": int(((nd == kk) & chg & up).sum()),
             "sets_same_value": int(((nd == kk) & chg & ~up).sum())} for kk, cnt in res["all"]["items_differ_dist"].items()]
    wcsv(DATA / "items_differ_dist.csv", drow)
    urow = [{"value_up": int(x), "sets": int((du == x).sum())} for x in np.unique(du)]
    wcsv(DATA / "value_up_dist.csv", urow)

    # ---- 図1：入れかわりの内わけ（全体と関係ごと） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    groups = [res["all"]] + res["by_rel"]
    labels = ["全体\n（10,000組）"] + [f"{RELS[q]}\n（{res['by_rel'][q]['n_sets']:,}組）" for q in range(3)]
    x = np.arange(4)
    u = np.array([g["value_up_pct"] for g in groups]); s = np.array([g["changed_same_value_pct"] for g in groups])
    n0 = np.array([g["unchanged_pct"] for g in groups])
    ax.bar(x, u, color=BLUE, width=0.55, label="働きが上がって入れかわった")
    ax.bar(x, s, bottom=u, color=ORANGE, width=0.55, label="同じ働きのまま入れかわった")
    ax.bar(x, n0, bottom=u + s, color=LIGHT, width=0.55, label="入れかわらない")
    for xi, (uu, ss) in enumerate(zip(u, s)):
        ax.text(xi, uu / 2, f"{uu:.2f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(xi + 0.3, uu + ss / 2, f"{ss:.2f}%", ha="left", va="center", color=ORANGE, fontsize=8.5)
        ax.text(xi, uu + ss + 1.5, f"計{uu + ss:.2f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_xlim(-0.5, 3.9)
    ax.set_ylim(0, 112); ax.set_ylabel("組の割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    ax.set_title("上限を50から51に上げると、最良の中身が入れかわる組")
    save(fig, f"a{NO}_swap_share.png", SRC, y=-0.11)

    # ---- 図2：入れかわった組で違う物の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    kk = np.array([r["items_differ"] for r in drow])
    su = np.array([r["sets_value_up"] for r in drow]); ss = np.array([r["sets_same_value"] for r in drow])
    ax.bar(kk, su, color=BLUE, width=0.7, label="働きが上がった組")
    ax.bar(kk, ss, bottom=su, color=ORANGE, width=0.7, label="同じ働きの組")
    ax.set_xticks(kk)
    ax.set_xlabel("上限50 と51 の最良の選び方で違う物の数（入れた物＋外した物）")
    ax.set_ylabel("組の数（入れかわった組のうち）")
    ax.axvline(res["all"]["items_differ_mean_when_changed"], color=INK, ls="--", lw=1)
    ax.text(res["all"]["items_differ_mean_when_changed"] + 0.15, max(su + ss) * 0.9,
            f"平均 {res['all']['items_differ_mean_when_changed']:.3f}個", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("入れかわると、1個の足し引きでは済まない組が多い")
    save(fig, f"a{NO}_items_differ.png", SRC)

    # ---- 図3：上限を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    names = ["50→51\n（共通の場）", "20→21", "100→101"] + [f"作り直し\n{q}" for q in range(1, 6)]
    uu = np.array([r["value_up_pct"] for r in robust]); sv = np.array([r["changed_same_value_pct"] for r in robust])
    xx = np.arange(len(robust))
    ax.bar(xx, uu, color=[BLUE, LIGHT, LIGHT] + [GRAY] * 5, width=0.6, label="働きが上がって入れかわった")
    ax.bar(xx, sv, bottom=uu, color=ORANGE, width=0.6, label="同じ働きのまま入れかわった")
    for xi, (a1, a2) in enumerate(zip(uu, sv)):
        ax.text(xi, a1 + a2 + 1, f"{a1 + a2:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 85); ax.set_ylabel("入れかわった組（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title("上限を1つ上げると、どの置き方でも6割あまりの組で入れかわる")
    save(fig, f"a{NO}_robust.png", SRC + f"。作り直しは物の組を seed {NO}01〜{NO}05 で作り直したもの（50→51）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
