"""2538 中継の拠点を出す所の真ん中に置くのと届け先の真ん中に置くのとで、荷が走る距離の合計はどれだけ違うのか？（中継の拠点）

企画145の共通の場（場の種2529）：架空の地域、出す所20か所・届け先20か所（400組）、90日、荷169,484個。
中継の拠点1か所を、出す所の座標の平均・届け先の座標の平均・既定の拠点（2つのまん中）に置き、荷が走る道のり（item_km）の90日の合計を数える。
式：荷が走る道のり＝Σ出す所ごとの荷の数×拠点までの道のり＋Σ届け先ごとの荷の数×拠点からの道のり（拠点の場所だけで決まる）。
確かめ：5km の格子でいちばん短い点、直接の荷1個あたり、場の作り直し（seed 253801〜253805）。
場面の乱数は使わない（場面の種2538は使っていない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, centers, field_check, FIELD_EXPECTED, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2538）。企画145の共通の場、乱数 seed 2529"
GRID = np.arange(0, 201, 5.0)


def formula_km(F, h):
    """式：拠点 h に置いたときの荷が走る道のりの合計（第1区間・第2区間）"""
    no, nd = F["n_orig"], F["n_dest"]
    D1 = np.hypot(F["orig"][:, 0] - h[0], F["orig"][:, 1] - h[1])
    D2 = np.hypot(F["dest"][:, 0] - h[0], F["dest"][:, 1] - h[1])
    return float((np.bincount(F["o"], minlength=no) * D1).sum()), float((np.bincount(F["d"], minlength=nd) * D2).sum())


def grid_km(F):
    no, nd = F["n_orig"], F["n_dest"]
    wo = np.bincount(F["o"], minlength=no).astype(float); wd = np.bincount(F["d"], minlength=nd).astype(float)
    X, Y = np.meshgrid(GRID, GRID, indexing="ij")
    D1 = np.hypot(X[..., None] - F["orig"][:, 0], Y[..., None] - F["orig"][:, 1])
    D2 = np.hypot(X[..., None] - F["dest"][:, 0], Y[..., None] - F["dest"][:, 1])
    return X, Y, D1 @ wo + D2 @ wd


def place(F, h):
    r = simulate(F, "relay", hubs=np.asarray(h, float)[None, :])
    l1, l2 = formula_km(F, h)
    n = F["t"].size
    return {"hub": [float(h[0]), float(h[1])], "item_km": r["item_km"], "item_km_per_item": r["item_km"] / n,
            "leg1_km_per_item": l1 / n, "leg2_km_per_item": l2 / n, "formula_item_km": l1 + l2,
            "formula_minus_sim": l1 + l2 - r["item_km"],
            "truck_km_per_day": r["truck_km"] / F["days"], "trips_per_day": r["trips"] / F["days"],
            "median": float(q_inv(r["lead"], 0.5))}


def all_places(F):
    co, cd, hc = centers(F)
    X, Y, Z = grid_km(F)
    i, j = np.unravel_index(np.argmin(Z), Z.shape)
    best = np.array([X[i, j], Y[i, j]])
    P = {"orig_center": place(F, co), "dest_center": place(F, cd), "default_hub": place(F, hc), "grid_best": place(F, best)}
    a = simulate(F, "direct")
    P["direct_item_km_per_item"] = a["item_km"] / F["t"].size
    oc, dc, dh = P["orig_center"]["item_km"], P["dest_center"]["item_km"], P["default_hub"]["item_km"]
    P["dest_minus_orig_pct"] = 100 * (dc / oc - 1)
    P["dest_minus_orig_per_item_km"] = (dc - oc) / F["t"].size
    P["orig_over_default_pct"] = 100 * (oc / dh - 1)
    P["dest_over_default_pct"] = 100 * (dc / dh - 1)
    return P, (X, Y, Z)


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P, (X, Y, Z) = all_places(F)
    n = F["t"].size
    out["main"] = {**P, "n_items": int(n), "items_by_orig_min_max": [int(np.bincount(F["o"]).min()), int(np.bincount(F["o"]).max())],
                   "items_by_dest_min_max": [int(np.bincount(F["d"]).min()), int(np.bincount(F["d"]).max())],
                   "grid_step_km": 5.0}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：場の作り直し ----
    rob = []
    for k in range(1, 6):
        sd = 2538 * 100 + k
        G = make_field(seed=sd)
        Q, _ = all_places(G)
        m = G["t"].size
        rob.append({"variant": f"場を作り直す（seed {sd}）", "seed": sd, "n_items": int(m),
                    "orig_center_x": Q["orig_center"]["hub"][0], "orig_center_y": Q["orig_center"]["hub"][1],
                    "dest_center_x": Q["dest_center"]["hub"][0], "dest_center_y": Q["dest_center"]["hub"][1],
                    "orig_per_item": Q["orig_center"]["item_km_per_item"], "dest_per_item": Q["dest_center"]["item_km_per_item"],
                    "default_per_item": Q["default_hub"]["item_km_per_item"], "grid_best_per_item": Q["grid_best"]["item_km_per_item"],
                    "dest_minus_orig_pct": Q["dest_minus_orig_pct"], "orig_over_default_pct": Q["orig_over_default_pct"],
                    "dest_over_default_pct": Q["dest_over_default_pct"], "direct_per_item": Q["direct_item_km_per_item"],
                    "max_abs_formula_minus_sim": max(abs(Q[k2]["formula_minus_sim"]) for k2 in ("orig_center", "dest_center", "default_hub", "grid_best"))})
        del G
    out["reseed"] = rob
    out["reseed_range"] = {k: [min(r[k] for r in rob), max(r[k] for r in rob)]
                           for k in ("dest_minus_orig_pct", "orig_over_default_pct", "dest_over_default_pct")}
    print("reseed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2538_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    names = [("出す所の真ん中", "orig_center"), ("届け先の真ん中", "dest_center"), ("既定の拠点（2つのまん中）", "default_hub"), ("5km格子でいちばん短い点", "grid_best")]
    wcsv(RES / "by_place.csv", [{"place": nm, "hub_x": P[k]["hub"][0], "hub_y": P[k]["hub"][1],
                                  "item_km_total": P[k]["item_km"], "item_km_per_item": P[k]["item_km_per_item"],
                                  "leg1_km_per_item": P[k]["leg1_km_per_item"], "leg2_km_per_item": P[k]["leg2_km_per_item"],
                                  "formula_minus_sim": P[k]["formula_minus_sim"], "truck_km_per_day": P[k]["truck_km_per_day"],
                                  "trips_per_day": P[k]["trips_per_day"], "median_lead_h": P[k]["median"]} for nm, k in names])
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "grid_item_km.csv", [{"x": float(X.ravel()[i]), "y": float(Y.ravel()[i]), "item_km_per_item": float(Z.ravel()[i] / n)}
                                     for i in range(Z.size)])

    # ---- 図1：地図と荷1個あたりの道のり ----
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    cs = ax.contour(X, Y, Z / n, levels=[133, 135, 140, 145, 150, 160, 175, 200], colors=GRAY, linewidths=0.8)
    # 等高線の数字は、出す所・届け先の点からいちばん離れた線上の場所に置く（点と重ならないように）
    pts = np.vstack([F["orig"], F["dest"]])
    lpos = []
    for segs in cs.allsegs:
        v = np.vstack([sg for sg in segs if len(sg)]) if any(len(sg) for sg in segs) else None
        if v is None:
            continue
        v = v[(v[:, 0] > 8) & (v[:, 0] < 192) & (v[:, 1] > 8) & (v[:, 1] < 192)]
        dmin = np.sqrt(((v[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(1)
        lpos.append(tuple(v[int(np.argmax(dmin))]))
    ax.clabel(cs, fmt="%d km", fontsize=7.5, manual=lpos)
    ax.scatter(F["orig"][:, 0], F["orig"][:, 1], s=28, marker="s", color=BLUE, label="出す所（20か所）")
    ax.scatter(F["dest"][:, 0], F["dest"][:, 1], s=28, marker="o", color=ORANGE, label="届け先（20か所）")
    marks = [("orig_center", "出す所の真ん中", BLUE, "^"), ("dest_center", "届け先の真ん中", ORANGE, "^"),
             ("default_hub", "既定の拠点", INK, "*"), ("grid_best", "格子でいちばん短い点", GREEN, "P")]
    for k, nm, c, mk in marks:
        h = P[k]["hub"]
        ax.scatter([h[0]], [h[1]], s=170, marker=mk, color=c, edgecolor="white", linewidth=1.0, zorder=5,
                   label=f"{nm}（荷1個 {P[k]['item_km_per_item']:.1f}km）")
    ax.set_xlim(0, 200); ax.set_ylim(0, 200); ax.set_aspect("equal")
    ax.set_xlabel("東西（km）"); ax.set_ylabel("南北（km）")
    ax.set_title("拠点の場所と、荷1個が走る道のり（等高線）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.5, frameon=False)
    save(fig, "a2538_map.png", SRC, y=-0.12)

    # ---- 図2：荷1個あたりの道のり（区間ごと） ----
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    lab = ["出す所の\n真ん中", "届け先の\n真ん中", "既定の拠点\n（まん中）", "格子で\nいちばん短い点"]
    keys = ["orig_center", "dest_center", "default_hub", "grid_best"]
    l1 = [P[k]["leg1_km_per_item"] for k in keys]; l2 = [P[k]["leg2_km_per_item"] for k in keys]
    x = np.arange(4)
    ax.bar(x, l1, width=0.55, color=BLUE, label="出す所→拠点")
    ax.bar(x, l2, width=0.55, bottom=l1, color=ORANGE, label="拠点→届け先")
    for i in range(4):
        ax.text(x[i], l1[i] + l2[i] + 2, f"{l1[i] + l2[i]:.3f}km", ha="center", fontsize=9)
        ax.text(x[i], l1[i] / 2, f"{l1[i]:.1f}", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(x[i], l1[i] + l2[i] * 0.7, f"{l2[i]:.1f}", ha="center", va="center", fontsize=8.5, color="white")
    dv = P["direct_item_km_per_item"]
    ax.axhline(dv, color=INK, lw=1, ls="--", label=f"直接（荷1個 {dv:.3f}km）")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, 170); ax.set_ylabel("荷1個が走る道のり（km）")
    ax.set_title("片方の真ん中に寄せると、もう片方の区間が延びる")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, bbox_to_anchor=(0.0, 1.0), ncol=3)
    save(fig, "a2538_per_item_legs.png", SRC)

    # ---- 図3：場の作り直し ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    lab = ["共通の場"] + [f"作り直し{k}" for k in range(1, 6)]
    dm = [P["dest_minus_orig_pct"]] + [r["dest_minus_orig_pct"] for r in rob]
    oo = [P["orig_over_default_pct"]] + [r["orig_over_default_pct"] for r in rob]
    do = [P["dest_over_default_pct"]] + [r["dest_over_default_pct"] for r in rob]
    x = np.arange(6)
    ax.bar(x - 0.27, dm, width=0.26, color=GREEN, label="届け先の真ん中 ÷ 出す所の真ん中 −1")
    ax.bar(x, oo, width=0.26, color=BLUE, label="出す所の真ん中 ÷ 既定の拠点 −1")
    ax.bar(x + 0.27, do, width=0.26, color=ORANGE, label="届け先の真ん中 ÷ 既定の拠点 −1")
    for i in range(6):
        ax.text(x[i] - 0.27, dm[i] + (0.25 if dm[i] >= 0 else -0.25), f"{dm[i]:+.2f}", ha="center",
                va="bottom" if dm[i] >= 0 else "top", fontsize=7.5, color=GREEN)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(min(dm) - 1.5, max(oo + do) * 1.45)
    ax.set_ylabel("荷が走る道のりの合計の差（%）")
    ax.set_title("2つの真ん中のどちらが短いかは場しだい、どちらも既定の拠点より長い")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=1)
    save(fig, "a2538_reseed.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
