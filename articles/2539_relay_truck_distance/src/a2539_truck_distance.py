"""2539 中継で便の数が約3分の1になるとき、1便あたりの走る距離は何倍に延び、走る距離の合計は直接送るより増えるのか減るのか？（中継の拠点）

企画145の共通の場（場の種2529）：架空の地域、出す所20か所・届け先20か所（400組）、90日、荷169,484個。
直接と中継1か所（決まった時刻の便・要るだけの台数・積みかえ4時間）で、便の数・1便あたりの走る道のり（片道）・便が走る道のりの合計を比べる。
確かめ：量の多い組だけ直接（上位0〜100%、2533 の置き方。上位30% で便の数が約半分）、荷が走る道のり、往復で数える、場の作り直し（seed 253901〜253905）。
場面の乱数は使わない（場面の種2539は使っていない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, run_leg, centers, pair_mean, field_check, FIELD_EXPECTED, q_inv,
                    DEP_ORIG, DEP_HUB, TRANSFER, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2539）。企画145の共通の場、乱数 seed 2529"
TOPS = (0, 5, 10, 20, 30, 40, 50, 70, 100)


def relay_legs(F):
    """中継1か所の区間ごと（出す所→拠点・拠点→届け先）の便の数と道のり（simulate と同じ作りで区間を分けて数える）"""
    H = centers(F)[2]
    o, d, t = F["o"], F["d"], F["t"]
    D1 = np.hypot(F["orig"][:, 0] - H[0], F["orig"][:, 1] - H[1])
    D2 = np.hypot(F["dest"][:, 0] - H[0], F["dest"][:, 1] - H[1])
    _, ar1, ld1, lg1 = run_leg(o, t, D1, "fixed", DEP_ORIG)
    _, _, ld2, lg2 = run_leg(d, ar1 + TRANSFER, D2, "fixed", DEP_HUB)
    return {"leg1_trips": int(ld1.size), "leg1_km": float(D1[lg1].sum()), "leg1_load": float(ld1.sum() / (ld1.size * 40)),
            "leg2_trips": int(ld2.size), "leg2_km": float(D2[lg2].sum()), "leg2_load": float(ld2.sum() / (ld2.size * 40)),
            "leg1_mean_dist_by_orig": float(D1.mean()), "leg2_mean_dist_by_dest": float(D2.mean())}


def core(F):
    A = simulate(F, "direct"); B = simulate(F, "relay")
    days, n = F["days"], F["t"].size
    D_od = np.hypot(F["orig"][:, None, 0] - F["dest"][None, :, 0], F["orig"][:, None, 1] - F["dest"][None, :, 1]).ravel()
    r = {"direct_trips_per_day": A["trips"] / days, "relay_trips_per_day": B["trips"] / days,
         "trips_ratio": B["trips"] / A["trips"],
         "direct_km_per_trip": A["truck_km"] / A["trips"], "relay_km_per_trip": B["truck_km"] / B["trips"],
         "direct_truck_km_per_day": A["truck_km"] / days, "relay_truck_km_per_day": B["truck_km"] / days,
         "direct_item_km_per_item": A["item_km"] / n, "relay_item_km_per_item": B["item_km"] / n,
         "direct_load": A["load"], "relay_load": B["load"],
         "pair_dist_mean": float(D_od.mean())}
    r["km_per_trip_ratio"] = r["relay_km_per_trip"] / r["direct_km_per_trip"]
    r["truck_km_ratio"] = B["truck_km"] / A["truck_km"]
    r["item_km_ratio"] = B["item_km"] / A["item_km"]
    # 往復（帰りの空の道のりも同じ距離を足す）で数えても比は同じ
    r["roundtrip_truck_km_ratio"] = (2 * B["truck_km"]) / (2 * A["truck_km"])
    return r, A, B


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    days = F["days"]
    M, A, B = core(F)
    L = relay_legs(F)
    L["sum_trips_equals_simulate"] = (L["leg1_trips"] + L["leg2_trips"] == B["trips"])
    L["sum_km_minus_simulate"] = L["leg1_km"] + L["leg2_km"] - B["truck_km"]
    for k in ("1", "2"):
        L[f"leg{k}_trips_per_day"] = L[f"leg{k}_trips"] / days
        L[f"leg{k}_km_per_trip"] = L[f"leg{k}_km"] / L[f"leg{k}_trips"]
        L[f"leg{k}_km_per_day"] = L[f"leg{k}_km"] / days
    # 直接の1便あたりの道のりは、便の数で重みをつけた組の道のりの平均（便の多い組ほど効く）
    out["main"] = {**M, "relay_legs": L, "n_items": int(F["t"].size), "days": days}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：量の多い組だけ直接（2533 の置き方） ----
    pm = pair_mean(F); rank = np.argsort(-pm, kind="stable")
    tops = []
    for top in TOPS:
        m = np.zeros(400, bool); m[rank[: int(round(400 * top / 100))]] = True
        r = simulate(F, "relay", direct_mask=m) if top < 100 else A
        tops.append({"top_pct": top, "direct_pairs": int(m.sum()), "direct_item_share": float(m[F["pair"]].mean()),
                     "trips_per_day": r["trips"] / days, "trips_ratio": r["trips"] / A["trips"],
                     "km_per_trip": r["truck_km"] / r["trips"], "km_per_trip_ratio": (r["truck_km"] / r["trips"]) / M["direct_km_per_trip"],
                     "truck_km_per_day": r["truck_km"] / days, "truck_km_ratio": r["truck_km"] / A["truck_km"],
                     "item_km_ratio": r["item_km"] / A["item_km"], "load": r["load"]})
    out["by_top"] = tops
    out["half_trips"] = [r for r in tops if r["top_pct"] == 30][0]
    print("tops", round(time.time() - t0, 1))

    # ---- 確かめ2：場の作り直し ----
    rob = []
    for k in range(1, 6):
        sd = 2539 * 100 + k
        G = make_field(seed=sd)
        r, _, _ = core(G)
        rob.append({"variant": f"場を作り直す（seed {sd}）", "seed": sd, "n_items": int(G["t"].size),
                    **{kk: r[kk] for kk in ("direct_trips_per_day", "relay_trips_per_day", "trips_ratio", "direct_km_per_trip",
                                            "relay_km_per_trip", "km_per_trip_ratio", "truck_km_ratio", "item_km_ratio")}})
        del G
    out["reseed"] = rob
    out["reseed_range"] = {k: [min(r[k] for r in rob), max(r[k] for r in rob)]
                           for k in ("trips_ratio", "km_per_trip_ratio", "truck_km_ratio", "item_km_ratio")}
    print("reseed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2539_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_top.csv", tops)
    wcsv(RES / "robust.csv", rob)
    # 直接の便：組ごとの道のりと1日の便の数（図のもと）
    D_od = np.hypot(F["orig"][:, None, 0] - F["dest"][None, :, 0], F["orig"][:, None, 1] - F["dest"][None, :, 1]).ravel()
    _, _, ldA, lgA = run_leg(F["pair"], F["t"], D_od, "fixed", DEP_ORIG)
    tp = np.bincount(lgA, minlength=400) / days
    wcsv(DATA / "direct_pairs.csv", [{"pair": i + 1, "orig": i // 20 + 1, "dest": i % 20 + 1, "dist_km": float(D_od[i]),
                                      "items_per_day": float(pm[i]), "trips_per_day": float(tp[i])} for i in range(400)])

    # ---- 図1：便の数・1便あたり・合計 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
    vals = [(M["direct_trips_per_day"], L["leg1_trips_per_day"], L["leg2_trips_per_day"], "1日の便の数（便）", "便の数"),
            (M["direct_km_per_trip"], None, None, "1便あたりの道のり（km、片道）", "1便あたり"),
            (M["direct_truck_km_per_day"], L["leg1_km_per_day"], L["leg2_km_per_day"], "1日に便が走る道のり（km、片道）", "合計")]
    for ax, (dv, v1, v2, yl, tt) in zip(axes, vals):
        ax.bar(0, dv, width=0.6, color=GRAY)
        ax.text(0, dv * 1.02, f"{dv:,.1f}" if dv > 1000 else f"{dv:.3f}", ha="center", va="bottom", fontsize=9)
        if v1 is None:
            rv = M["relay_km_per_trip"]
            ax.bar(1, rv, width=0.6, color=ORANGE)
            ax.text(1, rv * 1.02, f"{rv:.3f}", ha="center", va="bottom", fontsize=9)
            ax.text(1, rv / 2, f"×{M['km_per_trip_ratio']:.4f}", ha="center", fontsize=9, color="white")
        else:
            ax.bar(1, v1, width=0.6, color=BLUE, label="出す所→拠点")
            ax.bar(1, v2, width=0.6, bottom=v1, color=ORANGE, label="拠点→届け先")
            tot = v1 + v2
            rt = M["trips_ratio"] if tt == "便の数" else M["truck_km_ratio"]
            ax.text(1, tot * 1.02, (f"{tot:,.1f}" if tot > 1000 else f"{tot:.3f}") + f"\n（×{rt:.4f}）", ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["直接", "中継1か所"])
        ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt)
        ax.set_ylim(0, dv * 1.25)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("中継では便の数も1便あたりの道のりも減り、便が走る道のりの合計は0.2229倍", fontsize=12)
    fig.tight_layout()
    save(fig, "a2539_trips_km.png", SRC)

    # ---- 図2：直接にする組の割合を変える ----
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    xs = [r["top_pct"] for r in tops]
    ax.plot(xs, [r["trips_ratio"] for r in tops], "o-", color=GRAY, label="便の数（全部直接に対する比）")
    ax.plot(xs, [r["km_per_trip_ratio"] for r in tops], "s-", color=BLUE, label="1便あたりの道のり（比）")
    ax.plot(xs, [r["truck_km_ratio"] for r in tops], "^-", color=ORANGE, label="便が走る道のりの合計（比）")
    ax.plot(xs, [r["item_km_ratio"] for r in tops], "D--", color=GREEN, ms=4, label="荷が走る道のりの合計（比）")
    ax.axhline(1, color=INK, lw=0.8); ax.axhline(0.5, color=GRAY, lw=0.6, ls=":")
    h = out["half_trips"]
    ax.annotate(f"上位30%：便の数 ×{h['trips_ratio']:.4f}\n1便あたり ×{h['km_per_trip_ratio']:.4f}\n合計 ×{h['truck_km_ratio']:.4f}",
                (30, h["truck_km_ratio"]), xytext=(10, 0.02), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_xlabel("直接にする組（1日の量の多い順の上位、%）  0%＝全部中継、100%＝全部直接")
    ax.set_ylabel("全部直接に対する比"); ax.set_ylim(0, 1.45); ax.set_xlim(-3, 103)
    ax.set_title("便の数が半分（上位30%を直接）でも、1便あたりは延びない")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, "a2539_by_top.png", SRC)

    # ---- 図3：場の作り直し ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    lab = ["共通の場"] + [f"作り直し{k}" for k in range(1, 6)]
    rows = [M] + rob
    x = np.arange(6)
    for j, (k, c, nm) in enumerate([("trips_ratio", GRAY, "便の数"), ("km_per_trip_ratio", BLUE, "1便あたりの道のり"),
                                    ("truck_km_ratio", ORANGE, "便が走る道のりの合計"), ("item_km_ratio", GREEN, "荷が走る道のりの合計")]):
        v = [r[k] for r in rows]
        ax.bar(x + (j - 1.5) * 0.2, v, width=0.19, color=c, label=nm)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, 1.75); ax.set_ylabel("中継÷直接")
    ax.set_title("場を作り直しても、便の道のりは減り、荷の道のりは延びる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    save(fig, "a2539_reseed.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
