"""2534 中継の拠点を2か所にすると、1か所より便の数は何%増え、届くまでの時間は何時間縮むのか？（中継の拠点）

企画145の共通の場（場の種2529）。中継の拠点を既定の1か所と、既定の拠点から南北に50kmずつの2か所（hubs_two）で比べる。
届け先は近い拠点に決まり、出す所はその荷の届け先の拠点へ送る。どちらの拠点も翌日3時に出る（決まった時刻の便・要るだけの台数・積みかえ4時間）。
場面の乱数は使わない（場の作り直しは make_field(seed=2534×100＋k)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, centers, hubs_two, run_leg, field_check, q_inv, round_half_up, FIELD_EXPECTED,
                    CAP, SPEED, DEP_ORIG, DEP_HUB, TRANSFER, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2534
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画145の共通の場（架空の地域、乱数 seed 2529）"
R = round_half_up


def legs_detail(F, H, transfer=TRANSFER, dep_hub=DEP_HUB):
    """中継の区間ごとの便の数と、荷ごとの拠点→届け先の道のり（simulate の中継と同じ作り。区間で分けて数えるため）"""
    H = np.asarray(H, float)
    nh, nd, no = H.shape[0], F["n_dest"], F["n_orig"]
    hub_of_d = np.argmin(np.hypot(F["dest"][:, None, 0] - H[None, :, 0], F["dest"][:, None, 1] - H[None, :, 1]), axis=1)
    h = hub_of_d[F["d"]]
    D1 = np.hypot(F["orig"][:, None, 0] - H[None, :, 0], F["orig"][:, None, 1] - H[None, :, 1]).ravel()
    D2 = np.hypot(H[:, None, 0] - F["dest"][None, :, 0], H[:, None, 1] - F["dest"][None, :, 1]).ravel()
    l1 = F["o"] * nh + h; l2 = h * nd + F["d"]
    dp1, ar1, ld1, lg1 = run_leg(l1, F["t"], D1, "fixed", DEP_ORIG)
    dp2, ar2, ld2, lg2 = run_leg(l2, ar1 + transfer, D2, "fixed", dep_hub)
    return {"trips1": int(ld1.size), "trips2": int(ld2.size), "legs1_used": int(np.unique(lg1).size),
            "legs2_used": int(np.unique(lg2).size), "load1": float(ld1.sum() / (ld1.size * CAP)),
            "load2": float(ld2.sum() / (ld2.size * CAP)), "d2_item": D2[l2], "d1_item": D1[l1],
            "hub_of_d": hub_of_d, "wait_hub": dp2 - (ar1 + transfer), "lead": ar2 - F["t"]}


def compare(F, H2, dep_hub=DEP_HUB):
    days = F["days"]
    H1 = centers(F)[2][None, :]
    b = simulate(F, "relay", dep_hub=dep_hub); e = simulate(F, "relay", hubs=H2, dep_hub=dep_hub)
    m1, m2 = q_inv(b["lead"], 0.5), q_inv(e["lead"], 0.5)
    return {
        "trips1_per_day": R(b["trips"] / days, 3), "trips2_per_day": R(e["trips"] / days, 3),
        "trips_up_pct": R(100 * (e["trips"] / b["trips"] - 1), 2),
        "median1_h": R(m1, 3), "median2_h": R(m2, 3), "median_cut_h": R(m1 - m2, 3),
        "mean1_h": R(np.nanmean(b["lead"]), 3), "mean2_h": R(np.nanmean(e["lead"]), 3),
        "mean_cut_h": R(np.nanmean(b["lead"]) - np.nanmean(e["lead"]), 3),
        "load1_pct": R(100 * b["load"], 2), "load2_pct": R(100 * e["load"], 2),
        "late1_pct": R(100 * b["late"], 2), "late2_pct": R(100 * e["late"], 2),
        "item_km1_per_item": R(b["item_km"] / F["t"].size, 3), "item_km2_per_item": R(e["item_km"] / F["t"].size, 3),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); days = F["days"]
    H1 = centers(F)[2][None, :]; H2 = hubs_two(F)
    main_ = compare(F, H2)
    d1 = legs_detail(F, H1); d2 = legs_detail(F, H2)
    b = simulate(F, "relay"); e = simulate(F, "relay", hubs=H2)
    main_["hubs2"] = [[R(v, 3) for v in r] for r in H2]
    main_["hub1"] = [R(v, 3) for v in H1[0]]
    main_["dest_per_hub2"] = np.bincount(d2["hub_of_d"], minlength=2).tolist()
    for nm, d, s in (("1", d1, b), ("2", d2, e)):
        main_[f"leg1_trips_per_day_{nm}"] = R(d["trips1"] / days, 3)
        main_[f"leg2_trips_per_day_{nm}"] = R(d["trips2"] / days, 3)
        main_[f"leg1_used_{nm}"] = d["legs1_used"]; main_[f"leg2_used_{nm}"] = d["legs2_used"]
        main_[f"leg1_load_pct_{nm}"] = R(100 * d["load1"], 2); main_[f"leg2_load_pct_{nm}"] = R(100 * d["load2"], 2)
        main_[f"legs_sum_equals_simulate_{nm}"] = bool(d["trips1"] + d["trips2"] == s["trips"])
        main_[f"lead_equals_simulate_{nm}"] = bool(np.allclose(d["lead"], s["lead"]))
        main_[f"mean_d2_km_{nm}"] = R(d["d2_item"].mean(), 3)
        main_[f"mean_d1_km_{nm}"] = R(d["d1_item"].mean(), 3)
        main_[f"mean_wait_hub_h_{nm}"] = R(d["wait_hub"].mean(), 3)
        # 全部の荷が3時の便に乗るので 届くまで＝(27＋24×日 − できた時刻)＋拠点→届け先の道のり÷50
        f = (DEP_HUB + 24 * F["day"] - F["t"]) + d["d2_item"] / SPEED
        main_[f"formula_equals_lead_{nm}"] = bool(np.allclose(f, s["lead"]))
        main_[f"mean_d2_time_h_{nm}"] = R(d["d2_item"].mean() / SPEED, 3)
    main_["mean_wait_to_3am_h"] = R(np.mean(DEP_HUB + 24 * F["day"] - F["t"]), 3)
    main_["mean_d2_cut_km"] = R(d1["d2_item"].mean() - d2["d2_item"].mean(), 3)
    main_["mean_d2_cut_h"] = R((d1["d2_item"].mean() - d2["d2_item"].mean()) / SPEED, 3)
    main_["max_d1_km_2"] = R(d2["d1_item"].max(), 3)
    main_["slack_transfer_h_2"] = R(DEP_HUB - DEP_ORIG - d2["d1_item"].max() / SPEED, 3)
    main_["max_d1_km_1"] = R(d1["d1_item"].max(), 3)
    out["main"] = main_

    # 南北の幅
    dys = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    rows = []
    for dy in dys:
        r = compare(F, hubs_two(F, dy)); rows.append({"dy_km": dy, **r})
    with open(DATA / "dy_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    out["dy"] = {str(r["dy_km"]): {k: r[k] for k in ("trips_up_pct", "median_cut_h", "mean_cut_h", "load2_pct", "late2_pct")}
                 for r in rows}

    # 拠点を出る時刻
    dep = []
    for dh, nm in ((25.0, "1時"), (27.0, "3時"), (29.0, "5時")):
        r = compare(F, H2, dep_hub=dh); dep.append({"dep_hub": nm, **r})
    out["dep_hub"] = dep

    # 場の作り直し
    rob = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        r = compare(G, hubs_two(G)); rob.append({"seed": NO * 100 + k, **r})
    out["robust_reseed"] = rob
    out["robust_reseed_range"] = {k: [min(r[k] for r in rob), max(r[k] for r in rob)]
                                  for k in ("trips_up_pct", "median_cut_h", "mean_cut_h")}
    allrob = [{"case": f"dep_hub {r['dep_hub']}", **{k: v for k, v in r.items() if k != "dep_hub"}} for r in dep] + \
             [{"case": f"seed {r['seed']}", **{k: v for k, v in r.items() if k != "seed"}} for r in rob]
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(allrob[0].keys())); w.writeheader(); w.writerows(allrob)

    # 図1：地図
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.9))
    for ax, H, d, ttl in ((axs[0], H1, d1, "拠点1か所"), (axs[1], H2, d2, "拠点2か所（南北に50km）")):
        cols = [BLUE, ORANGE]
        for j, (x, y) in enumerate(F["dest"]):
            hh = H[d["hub_of_d"][j]]
            ax.plot([hh[0], x], [hh[1], y], color=cols[d["hub_of_d"][j]], lw=0.7, alpha=0.6)
        ax.scatter(F["orig"][:, 0], F["orig"][:, 1], marker="s", s=22, color=GRAY, label="出す所", zorder=3)
        ax.scatter(F["dest"][:, 0], F["dest"][:, 1], marker="o", s=22, color=INK, label="届け先", zorder=3)
        ax.scatter(H[:, 0], H[:, 1], marker="*", s=220, color=GREEN, edgecolor=INK, lw=0.6, label="中継の拠点", zorder=4)
        ax.set_xlim(0, 200); ax.set_ylim(0, 200); ax.set_aspect("equal")
        ax.set_xlabel("東西（km）"); ax.set_ylabel("南北（km）"); ax.set_title(ttl, fontsize=11)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("届け先は近い拠点に決まる（線は拠点→届け先の区間）", fontsize=12)
    save(fig, f"a{NO}_map.png", SRC)

    # 図2：区間ごとの1日の便の数
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labs = ["出す所→拠点", "拠点→届け先", "合計"]
    v1 = [main_["leg1_trips_per_day_1"], main_["leg2_trips_per_day_1"], main_["trips1_per_day"]]
    v2 = [main_["leg1_trips_per_day_2"], main_["leg2_trips_per_day_2"], main_["trips2_per_day"]]
    xi = np.arange(3); w = 0.36
    ax.bar(xi - w / 2, v1, w, color=GRAY, label="拠点1か所")
    ax.bar(xi + w / 2, v2, w, color=BLUE, label="拠点2か所")
    for i in range(3):
        ax.text(xi[i] - w / 2, v1[i] + 2, f"{v1[i]:.3f}", ha="center", fontsize=8.5)
        ax.text(xi[i] + w / 2, v2[i] + 2, f"{v2[i]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xi); ax.set_xticklabels(labs); ax.set_ylabel("1日の便の数"); ax.set_ylim(0, 145)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("区間ごとの1日の便の数")
    save(fig, f"a{NO}_trips_by_leg.png", SRC)

    # 図3：南北の幅
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax[0].plot(dys, [r["trips_up_pct"] for r in rows], "o-", color=BLUE)
    ax[0].set_ylim(0, 10); ax[0].set_xlabel("拠点を南北にずらす幅（km）"); ax[0].set_ylabel("便の数の増え（%、1か所に対して）")
    ax[1].plot(dys, [r["median_cut_h"] for r in rows], "o-", color=ORANGE, label="中央値")
    ax[1].plot(dys, [r["mean_cut_h"] for r in rows], "s--", color=GRAY, label="平均")
    ax[1].set_ylim(-0.1, 0.4); ax[1].axhline(0, color=INK, lw=0.8); ax[1].set_xlabel("拠点を南北にずらす幅（km）"); ax[1].set_ylabel("届くまでの時間の縮み（時間）")
    ax[1].legend(frameon=False, fontsize=9)
    for a in ax:
        a.grid(alpha=0.3); a.set_xticks(dys)
    fig.suptitle("2か所の拠点の間をどれだけ空けるか", fontsize=12)
    save(fig, f"a{NO}_dy_curve.png", SRC, y=-0.04)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
