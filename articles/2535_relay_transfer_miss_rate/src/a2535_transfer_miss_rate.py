"""2535 拠点で積みかえる時間が2時間から8時間に延びると、決まった時刻の便に乗り遅れて次の便まで待つ荷は何%になるのか？（中継の拠点）

企画145の共通の場（場の種2529）。全部の荷を中継の拠点1か所に通し（決まった時刻の便・要るだけの台数）、
積みかえの時間を 2〜8時間に変える。「乗り遅れ」＝積みかえ0なら乗れた拠点の3時の便に乗れず、次の日の3時の便になった荷（simulate の late）。
比べる式：出す所 i の荷が乗り遅れるのは 18＋（拠点までの道のり÷50）＋積みかえ ＞ 27 のとき。
場面の乱数は使わない（場の作り直しは make_field(seed=2535×100＋k)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, centers, field_check, q_inv, round_half_up, FIELD_EXPECTED,
                    SPEED, DEP_ORIG, DEP_HUB, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2535
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画145の共通の場（架空の地域、乱数 seed 2529）"
R = round_half_up
MAIN_TR = [2, 3, 4, 5, 6, 6.5, 7, 7.5, 8]


def dist_to_hub(F):
    h = centers(F)[2]
    return np.hypot(F["orig"][:, 0] - h[0], F["orig"][:, 1] - h[1])


def formula_late(F, tr, dep_hub=DEP_HUB):
    """式：出す所ごとに、拠点に着く時刻（18＋道のり÷50）＋積みかえ が、積みかえ0なら乗れる便の時刻を超えれば、
    その出す所の荷は全部乗り遅れる。乗り遅れの割合＝その出す所の荷の割合の合計"""
    arr = DEP_ORIG + dist_to_hub(F) / SPEED          # 拠点に着く時刻（できた日の時刻）
    first = dep_hub + 24.0 * np.ceil((arr - dep_hub) / 24.0 - 1e-12)   # 積みかえ0なら乗れる便
    miss = arr + tr > first + 1e-9
    share = np.bincount(F["o"], minlength=F["n_orig"]) / F["t"].size
    return float(share[miss].sum())


def one(F, tr, dep_hub=DEP_HUB):
    r = simulate(F, "relay", transfer=tr, dep_hub=dep_hub)
    return {"transfer_h": tr, "late_pct": R(100 * r["late"], 2), "formula_late_pct": R(100 * formula_late(F, tr, dep_hub), 2),
            "median_h": R(q_inv(r["lead"], 0.5), 3), "mean_h": R(np.nanmean(r["lead"]), 3),
            "q90_h": R(q_inv(r["lead"], 0.9), 3), "trips_per_day": R(r["trips"] / F["days"], 3)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    D = dist_to_hub(F)
    share = np.bincount(F["o"], minlength=F["n_orig"]) / F["t"].size
    out["slack"] = {"max_dist_km": R(D.max(), 3), "min_dist_km": R(D.min(), 3),
                    "slack_h": R(DEP_HUB - DEP_ORIG - D.max() / SPEED, 3),
                    "orig_over_50km": int((D > 50).sum()), "items_over_50km_pct": R(100 * share[D > 50].sum(), 2)}
    with open(DATA / "orig_dist_to_hub.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["orig", "dist_km", "arrive_hub_h", "miss_from_transfer_h", "item_share_pct"])
        for i in np.argsort(-D, kind="stable"):
            w.writerow([i + 1, R(D[i], 3), R(DEP_ORIG + D[i] / SPEED, 3), R(DEP_HUB - DEP_ORIG - D[i] / SPEED, 3),
                        R(100 * share[i], 3)])

    main_rows = [one(F, tr) for tr in MAIN_TR]
    base0 = one(F, 0)
    out["transfer0"] = base0
    out["main"] = main_rows
    out["formula_matches_all"] = all(r["late_pct"] == r["formula_late_pct"] for r in main_rows)
    with open(RES / "main_transfer.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys())); w.writeheader(); w.writerows(main_rows)

    # 細かい刻み（0〜9時間、0.1時間刻み）と拠点を出る時刻 1時・3時・5時
    fine = []
    trs = np.round(np.arange(0, 9.01, 0.1), 1)
    for dh, nm in ((25.0, "1時"), (27.0, "3時"), (29.0, "5時")):
        for tr in trs:
            r = one(F, float(tr), dh); fine.append({"dep_hub": nm, **r})
    with open(DATA / "curve_fine.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fine[0].keys())); w.writeheader(); w.writerows(fine)
    out["fine_formula_matches_all"] = all(r["late_pct"] == r["formula_late_pct"] for r in fine)
    out["dep_hub"] = {}
    for nm, dh in (("1時", 25.0), ("5時", 29.0)):
        rows = [r for r in fine if r["dep_hub"] == nm]
        pick = {str(tr): next(r for r in rows if r["transfer_h"] == tr) for tr in (2, 4, 6, 8)}
        out["dep_hub"][nm] = {"slack_h": R(dh - DEP_ORIG - D.max() / SPEED, 3),
                              "late_pct": {k: v["late_pct"] for k, v in pick.items()},
                              "median_h": {k: v["median_h"] for k, v in pick.items()},
                              "first_tr_late_gt0": min(r["transfer_h"] for r in rows if r["late_pct"] > 0)}
    rows3 = [r for r in fine if r["dep_hub"] == "3時"]
    out["first_tr_late_gt0_3am"] = min(r["transfer_h"] for r in rows3 if r["late_pct"] > 0)

    # 場の作り直し
    rob = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        Dg = dist_to_hub(G)
        for tr in (6, 7, 8):
            r = one(G, tr)
            rob.append({"seed": NO * 100 + k, "slack_h": R(DEP_HUB - DEP_ORIG - Dg.max() / SPEED, 3), **r})
    out["robust_reseed"] = rob
    out["robust_reseed_range"] = {str(tr): [min(r["late_pct"] for r in rob if r["transfer_h"] == tr),
                                            max(r["late_pct"] for r in rob if r["transfer_h"] == tr)] for tr in (6, 7, 8)}
    out["robust_reseed_slack_range"] = [min(r["slack_h"] for r in rob), max(r["slack_h"] for r in rob)]
    with open(RES / "robust_reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob[0].keys())); w.writeheader(); w.writerows(rob)

    # 図1：積みかえの時間と乗り遅れの割合
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = [r["transfer_h"] for r in rows3]; y = [r["late_pct"] for r in rows3]
    ax.step(x, y, where="post", color=BLUE, lw=1.8, label="0.1時間刻み")
    ax.plot([r["transfer_h"] for r in main_rows], [r["late_pct"] for r in main_rows], "o", color=INK, ms=5, label="主な表の値")
    for r in main_rows:
        if r["transfer_h"] in (7, 7.5, 8):
            ax.annotate(f"{r['late_pct']:.2f}%", (r["transfer_h"], r["late_pct"]), xytext=(-70, 2),
                        textcoords="offset points", fontsize=9,
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.axvline(out["slack"]["slack_h"], color=GRAY, ls="--", lw=1)
    ax.text(out["slack"]["slack_h"] - 0.1, 70, f"余裕 {out['slack']['slack_h']:.2f}時間", ha="right", fontsize=9, color=GRAY)
    ax.set_xlim(0, 9); ax.set_ylim(0, 100)
    ax.set_xlabel("積みかえの時間（時間）"); ax.set_ylabel("乗り遅れて次の日の便になる荷（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    ax.set_title("積みかえの時間と、拠点の3時の便に乗り遅れる荷の割合")
    save(fig, f"a{NO}_late_by_transfer.png", SRC)

    # 図2：出す所ごとの拠点までの道のり
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    order = np.argsort(-D, kind="stable")
    ax.bar(np.arange(20), D[order], color=[LIGHT] * 20, edgecolor=BLUE, lw=0.6)
    for tr, c in ((8, ORANGE), (7.5, GREEN), (7, INK)):
        lim = SPEED * (DEP_HUB - DEP_ORIG - tr)
        ax.axhline(lim, color=c, ls="--", lw=1)
        ax.text(19.6, lim + 1.5, f"積みかえ{tr:g}時間：{lim:.0f}km を超えると乗り遅れ", ha="right", fontsize=8.5, color=c)
    ax.set_xticks(np.arange(20)); ax.set_xticklabels([str(i + 1) for i in order], fontsize=8)
    ax.set_xlabel("出す所（拠点から遠い順。数字は出す所の番号）"); ax.set_ylabel("拠点までの道のり（km）")
    ax.set_ylim(0, 125)
    ax.set_title("出す所から拠点までの道のりと、乗り遅れの境")
    save(fig, f"a{NO}_dist_threshold.png", SRC)

    # 図3：拠点を出る時刻を変える
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for nm, c in (("1時", ORANGE), ("3時", BLUE), ("5時", GREEN)):
        rows = [r for r in fine if r["dep_hub"] == nm]
        ax.step([r["transfer_h"] for r in rows], [r["late_pct"] for r in rows], where="post", color=c, lw=1.8,
                label=f"拠点を{nm}に出る")
    ax.set_xlim(0, 9); ax.set_ylim(0, 100)
    ax.set_xlabel("積みかえの時間（時間）"); ax.set_ylabel("乗り遅れて次の日の便になる荷（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(alpha=0.3)
    ax.set_title("拠点を出る時刻を変えると、乗り遅れの始まりがずれる")
    save(fig, f"a{NO}_dep_hub.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
