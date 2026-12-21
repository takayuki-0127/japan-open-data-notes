"""2536 日ごとの量が振れると、90日の平均の量で決めた便の数では、上限を超えて翌日に回る荷が何%出るのか？（中継の拠点）

企画145の共通の場（場の種2529）。全部の荷を中継の拠点1か所に通し（決まった時刻の便・積みかえ4時間）、
区間ごと（出す所→拠点・拠点→届け先）の台数を max(1, ceil(90日の1日平均÷40)) に固定する（trucks="mean"）。
上限を超えた荷は来た順に翌日の同じ時刻の便へ回る。「翌日に回る荷」＝どちらかの区間で乗れるはずの便に乗れなかった荷（carry）。
場面の乱数は使わない（場の作り直しは make_field(seed=2536×100＋k)、日ごとの倍率なしは make_field(day_sigma=0)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, centers, run_leg, field_check, q_inv, round_half_up, FIELD_EXPECTED,
                    CAP, DEP_ORIG, DEP_HUB, TRANSFER, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2536
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画145の共通の場（架空の地域、乱数 seed 2529）"
R = round_half_up


def relay_detail(F, transfer=TRANSFER):
    """simulate(F, "relay", trucks="mean") と同じ作りで、区間ごと・荷ごとに翌日に回ったかを返す（区間で分けて数えるため）"""
    H = centers(F)[2][None, :]
    no, nd, days = F["n_orig"], F["n_dest"], F["days"]
    D1 = np.hypot(F["orig"][:, 0] - H[0, 0], F["orig"][:, 1] - H[0, 1])
    D2 = np.hypot(F["dest"][:, 0] - H[0, 0], F["dest"][:, 1] - H[0, 1])
    l1, l2 = F["o"], F["d"]
    tr1 = np.maximum(1, np.ceil(np.bincount(l1, minlength=no) / days / CAP)).astype(int)
    tr2 = np.maximum(1, np.ceil(np.bincount(l2, minlength=nd) / days / CAP)).astype(int)
    dp1, ar1, ld1, _ = run_leg(l1, F["t"], D1, "fixed", DEP_ORIG, 1, tr1)
    ready2 = ar1 + transfer
    dp2, ar2, ld2, _ = run_leg(l2, ready2, D2, "fixed", DEP_HUB, 1, tr2)
    due1 = DEP_ORIG + 24.0 * np.ceil((F["t"] - DEP_ORIG) / 24.0 - 1e-12)
    due2 = DEP_HUB + 24.0 * np.ceil((ready2 - DEP_HUB) / 24.0 - 1e-12)
    c1 = dp1 > due1 + 1e-9; c2 = dp2 > due2 + 1e-9
    days_late = np.round((ar2 - F["t"] - (DEP_HUB + 24 * F["day"] - F["t"]) - D2[l2] / 50) / 24).astype(int)
    return {"c1": c1, "c2": c2, "tr1": tr1, "tr2": tr2, "trips1": ld1.size, "trips2": ld2.size, "lead": ar2 - F["t"],
            "days_late": days_late}


def summary(F, mode="relay"):
    days = F["days"]
    m = simulate(F, mode, trucks="mean"); n = simulate(F, mode)
    return {"carry_pct": R(100 * m["carry"], 3), "trips_per_day": R(m["trips"] / days, 3), "load_pct": R(100 * m["load"], 2),
            "median_h": R(q_inv(m["lead"], 0.5), 3), "mean_h": R(np.nanmean(m["lead"]), 3), "max_h": R(np.nanmax(m["lead"]), 3),
            "needed_trips_per_day": R(n["trips"] / days, 3), "needed_load_pct": R(100 * n["load"], 2),
            "needed_median_h": R(q_inv(n["lead"], 0.5), 3), "needed_mean_h": R(np.nanmean(n["lead"]), 3),
            "needed_max_h": R(np.nanmax(n["lead"]), 3)}, m, n


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); days = F["days"]
    s, M, N = summary(F)
    d = relay_detail(F)
    carry = d["c1"] | d["c2"]
    s["detail_equals_simulate"] = bool(np.allclose(d["lead"], M["lead"]) and abs(carry.mean() - M["carry"]) < 1e-12
                                       and d["trips1"] + d["trips2"] == M["trips"])
    s["carry_leg1_pct"] = R(100 * d["c1"].mean(), 3); s["carry_leg2_pct"] = R(100 * d["c2"].mean(), 3)
    s["carry_both_pct"] = R(100 * (d["c1"] & d["c2"]).mean(), 3)
    s["leg1_trips_per_day"] = R(d["trips1"] / days, 3); s["leg2_trips_per_day"] = R(d["trips2"] / days, 3)
    s["trucks_leg1_total"] = int(d["tr1"].sum()); s["trucks_leg2_total"] = int(d["tr2"].sum())
    s["cap_per_day_leg1"] = int(d["tr1"].sum() * CAP); s["cap_per_day_leg2"] = int(d["tr2"].sum() * CAP)
    s["items_per_day"] = R(F["t"].size / days, 3)
    dl = d["days_late"]
    s["days_late_dist_pct"] = {str(k): R(100 * (dl == k).mean(), 3) for k in range(0, int(dl.max()) + 1)}
    s["days_late_max"] = int(dl.max())
    s["max_h_minus_needed_max_h"] = R(s["max_h"] - s["needed_max_h"], 3)
    out["main"] = s

    # 日ごと
    day_rows = []
    for k in range(days):
        m = F["day"] == k
        day_rows.append({"day": k + 1, "g": R(F["g"][k], 4), "items": int(m.sum()),
                         "carry_pct": R(100 * carry[m].mean(), 3)})
    with open(DATA / "by_day.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(day_rows[0].keys())); w.writeheader(); w.writerows(day_rows)
    g = F["g"]; cp = np.array([r["carry_pct"] for r in day_rows])
    out["by_day"] = {"days_with_carry": int((cp > 0).sum()), "days_carry_over_50pct": int((cp > 50).sum()),
                     "days_carry_over_50pct_list": [r for r in day_rows if r["carry_pct"] > 50],
                     "corr_g_carry": R(np.corrcoef(g, cp)[0, 1], 3),
                     "mean_carry_pct_g_ge_1": R(cp[g >= 1].mean(), 3), "mean_carry_pct_g_lt_1": R(cp[g < 1].mean(), 3),
                     "days_g_ge_1": int((g >= 1).sum())}

    # 確かめ
    rob = []
    G0 = make_field(day_sigma=0.0)
    r0, _, _ = summary(G0); rob.append({"case": "日ごとの倍率なし（day_sigma=0）", **r0})
    rd, _, _ = summary(F, "direct"); rob.append({"case": "直接（組ごとの台数）", **rd})
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        r, _, _ = summary(G); rob.append({"case": f"場の作り直し seed {NO * 100 + k}", **r})
    out["robust"] = rob
    rs = [r for r in rob if r["case"].startswith("場の作り直し")]
    out["robust_reseed_range"] = {"carry_pct": [min(r["carry_pct"] for r in rs), max(r["carry_pct"] for r in rs)]}
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob[0].keys())); w.writeheader(); w.writerows(rob)

    # 図1：日ごとの倍率と翌日に回る荷
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.scatter(g, cp, s=18, color=BLUE)
    ax.axvline(1, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("その日の倍率（全部の組に共通、90日の平均で1）"); ax.set_ylabel("その日にできた荷のうち翌日以降に回る荷（%）")
    ax.set_ylim(0, 100); ax.grid(alpha=0.3)
    ax.set_title("その日の倍率と、その日の荷のうち翌日以降に回る割合（90日）")
    save(fig, f"a{NO}_by_day.png", SRC)

    # 図2：確かめの並び
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labs = ["共通の場\n（中継）", "日ごとの\n倍率なし", "直接\n（組ごと）"] + [f"作り直し\n{k}" for k in range(1, 6)]
    vals = [s["carry_pct"]] + [r["carry_pct"] for r in rob]
    cols = [BLUE, GRAY, ORANGE] + [LIGHT] * 5
    xi = np.arange(len(vals))
    ax.bar(xi, vals, color=cols, edgecolor=INK, lw=0.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xi); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("翌日以降に回る荷（%、荷全部に対して）"); ax.set_ylim(0, 26)
    ax.set_title("平均で決めた台数で翌日以降に回る荷の割合")
    save(fig, f"a{NO}_variants.png", SRC)

    # 図3：届くまでの時間の分かれ方
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bins = np.arange(0, 120, 2)
    ax.hist(N["lead"], bins=bins, color=GRAY, alpha=0.7, label="要るだけの台数")
    ax.hist(M["lead"], bins=bins, histtype="step", color=BLUE, lw=1.6, label="平均で決めた台数")
    ax.set_yscale("log")
    ax.set_xlabel("届くまでの時間（時間）"); ax.set_ylabel("荷の数（対数の目盛り）")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.3)
    ax.set_title("翌日に回った荷は24時間ずつ遅れて届く")
    save(fig, f"a{NO}_lead_hist.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
