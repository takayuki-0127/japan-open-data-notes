"""2317 5人が別の方向を見て「誰か1人でも見た数」で数えると、1人の何倍になり、1人ずつの合計とどれだけ違うのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組×10夜）をそのまま使う。夜ごとの見える限界の明るさ・雲もそのまま。
群れの星だけを数える。5人は u_obs の列0〜4、向きは方位0・72・144・216・288度（高さ50度）。1人＝列0（方位0度）。
確かめ：5人が同じ方向（列0〜4、全員方位0度）、2人・3人・10人（列0〜n−1、方位を360÷n 度おき）。
この場面は場面の乱数を使わない（記事の種2317は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, detect_prob, coverage_one, coverage_group, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, LM_PER_NIGHT, CLOUD_PER_NIGHT, NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2317
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の流れ星の観察会、共通の場（1,000組×10夜、乱数 seed 2313）"

# 置き方：名前 → (u_obs の列, 向く方位)
CONFIGS = {
    "one": ([0], [0.0]),
    "spread5": ([0, 1, 2, 3, 4], [0.0, 72.0, 144.0, 216.0, 288.0]),
    "same5": ([0, 1, 2, 3, 4], [0.0] * 5),
    "n2": ([0, 1], [0.0, 180.0]),
    "n3": ([0, 1, 2], [0.0, 120.0, 240.0]),
    "n10": (list(range(10)), [36.0 * j for j in range(10)]),
}
BY_N = [("one", 1), ("n2", 2), ("n3", 3), ("spread5", 5), ("n10", 10)]


def seen_cols(nt, visible, cols, azs, cache):
    """見える星を、u_obs の列 j・方位 az の人が見つけたか（seen_matrix と同じ判定）。同じ (j, az) は使い回す"""
    out = []
    for j, a in zip(cols, azs):
        if (j, a) not in cache:
            cache[(j, a)] = visible & (nt["u_obs"][:, j] < detect_prob(nt["alt"], nt["az"], a))
        out.append(cache[(j, a)])
    return np.column_stack(out)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    names = list(CONFIGS)
    # tot[name] = [誰か1人でも, 合計]、組ごと・夜ごとにも持つ
    R = 1000
    union = {n: np.zeros((R, NIGHTS)) for n in names}
    ssum = {n: np.zeros((R, NIGHTS)) for n in names}
    vis = np.zeros((R, NIGHTS))
    k_hist = {"spread5": np.zeros(6), "same5": np.zeros(6)}   # 見つけた人数（0〜5）ごとの星の数（見える星のうち）
    check_seen_matrix = True
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            sh = nt["shower"]
            visible, s0 = seen_matrix(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k], obs_idx=[0])
            cache = {}
            vis[r, k] = (visible & sh).sum()
            for n in names:
                cols, azs = CONFIGS[n]
                sn = seen_cols(nt, visible, cols, azs, cache)[sh]
                union[n][r, k] = sn.any(1).sum(); ssum[n][r, k] = sn.sum()
                if n in k_hist:
                    k_hist[n] += np.bincount(sn[(visible[sh])].sum(1), minlength=6)
            if check_seen_matrix and r == 0:
                # seen_matrix（common）で 5人の別方向を判定した値と同じになることを確かめる
                _, s5 = seen_matrix(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k], obs_idx=range(5), obs_az=CONFIGS["spread5"][1])
                assert (s5[sh].any(1).sum() == union["spread5"][r, k]) and (s5[sh].sum() == ssum["spread5"][r, k])
                assert (s0[sh, 0].sum() == union["one"][r, k])
    print("field", round(time.time() - t0, 1))

    one_tot = union["one"].sum()
    c1 = coverage_one()
    res_n = {}
    for n in names:
        cols, azs = CONFIGS[n]
        cg = coverage_group(azs)
        u, s = union[n].sum(), ssum[n].sum()
        res_n[n] = {"n_obs": len(cols), "cols": cols, "az": azs,
                    "union_per_night": float(union[n].mean()), "sum_per_night": float(ssum[n].mean()),
                    "union_over_one": float(u / one_tot), "sum_over_one": float(s / one_tot), "sum_over_union": float(s / u),
                    "union_over_visible": float(u / vis.sum()), "sum_minus_union_per_night": float((s - u) / (R * NIGHTS)),
                    "formula_coverage_group": cg, "formula_union_over_one": cg / c1, "formula_sum_over_one": float(len(cols)),
                    "formula_sum_over_union": len(cols) * c1 / cg, "union_over_one_sim_over_formula": float(u / one_tot) / (cg / c1)}
    # 組ごと（10夜の合計どうし）の比の散らばり
    per_group = {}
    for n in ("spread5", "same5"):
        per_group[n] = {"union_over_one": summ(union[n].sum(1) / union["one"].sum(1)),
                        "sum_over_union": summ(ssum[n].sum(1) / union[n].sum(1))}
    # 夜ごと（10,000夜を夜の番号でまとめた合計どうし）
    by_night = []
    for k in range(NIGHTS):
        row = {"night": k + 1, "lm": LM_PER_NIGHT[k], "cloud": CLOUD_PER_NIGHT[k], "visible_per_night": float(vis[:, k].mean()),
               "one_per_night": float(union["one"][:, k].mean())}
        for n in ("spread5", "same5"):
            row[f"{n}_union_per_night"] = float(union[n][:, k].mean())
            row[f"{n}_sum_per_night"] = float(ssum[n][:, k].mean())
            row[f"{n}_union_over_one"] = float(union[n][:, k].sum() / union["one"][:, k].sum())
            row[f"{n}_sum_over_union"] = float(ssum[n][:, k].sum() / union[n][:, k].sum())
        by_night.append(row)
    kh = {n: {"stars_by_k_seers": k_hist[n].astype(int).tolist(),
              "share_of_union_by_k_seers_1to5": (k_hist[n][1:] / k_hist[n][1:].sum()).tolist(),
              "share_of_union_seen_by_2plus": float(k_hist[n][2:].sum() / k_hist[n][1:].sum()),
              "mean_seers_per_union_star": float((np.arange(6) * k_hist[n]).sum() / k_hist[n][1:].sum())} for n in k_hist}

    out["main"] = {"visible_per_night": float(vis.mean()), "one_per_night": float(union["one"].mean()),
                   "coverage_one_formula": c1, "configs": res_n, "per_group_ratio": per_group, "seers": kh,
                   "union_spread_over_same": float(union["spread5"].sum() / union["same5"].sum())}
    out["by_night"] = by_night

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    bp = []
    for n in names:
        x = res_n[n]
        bp.append({"config": n, "n_obs": x["n_obs"], "az": " ".join(f"{a:g}" for a in x["az"]),
                   "union_per_night": x["union_per_night"], "sum_per_night": x["sum_per_night"],
                   "union_over_one": x["union_over_one"], "sum_over_one": x["sum_over_one"], "sum_over_union": x["sum_over_union"],
                   "union_over_visible": x["union_over_visible"], "formula_union_over_one": x["formula_union_over_one"],
                   "formula_sum_over_union": x["formula_sum_over_union"]})
    wcsv(RES / "by_people.csv", bp)
    wcsv(RES / "by_night.csv", by_night)
    wcsv(DATA / "seers_per_star.csv", [{"k_seers": k, "spread5_stars": int(k_hist["spread5"][k]),
                                         "same5_stars": int(k_hist["same5"][k])} for k in range(6)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：1人・誰か1人でも・合計（1夜あたり） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    labels = ["1人の記録\n（方位0度）", "5人の\n誰か1人でも", "5人の\n1人ずつの合計"]
    v_sp = [res_n["one"]["union_per_night"], res_n["spread5"]["union_per_night"], res_n["spread5"]["sum_per_night"]]
    v_sm = [res_n["one"]["union_per_night"], res_n["same5"]["union_per_night"], res_n["same5"]["sum_per_night"]]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, v_sp, w, color=BLUE, label="5人が別の方向（72度おき）")
    ax.bar(x + w / 2, v_sm, w, color=ORANGE, label="5人が同じ方向（全員0度）")
    for xi, v in zip(x, v_sp):
        ax.text(xi - w / 2, v + 3, f"{v:.1f}", ha="center", fontsize=8.5)
    for xi, v in zip(x, v_sm):
        ax.text(xi + w / 2, v + 3, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.axhline(vis.mean(), color=GRAY, ls="--", lw=1)
    ax.text(-0.55, vis.mean() + 3, f"空全体の見える数 {vis.mean():.1f}", ha="left", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, max(v_sp[2], v_sm[2]) * 1.15)
    ax.set_ylabel("1夜あたりの群れの星の数（10,000夜の平均）", fontsize=9.5)
    ax.set_title("誰か1人でもは見える数を超えないが、合計は超える")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_one_union_sum.png", SRC + "。夜ごとの見える限界・雲はそのまま")

    # ---- 図2：1つの星を何人が見つけたか ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = np.arange(1, 6)
    for off, n, col, lab in [(-0.2, "spread5", BLUE, "別の方向（72度おき）"), (0.2, "same5", ORANGE, "同じ方向（全員0度）")]:
        sh_ = k_hist[n][1:] / k_hist[n][1:].sum() * 100
        ax.bar(ks + off, sh_, 0.4, color=col, label=lab)
        for kk, v in zip(ks, sh_):
            ax.text(kk + off, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}人" for k in ks])
    ax.set_xlabel("1つの星を見つけた人数（5人のうち）"); ax.set_ylabel("誰か1人でも見た星に占める割合（%）")
    ax.set_ylim(0, 75)
    ax.set_title("同じ方向の5人は、同じ星を何度も数える")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_seers_per_star.png", SRC)

    # ---- 図3：人数ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    nn = [b for _, b in BY_N]
    uo = [res_n[a]["union_over_one"] for a, _ in BY_N]
    so = [res_n[a]["sum_over_one"] for a, _ in BY_N]
    fu = [res_n[a]["formula_union_over_one"] for a, _ in BY_N]
    ax.plot(nn, so, "o-", color=ORANGE, label="1人ずつの合計÷1人")
    ax.plot(nn, uo, "o-", color=BLUE, label="誰か1人でも÷1人")
    ax.plot(nn, fu, "x", color=INK, ms=8, label="誰か1人でも÷1人（雲なしの式）")
    for a, b, c in zip(nn, uo, so):
        ax.text(a + 0.15, b - 0.45, f"{b:.2f}", fontsize=8.5, color=BLUE)
        if a > 1:
            ax.text(a - 0.15, c + 0.3, f"{c:.2f}", fontsize=8.5, color=ORANGE, ha="right")
    ax.set_xticks(nn); ax.set_xlabel("見る人の数（向きを360÷人数 度おきに散らす）"); ax.set_ylabel("1人の記録の何倍か")
    ax.set_ylim(0, 11); ax.set_xlim(0.5, 11)
    ax.set_title("合計は人数どおりに増え、誰か1人でもは頭打ちになる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_by_people.png", SRC + "。1人＝方位0度の人")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
