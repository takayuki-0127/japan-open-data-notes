"""2696 来る人が3,000人の会場と10,000人の会場で、預ける人1人あたりの窓口の数を同じにすると、受け取りの列が消えるまでの時間は同じになるのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、預ける3割・空いた近い棚）で、来る人と窓口の数を変える。
3,000人は窓口3つ、10,000人は窓口10（預ける人の見込み900人・3,000人に対し、どちらも300人に1つ）。
預けるときも返すときも同じ数の窓口。棚は同じ形（人数が多いほど遠い列まで使う）。
来る人 n 人のときは、1日ごとに引いた10,000人分の乱数の先頭 n 行を使う（共通の場のとおり）。
場面の乱数は使わない（場面の種2696は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, RET_BASE, LOOK_S, WALK_MPS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2696
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場、乱数 seed 2685、100日の平均"
CASES = [(3000, 3), (5000, 5), (10000, 10), (5000, 4)]


def run(days, n_visit, c, tana_per_row=10):
    keep = common.TANA_PER_ROW
    common.TANA_PER_ROW = tana_per_row          # 1列の棚の数（確かめで20に変える。終わったら戻す）
    try:
        clr, svc, dist, nn, walk, hand, form, wait, lmax, rows_used = [], [], [], [], [], [], [], [], [], []
        for D in days:
            B = build_day(D, n_visit=n_visit, c_in=c, c_out=c)
            clr.append(B["clear_s"] / 60); svc.append(B["ret_svc"].mean()); dist.append(B["dist"].mean())
            nn.append(B["n"]); walk.append((2 * B["dist"] / WALK_MPS).mean())
            hand.append(RET_BASE * D["h_out"][B["idx"]].mean())
            form.append(B["n"] * B["ret_svc"].mean() / c / 60)
            wait.append(B["ret_wait"].mean() / 60); lmax.append(B["ret_line_max"])
            rows_used.append(B["dist"].max())
    finally:
        common.TANA_PER_ROW = keep
    clr = np.array(clr)
    return {"n_visit": n_visit, "counters": c, "tana_per_row": tana_per_row,
            "n_dep_mean": float(np.mean(nn)), "dep_per_counter": float(np.mean(nn) / c),
            "clear_min": float(clr.mean()), "clear_q10": float(q_inv(clr, 0.1)), "clear_q90": float(q_inv(clr, 0.9)),
            "ret_svc_s": float(np.mean(svc)), "hand_s": float(np.mean(hand)), "look_s": LOOK_S,
            "walk_s": float(np.mean(walk)), "dist_m": float(np.mean(dist)), "dist_max_m": float(np.mean(rows_used)),
            "formula_min": float(np.mean(form)), "ret_wait_min": float(np.mean(wait)), "ret_line_max": float(np.mean(lmax))}, clr


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    days = list(iter_field())

    tab, per_day = [], {}
    for n, c in CASES:
        r, clr = run(days, n, c)
        tab.append(r); per_day[(n, c)] = clr
    for n, c in CASES[:3]:
        tab.append(run(days, n, c, tana_per_row=20)[0])
    a, z = tab[0], tab[2]
    a20, z20 = tab[4], tab[6]
    out["main"] = {"v3000_c3": a, "v10000_c10": z, "v5000_c5": tab[1], "v5000_c4_base": tab[3],
                   "clear_ratio_10000_over_3000": z["clear_min"] / a["clear_min"],
                   "clear_diff_min": z["clear_min"] - a["clear_min"],
                   "svc_ratio_10000_over_3000": z["ret_svc_s"] / a["ret_svc_s"],
                   "formula_ratio_10000_over_3000": z["formula_min"] / a["formula_min"],
                   "days_10000_longer_pct": float(100 * np.mean(per_day[(10000, 10)] > per_day[(3000, 3)]))}
    out["row20"] = {"v3000_c3": a20, "v5000_c5": tab[5], "v10000_c10": z20,
                    "clear_ratio_10000_over_3000": z20["clear_min"] / a20["clear_min"]}
    out["table"] = tab

    # ---- 書き出し ----
    with open(RES / "cases.csv", "w", encoding="utf-8") as f:
        ks = list(tab[0].keys()); f.write(",".join(ks) + "\n")
        for x in tab:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "days_clear.csv", "w", encoding="utf-8") as f:
        f.write("day,clear_min_3000_c3,clear_min_5000_c5,clear_min_10000_c10,clear_min_5000_c4\n")
        for d in range(len(days)):
            f.write(f"{d + 1}," + ",".join(f"{per_day[k][d]:.6f}" for k in CASES) + "\n")

    # ---- 図1：列が消えるまで ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    sel = tab[:3]; xs = np.arange(3)
    v = [r["clear_min"] for r in sel]; fv = [r["formula_min"] for r in sel]
    ax.bar(xs, v, color=[BLUE, GRAY, ORANGE], width=0.55, label="数えた値（100日の平均）")
    ax.scatter(xs, fv, color=INK, marker="_", s=400, zorder=3, label="目安：人数×返す1件の平均÷窓口の数")
    for i, vv in enumerate(v):
        ax.text(i, vv / 2, f"{vv:.3f}分", ha="center", fontsize=10, color="white")
    ax.set_xticks(xs); ax.set_xticklabels(["来る人3,000\n窓口3つ", "来る人5,000\n窓口5つ", "来る人10,000\n窓口10"])
    ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel("列が消えるまで（終わってからの分）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("預ける人300人に窓口1つでそろえても、列が消えるまでは同じにならない", fontsize=11.5)
    save(fig, "a2696_clear_by_size.png", SRC)

    # ---- 図2：返す1件の時間の内わけ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    hand = [r["hand_s"] for r in sel]; look = [r["look_s"] for r in sel]; walk = [r["walk_s"] for r in sel]
    ax.bar(xs, hand, color=GRAY, width=0.55, label="手の時間")
    ax.bar(xs, look, bottom=hand, color=LIGHT, width=0.55, label="控えで棚を見る5秒")
    bt = [h + l for h, l in zip(hand, look)]
    ax.bar(xs, walk, bottom=bt, color=ORANGE, width=0.55, label="棚までの往復")
    for i in range(3):
        ax.text(i, bt[i] + walk[i] + 0.4, f"{sel[i]['ret_svc_s']:.3f}秒", ha="center", fontsize=9.5)
        ax.text(i, bt[i] + walk[i] / 2, f"{walk[i]:.3f}", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs); ax.set_xticklabels(["来る人3,000\n窓口3つ", "来る人5,000\n窓口5つ", "来る人10,000\n窓口10"])
    ax.set_ylim(0, max(r["ret_svc_s"] for r in sel) * 1.18); ax.set_ylabel("返す1件の時間の平均（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("返す1件の時間の内わけ", fontsize=12)
    save(fig, "a2696_ret_svc_parts.png", SRC)

    # ---- 図3：1列の棚を20棚にした確かめ ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    w = 0.36
    v10 = [r["clear_min"] for r in tab[:3]]; v20 = [r["clear_min"] for r in tab[4:7]]
    ax.bar(xs - w / 2, v10, width=w, color=BLUE, label="1列10棚（共通の場）")
    ax.bar(xs + w / 2, v20, width=w, color=GREEN, label="1列20棚")
    for i in range(3):
        ax.text(i - w / 2, v10[i] + 2, f"{v10[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, v20[i] + 2, f"{v20[i]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(["来る人3,000\n窓口3つ", "来る人5,000\n窓口5つ", "来る人10,000\n窓口10"])
    ax.set_ylim(0, max(v10) * 1.2); ax.set_ylabel("列が消えるまで（終わってからの分）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1列の棚の数を変える（遠くなり方を変える）", fontsize=12)
    save(fig, "a2696_row20.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
