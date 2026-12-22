"""2688 番号札の順に棚に並べる置き方と、空いた近い棚に置く置き方とで、預かる1件の時間と返す1件の時間はどう入れかわるのか？（荷物の預かり）

企画158の共通の場（場の種2685）の100日をそのまま使い、置き方だけを変えて数え直す（同じ人に同じ乱数）。
policy="near"（空いた近い棚、返すとき控えで棚を見る5秒）と policy="numbered"（窓口ごとに600個の束）。
比べる式：返す1件の差（近い棚−番号札）＝見る5秒−（番号札の距離−近い棚の距離）×2÷1.25。
確かめ：見る時間0・2.5・10秒（近い棚だけ変わる）、用意する場所1,600・3,200個（番号札だけ変わる）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, FIELD_EXPECTED, LOOK_S, WALK_MPS, PREP_SLOTS,
                    SLOT_PER_DAN, DAN_PER_TANA, TANA_PER_ROW, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2688
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場（来る人5,000・預ける3割・窓口4つ・100日、乱数 seed 2685）"
ROW_SLOTS = SLOT_PER_DAN * DAN_PER_TANA * TANA_PER_ROW
N_ROWS = 16


def run(DS, **kw):
    acc = {k: [] for k in ("dep_svc", "ret_svc", "dist", "clear", "dep_wait", "ret_wait", "over", "max_row")}
    rows_cnt = np.zeros(N_ROWS)
    for D in DS:
        B = build_day(D, **kw)
        acc["dep_svc"].append(B["dep_svc"].mean()); acc["ret_svc"].append(B["ret_svc"].mean())
        acc["dist"].append(B["dist"].mean()); acc["clear"].append(B["clear_s"] / 60)
        acc["dep_wait"].append(B["dep_wait"].mean()); acc["ret_wait"].append(B["ret_wait"].mean() / 60)
        acc["over"].append(int((B["slot"] >= kw.get("prep", PREP_SLOTS)).sum()) if kw.get("policy") == "numbered" else 0)
        row = np.asarray(B["slot"]) // ROW_SLOTS
        acc["max_row"].append(int(row.max()) + 1)
        rows_cnt += np.bincount(np.minimum(row, N_ROWS - 1), minlength=N_ROWS)
    s = {"dep_svc_mean_s": float(np.mean(acc["dep_svc"])), "ret_svc_mean_s": float(np.mean(acc["ret_svc"])),
         "dist_mean_m": float(np.mean(acc["dist"])), "clear_mean_min": float(np.mean(acc["clear"])),
         "dep_wait_mean_s": float(np.mean(acc["dep_wait"])), "ret_wait_mean_min": float(np.mean(acc["ret_wait"])),
         "over_prep_mean": float(np.mean(acc["over"])), "rows_used_mean": float(np.mean(acc["max_row"]))}
    return s, rows_cnt / len(DS)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    DS = list(iter_field())
    near, near_rows = run(DS, policy="near")
    num, num_rows = run(DS, policy="numbered")
    d_diff = num["dist_mean_m"] - near["dist_mean_m"]
    walk_diff = 2.0 * d_diff / WALK_MPS
    out["main"] = {"near": near, "numbered": num,
                   "dep_svc_diff_num_minus_near_s": num["dep_svc_mean_s"] - near["dep_svc_mean_s"],
                   "ret_svc_diff_near_minus_num_s": near["ret_svc_mean_s"] - num["ret_svc_mean_s"],
                   "dist_diff_num_minus_near_m": d_diff, "walk_diff_num_minus_near_s": walk_diff,
                   "formula_ret_diff_near_minus_num_s": LOOK_S - walk_diff,
                   "formula_dep_diff_num_minus_near_s": walk_diff,
                   "look_where_swap_disappears_s": walk_diff,
                   "clear_diff_near_minus_num_min": near["clear_mean_min"] - num["clear_mean_min"],
                   "dep_wait_diff_near_minus_num_s": near["dep_wait_mean_s"] - num["dep_wait_mean_s"]}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：見る時間（近い棚だけ変わる）・用意する場所（番号札だけ変わる） ----
    robust = [{"variant": "近い棚・見る5秒（共通の場）", "policy": "near", "look_s": LOOK_S, "prep": 0, **near},
              {"variant": "番号札・用意2,400個（共通の場）", "policy": "numbered", "look_s": 0.0, "prep": PREP_SLOTS, **num}]
    for lk in (0.0, 2.5, 10.0):
        s, _ = run(DS, policy="near", look=lk)
        robust.append({"variant": f"近い棚・見る{lk:g}秒", "policy": "near", "look_s": lk, "prep": 0, **s})
    for pr in (1600, 3200):
        s, _ = run(DS, policy="numbered", prep=pr)
        robust.append({"variant": f"番号札・用意{pr:,}個", "policy": "numbered", "look_s": 0.0, "prep": pr, **s})
    for r in robust:
        r["ret_shorter_than_numbered2400"] = bool(r["ret_svc_mean_s"] < num["ret_svc_mean_s"]) if r["policy"] == "near" else None
    out["robust"] = robust

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "rows_used.csv", [{"row": i + 1, "one_way_m": float(1 + i), "near_items": float(a), "numbered_items": float(b)}
                                  for i, (a, b) in enumerate(zip(near_rows, num_rows))])

    # ---- 図1：預かる1件と返す1件 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    x = np.arange(2); w = 0.36
    a = [near["dep_svc_mean_s"], near["ret_svc_mean_s"]]; b = [num["dep_svc_mean_s"], num["ret_svc_mean_s"]]
    ax.bar(x - w / 2, a, w, color=BLUE, label="空いた近い棚に置く（返すとき見る5秒）")
    ax.bar(x + w / 2, b, w, color=ORANGE, label="番号札の順（窓口ごとに600個の束）")
    for xi, v in zip(x - w / 2, a):
        ax.text(xi, v + 0.3, f"{v:.3f}秒", ha="center", fontsize=9)
    for xi, v in zip(x + w / 2, b):
        ax.text(xi, v + 0.3, f"{v:.3f}秒", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["預かる1件", "返す1件"])
    ax.set_ylim(0, 28); ax.set_ylabel("1件の時間の平均（秒、100日）")
    ax.set_title("預かるときは近い棚が短く、返すときは番号札が短い")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_svc_bars.png", SRC)

    # ---- 図2：見る時間を変えたとき ----
    looks = np.array([0.0, 2.5, 5.0, 10.0])
    vals = {}
    for r in robust:
        if r["policy"] == "near":
            vals[r["look_s"]] = r["ret_svc_mean_s"]
    yv = np.array([vals[l] for l in looks])
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot(looks, yv, color=BLUE, marker="o", lw=2, label="空いた近い棚（返す1件）")
    ax.axhline(num["ret_svc_mean_s"], color=ORANGE, lw=2, label="番号札の順（返す1件、見る時間なし）")
    for l, v in zip(looks, yv):
        ax.text(l + 0.15, v - 0.9, f"{v:.3f}", fontsize=8.5, color=BLUE)
    ax.axvline(walk_diff, color=GRAY, lw=1, ls=":")
    ax.text(walk_diff + 0.15, 25.2, f"見る時間{walk_diff:.3f}秒で同じ\n（距離の差の往復）", fontsize=8.5, color=INK)
    ax.set_xlim(-0.3, 10.5); ax.set_ylim(0, 28)
    ax.set_xlabel("近い棚の置き方で、返すとき控えで棚を見る時間（秒）"); ax.set_ylabel("返す1件の時間の平均（秒）")
    ax.set_title("入れかわるかは、置いた「見る5秒」しだい")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    save(fig, f"a{NO}_look_seconds.png", SRC + "。見る時間は近い棚の置き方だけに足す")

    # ---- 図3：荷物を置いた列（窓口からの距離） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    rr = np.arange(1, N_ROWS + 1)
    ax.bar(rr - 0.2, near_rows, 0.4, color=BLUE, label=f"空いた近い棚（平均{near['dist_mean_m']:.3f}m）")
    ax.bar(rr + 0.2, num_rows, 0.4, color=ORANGE, label=f"番号札の順（平均{num['dist_mean_m']:.3f}m）")
    ax.set_xticks(rr); ax.set_xlim(0.3, 13.7); ax.set_ylim(0, 265)
    ax.set_xlabel("棚の列（列1は窓口から1m、列ごとに1m遠い）"); ax.set_ylabel("1日に置いた荷物の数（100日の平均）")
    ax.set_title("近い棚は列1〜8に詰まり、番号札は束ごとに飛び飛びで列11まで使う")
    ax.legend(fontsize=9, frameon=False)
    save(fig, f"a{NO}_rows_used.png", SRC + "。1列＝200個（10棚×5段×4個）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
