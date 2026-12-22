"""2689 先に来た人の荷物ほど窓口に近い棚に置く置き方では、終わってすぐ帰る人の荷物が遠い棚にあるとき、
返す1件の時間の平均は何秒延びるのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・預ける3割・窓口4つ・空いた近い棚）。
既定（受け取りに来る時刻は入った時刻と関係なし）と、order="reverse"（受け取りに来る時刻の組を
入った順の逆に並べかえる＝後に入った人ほど先に受け取りに来る）を、同じ人・同じ乱数で比べる。
「終わってすぐ帰る人」＝終わってから10分以内に受け取りに来た人。確かめに5分・15分以内も数える。
この場面は新しい乱数を使わない（場面の種2689は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, END_S, WALK_MPS, LOOK_S,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2689）。企画158の共通の場（乱数 seed 2685、100日）"
LIMITS = (5, 10, 15)          # 終わってから何分以内に来た人
MAIN_LIM = 10


def day_stats(B):
    off = B["t_out"] - END_S
    r = {"all_svc": float(B["ret_svc"].mean()), "all_wait_min": float(B["ret_wait"].mean() / 60),
         "clear_min": B["clear_s"] / 60, "line_max": B["ret_line_max"], "n": B["n"]}
    for L in LIMITS:
        s = off < L * 60
        r[f"share_{L}"] = float(s.mean())
        r[f"svc_{L}"] = float(B["ret_svc"][s].mean())
        r[f"dist_{L}"] = float(B["dist"][s].mean())
        r[f"hand_{L}"] = float((B["ret_svc"][s] - LOOK_S - 2 * B["dist"][s] / WALK_MPS).mean())   # 手の時間（8秒×h）
        r[f"wait_{L}_min"] = float(B["ret_wait"][s].mean() / 60)
    return r


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows = {"indep": [], "reverse": []}
    # 1分ごとの返す1件（100日をまとめた合計と人数）
    nb = 30
    acc = {m: {"svc": np.zeros(nb), "dist": np.zeros(nb), "cnt": np.zeros(nb)} for m in rows}
    for D in iter_field():
        for m in rows:
            B = build_day(D, order=m)
            rows[m].append(day_stats(B))
            k = np.minimum(((B["t_out"] - END_S) // 60).astype(int), nb - 1)
            acc[m]["svc"] += np.bincount(k, weights=B["ret_svc"], minlength=nb)
            acc[m]["dist"] += np.bincount(k, weights=B["dist"], minlength=nb)
            acc[m]["cnt"] += np.bincount(k, minlength=nb)
    print("days", round(time.time() - t0, 1))

    def mean_of(m, key):
        return float(np.mean([r[key] for r in rows[m]]))

    res = {}
    for m in rows:
        d = {k: mean_of(m, k) for k in rows[m][0]}
        d["clear_min_summary"] = summ([r["clear_min"] for r in rows[m]])
        res[m] = d
    diff_by_day = {L: np.array([b[f"svc_{L}"] - a[f"svc_{L}"] for a, b in zip(rows["indep"], rows["reverse"])])
                   for L in LIMITS}
    main_d = {
        "limit_min": MAIN_LIM,
        "indep": res["indep"], "reverse": res["reverse"],
        "svc_increase_s": {str(L): res["reverse"][f"svc_{L}"] - res["indep"][f"svc_{L}"] for L in LIMITS},
        "svc_increase_by_day_s": {str(L): summ(diff_by_day[L]) for L in LIMITS},
        "days_svc_longer_pct": {str(L): float(100 * np.mean(diff_by_day[L] > 0)) for L in LIMITS},
        "walk_increase_s": {str(L): 2 * (res["reverse"][f"dist_{L}"] - res["indep"][f"dist_{L}"]) / WALK_MPS for L in LIMITS},
        "hand_increase_s": {str(L): res["reverse"][f"hand_{L}"] - res["indep"][f"hand_{L}"] for L in LIMITS},
        "wait_increase_min": {str(L): res["reverse"][f"wait_{L}_min"] - res["indep"][f"wait_{L}_min"] for L in LIMITS},
        "all_svc_diff_s": res["reverse"]["all_svc"] - res["indep"]["all_svc"],
        "clear_diff_min": res["reverse"]["clear_min"] - res["indep"]["clear_min"],
        "all_wait_diff_min": res["reverse"]["all_wait_min"] - res["indep"]["all_wait_min"],
        "line_max_diff": res["reverse"]["line_max"] - res["indep"]["line_max"],
    }
    out["main"] = main_d

    # ---- 書き出し ----
    by_lim = []
    for L in LIMITS:
        by_lim.append({"limit_min": L, "share_pct": 100 * res["indep"][f"share_{L}"],
                       "svc_indep_s": res["indep"][f"svc_{L}"], "svc_reverse_s": res["reverse"][f"svc_{L}"],
                       "svc_increase_s": main_d["svc_increase_s"][str(L)],
                       "walk_increase_s": main_d["walk_increase_s"][str(L)],
                       "hand_increase_s": main_d["hand_increase_s"][str(L)],
                       "dist_indep_m": res["indep"][f"dist_{L}"], "dist_reverse_m": res["reverse"][f"dist_{L}"],
                       "wait_indep_min": res["indep"][f"wait_{L}_min"], "wait_reverse_min": res["reverse"][f"wait_{L}_min"]})
    with open(RES / "a2689_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_limit.csv", by_lim)
    minute = []
    for k in range(nb):
        minute.append({"minute_from": k, "minute_to": k + 1,
                       "people_per_day": float(acc["indep"]["cnt"][k] / 100),
                       "svc_indep_s": float(acc["indep"]["svc"][k] / acc["indep"]["cnt"][k]),
                       "svc_reverse_s": float(acc["reverse"]["svc"][k] / acc["reverse"]["cnt"][k]),
                       "dist_indep_m": float(acc["indep"]["dist"][k] / acc["indep"]["cnt"][k]),
                       "dist_reverse_m": float(acc["reverse"]["dist"][k] / acc["reverse"]["cnt"][k])})
    wcsv(DATA / "svc_by_minute.csv", minute)
    daily = []
    for i, (a, b) in enumerate(zip(rows["indep"], rows["reverse"])):
        daily.append({"day": i + 1, "n_dep": a["n"], "svc10_indep_s": a["svc_10"], "svc10_reverse_s": b["svc_10"],
                      "wait10_indep_min": a["wait_10_min"], "wait10_reverse_min": b["wait_10_min"],
                      "clear_indep_min": a["clear_min"], "clear_reverse_min": b["clear_min"]})
    wcsv(DATA / "daily.csv", daily)

    # ---- 図1：何分以内に来た人の返す1件 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(LIMITS)); w = 0.36
    va = [res["indep"][f"svc_{L}"] for L in LIMITS]; vb = [res["reverse"][f"svc_{L}"] for L in LIMITS]
    ax.bar(x - w / 2, va, w, color=BLUE, label="受け取りの時刻は入った時刻と関係なし（既定）")
    ax.bar(x + w / 2, vb, w, color=ORANGE, label="後に入った人ほど先に受け取りに来る")
    for xi, a, b in zip(x, va, vb):
        ax.text(xi - w / 2, a + 0.3, f"{a:.2f}", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + 0.3, f"{b:.2f}", ha="center", fontsize=8.5)
    ax.axhline(res["indep"]["all_svc"], color=GRAY, lw=1, ls="--",
               label=f"全員の平均 {res['indep']['all_svc']:.2f}秒（どちらも同じ）")
    ax.set_xticks(x); ax.set_xticklabels([f"終わってから{L}分以内に\n来た人" for L in LIMITS], fontsize=9)
    ax.set_ylabel("返す1件の時間の平均（秒）"); ax.set_ylim(0, max(vb) * 1.28)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("早く来る人の荷物が遠い棚にあると、その人たちの1件が延びる")
    save(fig, "a2689_svc_first_minutes.png", SRC + "。100日の日ごとの平均を平均")

    # ---- 図2：終わってから何分目に来たかごとの返す1件 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    mm = np.arange(nb) + 0.5
    ax.plot(mm, [r["svc_indep_s"] for r in minute], "-", color=BLUE, lw=2, label="関係なし（既定）")
    ax.plot(mm, [r["svc_reverse_s"] for r in minute], "-", color=ORANGE, lw=2, label="後に入った人ほど先に来る")
    ax.axvline(MAIN_LIM, color=GRAY, lw=1, ls=":")
    ax.text(MAIN_LIM + 0.3, 13.4, "10分", fontsize=8.5, color=INK)
    ax.set_xlim(0, 30); ax.set_ylim(12.5, None)
    ax.set_xlabel("終わってから受け取りに来た時刻（分、1分ごと）"); ax.set_ylabel("返す1件の時間の平均（秒）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("並べかえると、早く来る人ほど遠い棚、遅く来る人ほど近い棚になる")
    save(fig, "a2689_svc_by_minute.png", SRC + "。100日分の人をまとめて1分ごとに平均。縦軸は12.5秒から")

    # ---- 図3：待ちと列が消えるまで ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["関係なし\n（既定）", "後に入った人ほど\n先に来る"]
    for ax, v, yl, tt in [(axes[0], [res["indep"]["wait_10_min"], res["reverse"]["wait_10_min"]],
                           "10分以内に来た人の待ちの平均（分）", "10分以内に来た人の待ち"),
                          (axes[1], [res["indep"]["clear_min"], res["reverse"]["clear_min"]],
                           "受け取りの列が消えるまで（分）", "列が消えるまで（全員）")]:
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, f"{vv:.2f}分", ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("早く来る人の待ちは延びるが、列が消える時刻はほぼ同じ", y=1.02)
    save(fig, "a2689_wait_clear.png", SRC + "。100日の日ごとの値の平均")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)
    for L in LIMITS:
        print(L, res["indep"][f"svc_{L}"], res["reverse"][f"svc_{L}"], main_d["svc_increase_s"][str(L)])


if __name__ == "__main__":
    main()
