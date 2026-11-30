"""A1760 1秒あたりの件数がいちばん多い秒は、使用量がいちばん高い秒と何回に1回重なり、件数の上位の秒で使用量の上位の秒をどれだけ拾えるのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, release_time, usage_ms, max_mean, first_ge, half_up, save, FIG, RES, DATA, FIELD_EXPECTED,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SKIP_MS, HOUR_MS)

SCENE_SEED = 1760   # この場面は乱数を使わない（場の処理の列に決まりを当てるだけ）
S0, S1 = 60, 3600   # 60〜3,599秒の3,540秒
KS = [1, 5, 10, 30, 60]
SRC = "出典：架空のアプリ1つと台1つの処理の列200時間（作成者が置いた値。共通の場 seed 1749）"


def order(v):
    """大きい順（同点は早い秒を上）の秒の並び（0始まりの位置）"""
    return np.argsort(-v, kind="stable")


def main():
    t0 = time.time()
    hours = make_field()
    allmb = np.concatenate([h[1] for h in hours]); alldur = np.concatenate([h[2] for h in hours])
    rows, mxs, mns, sec_rows = [], [], [], []
    ov = {key: {k: [] for k in KS} for key in ["count", "mb", "count_vs_meanuse"]}
    for h, (t, mb, d) in enumerate(hours):
        rel = release_time(t, d)
        u = usage_ms(t, mb, rel)
        mx, mn = max_mean(u); mxs.append(mx); mns.append(mn)
        us = u.reshape(3600, 1000)
        umax = us.max(axis=1)[S0:S1]
        umean = us.mean(axis=1)[S0:S1]
        sec = t // 1000
        cnt = np.bincount(sec, minlength=3600)[S0:S1].astype(np.float64)
        amb = np.bincount(sec, weights=mb, minlength=3600)[S0:S1]
        oc, ou, om, oum = order(cnt), order(umax), order(amb), order(umean)
        for k in KS:
            ov["count"][k].append(len(np.intersect1d(oc[:k], ou[:k])))
            ov["mb"][k].append(len(np.intersect1d(om[:k], ou[:k])))
            ov["count_vs_meanuse"][k].append(len(np.intersect1d(oc[:k], oum[:k])))
        rank_c = np.empty(len(cnt), int); rank_c[oc] = np.arange(1, len(cnt) + 1)
        rank_m = np.empty(len(cnt), int); rank_m[om] = np.arange(1, len(cnt) + 1)
        rank_u = np.empty(len(cnt), int); rank_u[ou] = np.arange(1, len(cnt) + 1)
        top_u = int(ou[0]); top_c = int(oc[0])
        top_c_late = int(np.flatnonzero(cnt == cnt[top_c])[-1])   # 確かめ：同点を遅い秒を上にした場合
        rows.append({"hour": h + 1, "top_count_sec": top_c + S0, "top_count_n": int(cnt[top_c]),
                     "top_use_sec": top_u + S0, "top_use_mb": float(umax[top_u]),
                     "same_top": top_c == top_u, "same_top_late_tiebreak": top_c_late == top_u, "count_at_top_use_sec": int(cnt[top_u]),
                     "count_rank_of_top_use_sec": int(rank_c[top_u]), "mb_rank_of_top_use_sec": int(rank_m[top_u]),
                     "use_rank_of_top_count_sec": int(rank_u[top_c]), "use_at_top_count_sec": float(umax[top_c]),
                     "arrived_mb_at_top_use_sec": float(amb[top_u]),
                     "biggest_job_at_top_use_sec": int(mb[sec == top_u + S0].max()) if (sec == top_u + S0).any() else 0,
                     "corr_count_use": float(np.corrcoef(cnt, umax)[0, 1]), "corr_mb_use": float(np.corrcoef(amb, umax)[0, 1]),
                     "count_max_ties": int((cnt == cnt[top_c]).sum()),
                     **{f"ov_count_top{k}": ov["count"][k][-1] for k in KS}, **{f"ov_mb_top{k}": ov["mb"][k][-1] for k in KS}})
        if h == 0:
            sec_rows = pd.DataFrame({"sec": np.arange(S0, S1), "count": cnt.astype(int), "arrived_mb": amb.astype(int),
                                     "use_max_mb": umax.astype(int), "use_mean_mb": umean})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "hourly_top_seconds.csv", index=False)
    sec_rows.to_csv(DATA / "hour1_seconds.csv", index=False)
    got = {"n_total": int(len(allmb)), "mb_mean": round(float(allmb.mean()), 3), "mb_max": int(allmb.max()),
           "mb_q99": int(first_ge(allmb, 0.99)), "dur_mean": round(float(alldur.mean()), 3), "h1_n": int(len(hours[0][0])),
           "first_t": int(hours[0][0][0]), "first_mb": int(hours[0][1][0]), "first_ms": int(hours[0][2][0]),
           "use_mean": round(float(np.mean(mns)), 3), "max_mean": round(float(np.mean(mxs)), 3),
           "max_min": int(round(min(mxs))), "max_max": int(round(max(mxs)))}
    got = {k: got[k] for k in FIELD_EXPECTED}
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_match": got == FIELD_EXPECTED},
           "n_seconds": S1 - S0}
    n = S1 - S0
    topk = []
    for k in KS:
        topk.append({"k": k, "random_expect": k * k / n,
                     "count_mean": float(np.mean(ov["count"][k])), "count_hours_ge1": int((np.array(ov["count"][k]) >= 1).sum()),
                     "count_hours_zero": int((np.array(ov["count"][k]) == 0).sum()),
                     "count_over_random": float(np.mean(ov["count"][k]) / (k * k / n)),
                     "count_share_pct": float(np.mean(ov["count"][k]) / k * 100),
                     "mb_mean": float(np.mean(ov["mb"][k])), "mb_hours_ge1": int((np.array(ov["mb"][k]) >= 1).sum()),
                     "mb_share_pct": float(np.mean(ov["mb"][k]) / k * 100),
                     "count_vs_meanuse_mean": float(np.mean(ov["count_vs_meanuse"][k]))})
    topk = pd.DataFrame(topk)
    topk.to_csv(RES / "topk_overlap.csv", index=False)
    out["topk"] = topk.to_dict(orient="records")
    out["top1"] = {"hours_same_top": int(df["same_top"].sum()), "hours": len(df),
                   "same_top_pct": float(df["same_top"].mean() * 100),
                   "one_in_hours": float(len(df) / max(1, int(df["same_top"].sum()))),
                   "random_hit_top1_pct": float(1 / n * 100),
                   "hours_same_top_late_tiebreak": int(df["same_top_late_tiebreak"].sum()),
                   "hours_same_top_by_mb": int((df["mb_rank_of_top_use_sec"] == 1).sum()),
                   "count_rank_of_top_use_q50": first_ge(df["count_rank_of_top_use_sec"], 0.5),
                   "count_rank_of_top_use_q90": first_ge(df["count_rank_of_top_use_sec"], 0.9),
                   "count_rank_of_top_use_min": int(df["count_rank_of_top_use_sec"].min()),
                   "count_rank_of_top_use_max": int(df["count_rank_of_top_use_sec"].max()),
                   "count_rank_of_top_use_le10_hours": int((df["count_rank_of_top_use_sec"] <= 10).sum()),
                   "count_rank_of_top_use_le354_hours": int((df["count_rank_of_top_use_sec"] <= 354).sum()),
                   "mb_rank_of_top_use_q50": first_ge(df["mb_rank_of_top_use_sec"], 0.5),
                   "mb_rank_of_top_use_le10_hours": int((df["mb_rank_of_top_use_sec"] <= 10).sum()),
                   "use_rank_of_top_count_q50": first_ge(df["use_rank_of_top_count_sec"], 0.5),
                   "count_at_top_use_mean": float(df["count_at_top_use_sec"].mean()),
                   "top_count_n_mean": float(df["top_count_n"].mean()),
                   "top_count_n_min": int(df["top_count_n"].min()), "top_count_n_max": int(df["top_count_n"].max()),
                   "hours_top_count_tied": int((df["count_max_ties"] > 1).sum()),
                   "top_use_mb_mean": float(df["top_use_mb"].mean()), "use_at_top_count_mean": float(df["use_at_top_count_sec"].mean()),
                   "use_at_top_count_over_top_use_pct": float((df["use_at_top_count_sec"] / df["top_use_mb"]).mean() * 100),
                   "biggest_job_at_top_use_q50": first_ge(df["biggest_job_at_top_use_sec"], 0.5),
                   "corr_count_use_mean": float(df["corr_count_use"].mean()), "corr_mb_use_mean": float(df["corr_mb_use"].mean())}
    json.dump(out, open(RES / "a1760_main.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 図1：1時間目の秒ごと
    s = sec_rows
    oc, ou = order(s["count"].to_numpy().astype(float)), order(s["use_max_mb"].to_numpy().astype(float))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.scatter(s["count"], s["use_max_mb"], s=5, color=LIGHT, alpha=0.6, label="ほかの秒")
    ax.scatter(s["count"].iloc[oc[:10]], s["use_max_mb"].iloc[oc[:10]], s=40, color=ORANGE, label="件数の上位10秒")
    ax.scatter(s["count"].iloc[ou[:10]], s["use_max_mb"].iloc[ou[:10]], s=40, color=BLUE, marker="^", label="使用量の上位10秒")
    ax.set_xlabel("その秒に来た件数"); ax.set_ylabel("その秒の使用量の最大（MB）")
    ax.set_ylim(0, s["use_max_mb"].max() * 1.08)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ovl = len(np.intersect1d(oc[:10], ou[:10]))
    ax.set_title(f"1時間目の3,540秒：件数の上位10秒と使用量の上位10秒の重なりは{ovl}秒")
    save(fig, "a1760_hour1_scatter.png", SRC)

    # 図2：上位k秒の重なり（拾えた割合）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xs = np.arange(len(topk))
    ax.bar(xs - 0.27, topk["count_share_pct"], 0.26, color=ORANGE, label="件数の上位k秒で拾えた割合")
    ax.bar(xs, topk["mb_share_pct"], 0.26, color=GREEN, label="来た量の合計の上位k秒で拾えた割合")
    ax.bar(xs + 0.27, topk["random_expect"] / topk["k"] * 100, 0.26, color=GRAY, label="でたらめにk秒選んだときの見込み")
    for i in xs:
        ax.text(i - 0.27, topk["count_share_pct"][i] + 0.6, f"{half_up(topk['count_share_pct'][i], 2):.2f}", ha="center", fontsize=7.5)
        ax.text(i, topk["mb_share_pct"][i] + 0.6, f"{half_up(topk['mb_share_pct'][i], 2):.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"上位{k}秒" for k in topk["k"]])
    ax.set_ylabel("使用量の上位k秒のうち拾えた割合（%）"); ax.set_ylim(0, max(topk["mb_share_pct"].max(), topk["count_share_pct"].max()) * 1.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("使用量の上位の秒を、件数・来た量の上位の秒でどれだけ拾えたか（200時間の平均）")
    save(fig, "a1760_topk_overlap.png", SRC)

    # 図3：使用量がいちばん高い秒の、件数の順位
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(0, n + 177, 177)
    ax.hist(df["count_rank_of_top_use_sec"], bins=bins, color=ORANGE, edgecolor="white")
    ax.set_xlabel("使用量がいちばん高い秒の、件数の順位（3,540秒の中。1が件数のいちばん多い秒）")
    ax.set_ylabel("時間の数"); ax.set_xlim(0, n)
    ax.set_title("使用量がいちばん高い秒の件数の順位（200時間）")
    save(fig, "a1760_top_use_count_rank.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
