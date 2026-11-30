"""A1759 量の大きい上位1%の処理の量を半分にすると、使用量の最大と平均はそれぞれ何%下がるのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, check_field, release_time, usage_ms, fast_max_mean, first_ge, save, FIG, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SKIP_MS, HOUR_MS, BASE_MB)

SCENE_SEED = 1759   # この場面は乱数を使わない（場の処理の列に決まりを当てるだけ）
SRC = "出典：架空のアプリ1つと台1つの処理の列200時間（作成者が置いた値。共通の場 seed 1749）"


def stay_ms(t, rel):
    """60秒〜1時間の中で、その処理が使用量に入っていたミリ秒（始まりから返るまで）"""
    return np.clip(np.minimum(rel, HOUR_MS) - np.maximum(t, SKIP_MS), 0, None)


def run_rule(hours, rels, base, thr, how):
    """thr を超える処理の量を変えて、1時間ごとの最大・平均を出す。how：half＝ceil(量÷2)、cap＝thr で頭打ち"""
    rows = []
    for h, ((t, mb, d), rel) in enumerate(zip(hours, rels)):
        big = mb > thr
        mb2 = mb.copy()
        mb2[big] = (mb[big] + 1) // 2 if how == "half" else thr
        mx, mn = fast_max_mean(t, mb2, rel)
        rows.append({"hour": h + 1, "max_before": base[h][0], "mean_before": base[h][1], "max_after": mx, "mean_after": mn})
    df = pd.DataFrame(rows)
    df["max_down_pct"] = (1 - df["max_after"] / df["max_before"]) * 100
    df["mean_down_pct"] = (1 - df["mean_after"] / df["mean_before"]) * 100
    return df


def summ(df):
    return {"max_before_mean": float(df["max_before"].mean()), "max_after_mean": float(df["max_after"].mean()),
            "mean_before_mean": float(df["mean_before"].mean()), "mean_after_mean": float(df["mean_after"].mean()),
            "max_down_pct_avg_ratio": float(df["max_down_pct"].mean()), "mean_down_pct_avg_ratio": float(df["mean_down_pct"].mean()),
            "max_down_pct_of_means": float((1 - df["max_after"].mean() / df["max_before"].mean()) * 100),
            "mean_down_pct_of_means": float((1 - df["mean_after"].mean() / df["mean_before"].mean()) * 100),
            "max_down_q10": first_ge(df["max_down_pct"], 0.1), "max_down_q50": first_ge(df["max_down_pct"], 0.5),
            "max_down_q90": first_ge(df["max_down_pct"], 0.9), "max_down_min": float(df["max_down_pct"].min()),
            "max_down_max": float(df["max_down_pct"].max()),
            "mean_down_min": float(df["mean_down_pct"].min()), "mean_down_max": float(df["mean_down_pct"].max()),
            "hours_max_down_ge_mean_down": int((df["max_down_pct"] >= df["mean_down_pct"]).sum()),
            "hours_max_down_zero": int((df["max_down_pct"] == 0).sum()),
            "max_after_q50": first_ge(df["max_after"], 0.5), "max_after_q90": first_ge(df["max_after"], 0.9),
            "max_before_q50": first_ge(df["max_before"], 0.5), "max_before_q90": first_ge(df["max_before"], 0.9),
            "ratio_max_to_mean_down": float(df["max_down_pct"].mean() / df["mean_down_pct"].mean())}


def main():
    t0 = time.time()
    hours = make_field()
    fc = check_field(hours)
    out = {"field_check": {"expected": fc["expected"], "got": fc["got"], "all_match": fc["all_match"]}}
    rels = [release_time(t, d) for t, mb, d in hours]
    base = list(zip(fc["hourly_max"], fc["hourly_mean"]))
    # 処理の表から出す最大・平均が、各ミリ秒の値（usage_ms）から出したものと同じか
    fast = [fast_max_mean(t, mb, r) for (t, mb, d), r in zip(hours, rels)]
    out["fast_equals_ms"] = bool(all(a[0] == b[0] and abs(a[1] - b[1]) < 1e-6 for a, b in zip(fast, base)))
    allmb = np.concatenate([h[1] for h in hours])
    thr = int(first_ge(allmb, 0.99))
    big = allmb > thr
    out["threshold"] = {"q99_mb": thr, "n_all": int(len(allmb)), "n_big": int(big.sum()), "big_share_pct": float(big.mean() * 100),
                        "mb_share_big_pct": float(allmb[big].sum() / allmb.sum() * 100),
                        "mb_cut_share_pct": float((allmb[big] - (allmb[big] + 1) // 2).sum() / allmb.sum() * 100),
                        "big_mb_mean": float(allmb[big].mean()), "big_mb_min": int(allmb[big].min()), "mb_max": int(allmb.max())}
    main_df = run_rule(hours, rels, base, thr, "half")
    main_df.to_csv(DATA / "hourly_top1pct_half.csv", index=False)
    out["main"] = summ(main_df)
    # 平均の下がり方は式どおり：返した量×中にいた時間の和÷3,540,000（使用量のうち基本の量を除いた分のうち、上位1%の分の半分）
    cut_ms, all_ms, big_ms = 0.0, 0.0, 0.0
    peak_rows = []
    for h, ((t, mb, d), rel) in enumerate(zip(hours, rels)):
        s = stay_ms(t, rel).astype(np.float64)
        b = mb > thr
        cut_ms += float(((mb - (mb + 1) // 2) * s)[b].sum()); all_ms += float((mb * s).sum()); big_ms += float((mb * s)[b].sum())
        # 最大の時刻（60秒以後で最初に最大になったミリ秒）に入っていた処理の中身
        u = usage_ms(t, mb, rel)
        tp = SKIP_MS + int(np.argmax(u[SKIP_MS:]))
        act = (t <= tp) & (rel > tp)
        peak_rows.append({"hour": h + 1, "peak_ms": tp, "peak_mb": float(u[tp]), "n_active": int(act.sum()),
                          "n_big_active": int((act & b).sum()), "big_mb_active": int(mb[act & b].sum()),
                          "job_mb_active": int(mb[act].sum()),
                          "biggest_active_mb": int(mb[act].max())})
    pk = pd.DataFrame(peak_rows)
    pk["big_share_of_jobs_pct"] = pk["big_mb_active"] / pk["job_mb_active"] * 100
    pk.to_csv(DATA / "hourly_peak_contents.csv", index=False)
    n_ms = (HOUR_MS - SKIP_MS) * len(hours)
    out["mean_formula"] = {"mean_drop_mb_formula": cut_ms / n_ms,
                           "mean_drop_mb_measured": float(main_df["mean_before"].mean() - main_df["mean_after"].mean()),
                           "big_share_of_job_usage_pct": big_ms / all_ms * 100,
                           "job_usage_mean_mb": all_ms / n_ms, "base_mb": BASE_MB,
                           "mean_drop_pct_of_job_usage": cut_ms / all_ms * 100}
    out["peak_contents"] = {"big_share_of_jobs_at_peak_mean_pct": float(pk["big_share_of_jobs_pct"].mean()),
                            "big_share_of_jobs_at_peak_q50_pct": first_ge(pk["big_share_of_jobs_pct"], 0.5),
                            "hours_with_big_at_peak": int((pk["n_big_active"] > 0).sum()),
                            "n_big_active_mean": float(pk["n_big_active"].mean()), "n_active_mean": float(pk["n_active"].mean()),
                            "biggest_active_mb_q50": first_ge(pk["biggest_active_mb"], 0.5),
                            "hours_no_big_at_peak_and_max_not_down": int(((pk["n_big_active"] == 0).to_numpy() & (main_df["max_down_pct"] == 0).to_numpy()).sum())}
    # 確かめ：線の高さ（上位10%・5%・1%・0.1%）と、半分にする代わりに線で頭打ちにする
    rb = []
    for q, lab in [(0.9, "上位10%"), (0.95, "上位5%"), (0.99, "上位1%"), (0.999, "上位0.1%")]:
        th = int(first_ge(allmb, q))
        for how in ["half", "cap"]:
            df = main_df if (q == 0.99 and how == "half") else run_rule(hours, rels, base, th, how)
            s = summ(df)
            bb = allmb > th
            rb.append({"group": lab, "q": q, "threshold_mb": th, "how": "半分" if how == "half" else "線で頭打ち",
                       "n_share_pct": float(bb.mean() * 100),
                       "mb_removed_share_pct": float(((allmb[bb] - ((allmb[bb] + 1) // 2 if how == "half" else th)).sum()) / allmb.sum() * 100),
                       "max_down_pct": s["max_down_pct_avg_ratio"], "mean_down_pct": s["mean_down_pct_avg_ratio"],
                       "max_after_mean": s["max_after_mean"], "mean_after_mean": s["mean_after_mean"],
                       "ratio_max_to_mean_down": s["ratio_max_to_mean_down"]})
    rb = pd.DataFrame(rb)
    rb.to_csv(RES / "robust_threshold_rule.csv", index=False)
    out["robust"] = rb.to_dict(orient="records")
    main_df[["hour", "max_down_pct", "mean_down_pct"]].to_csv(RES / "hourly_down_pct.csv", index=False)
    json.dump(out, open(RES / "a1759_main.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 図1：最大と平均の下がり方
    s = out["main"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    v = [s["max_down_pct_avg_ratio"], s["mean_down_pct_avg_ratio"]]
    bars = ax.bar([0, 1], v, 0.55, color=[BLUE, GRAY])
    for b, x in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, x + 0.2, f"−{x:.2f}%", ha="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["使用量の最大", "使用量の平均"])
    ax.set_ylabel("下がった割合（%、200時間の平均）"); ax.set_ylim(0, max(v) * 1.25)
    ax.set_title(f"量が{thr}MBを超える処理（{out['threshold']['big_share_pct']:.2f}%）の量を半分にすると")
    save(fig, "a1759_down_pct.png", SRC)

    # 図2：1時間ごとの最大の下がり方の広がり
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(0, np.ceil(main_df["max_down_pct"].max() / 2) * 2 + 2, 2)
    ax.hist(main_df["max_down_pct"], bins=bins, color=BLUE, edgecolor="white", label="最大の下がり方")
    ax.axvline(s["mean_down_pct_avg_ratio"], color=ORANGE, lw=2, label=f"平均の下がり方（200時間の平均 {s['mean_down_pct_avg_ratio']:.2f}%）")
    ax.set_xlabel("1時間ごとの最大の下がり方（%）"); ax.set_ylabel("時間の数")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("最大の下がり方は時間ごとに大きく違った（200時間）")
    save(fig, "a1759_hourly_max_down.png", SRC)

    # 図3：線の高さを変えた確かめ（半分にする）
    r2 = rb[rb["how"] == "半分"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xs = np.arange(len(r2))
    ax.bar(xs - 0.2, r2["max_down_pct"], 0.38, color=BLUE, label="最大")
    ax.bar(xs + 0.2, r2["mean_down_pct"], 0.38, color=GRAY, label="平均")
    for i, (a, b) in enumerate(zip(r2["max_down_pct"], r2["mean_down_pct"])):
        ax.text(i - 0.2, a + 0.3, f"{a:.2f}%", ha="center", fontsize=9)
        ax.text(i + 0.2, b + 0.3, f"{b:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{g}\n（{th}MB超）" for g, th in zip(r2["group"], r2["threshold_mb"])])
    ax.set_ylabel("下がった割合（%、200時間の平均）"); ax.set_ylim(0, r2["max_down_pct"].max() * 1.2)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("半分にする処理の範囲を変えた確かめ")
    save(fig, "a1759_robust_threshold.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
