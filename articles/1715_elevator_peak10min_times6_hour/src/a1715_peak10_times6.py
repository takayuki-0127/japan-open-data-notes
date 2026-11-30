"""A1715 いちばん混む10分の人数を6倍して1時間の人数を見込むと、山のない朝と山のある朝で、それぞれどれだけ多く見込むのか"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, check_field, run_morning, gen_morning_day, gen_peak_day, first_ge, save, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS, HOUR, TOP, N_MORNING)

SCENE_SEED = 1715
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場 seed 1713、作り直しは seed 1715）"
LENS = [5, 10, 15, 20, 30]   # 区切りの長さ（分）


def grid_max(t, minutes):
    w = minutes * 600
    return int(np.bincount(t // w, minlength=HOUR // w)[:HOUR // w].max())


def slide_max(t, minutes):
    """窓を0.1秒ずつずらす（始まりは 8:00〜9:00−窓の長さ、窓は [s, s+長さ)）"""
    w = minutes * 600
    s = np.arange(0, HOUR - w + 1)
    return int((np.searchsorted(t, s + w, "left") - np.searchsorted(t, s, "left")).max())


def day_table(days, kind):
    rows = []
    for k, (t, _) in enumerate(days, 1):
        row = {"kind": kind, "day": k, "total": len(t)}
        row.update({f"slots10_{i}": int(c) for i, c in enumerate(np.bincount(t // 6000, minlength=6)[:6])})
        for m in LENS:
            row[f"grid{m}"] = grid_max(t, m)
        row["slide10"] = slide_max(t, 10)
        rows.append(row)
    return pd.DataFrame(rows)


def over(df, col, minutes):
    est = df[col] * (60 // minutes)
    return est, (est / df["total"] - 1) * 100


def summarize(df):
    o = {}
    for m in LENS:
        est, pct = over(df, f"grid{m}", m)
        o[f"grid{m}"] = {"max_people_mean": float(df[f"grid{m}"].mean()), "estimate_mean": float(est.mean()),
                         "over_pct_mean": float(pct.mean()), "over_pct_min": float(pct.min()), "over_pct_max": float(pct.max())}
    est, pct = over(df, "slide10", 10)
    o["slide10"] = {"max_people_mean": float(df["slide10"].mean()), "estimate_mean": float(est.mean()),
                    "over_pct_mean": float(pct.mean()), "over_pct_min": float(pct.min()), "over_pct_max": float(pct.max())}
    return o


def main():
    field = make_field()
    out = {"field_check": check_field(field)}
    dm = day_table(field["morning"], "no_peak"); dp = day_table(field["peak"], "peak")
    pd.concat([dm, dp]).to_csv(DATA / "field_day_counts.csv", index=False)
    out["field_no_peak"] = summarize(dm); out["field_peak"] = summarize(dp)
    out["field_no_peak"]["busiest_slot_counts"] = {f"8:{10*i:02d}": int((dm[[f"slots10_{j}" for j in range(6)]].values.argmax(1) == i).sum()) for i in range(6)}
    out["field_peak"]["busiest_slot_counts"] = {f"8:{10*i:02d}": int((dp[[f"slots10_{j}" for j in range(6)]].values.argmax(1) == i).sum()) for i in range(6)}
    out["field_no_peak"]["slot10_mean_people"] = float(N_MORNING / 6)
    out["field_no_peak"]["slot10_sd_all"] = float(dm[[f"slots10_{j}" for j in range(6)]].values.std())
    out["field_peak"]["slot_840_people_mean"] = float(dp["slots10_4"].mean())
    out["field_peak"]["outside_slot_mean_people"] = float(dp[[f"slots10_{j}" for j in range(4)] + ["slots10_5"]].values.mean())
    # 参考：同じ場の朝で、待ち（共通の場の確かめの値と同じもの）
    out["field_wait_no_peak"] = float(run_morning(field["morning"])["wait"].mean())
    # 作り直した200組（場面の種1715。組ごとに山のない朝30日→山のある朝30日の順に引く）
    rng = np.random.default_rng(SCENE_SEED)
    rows = []
    allm, allp = [], []
    for s in range(1, 201):
        m = day_table([gen_morning_day(rng) for _ in range(DAYS)], "no_peak")
        p = day_table([gen_peak_day(rng) for _ in range(DAYS)], "peak")
        allm.append(m.assign(set=s)); allp.append(p.assign(set=s))
        rows.append((s, over(m, "grid10", 10)[1].mean(), over(m, "slide10", 10)[1].mean(),
                     over(p, "grid10", 10)[1].mean(), over(p, "slide10", 10)[1].mean()))
    sdf = pd.DataFrame(rows, columns=["set", "no_peak_grid10_over_pct", "no_peak_slide10_over_pct", "peak_grid10_over_pct", "peak_slide10_over_pct"])
    sdf.to_csv(RES / "sets200.csv", index=False)
    out["sets200"] = {c: {"mean": float(sdf[c].mean()), "min": float(sdf[c].min()), "max": float(sdf[c].max()),
                          "q05": first_ge(sdf[c], 0.05), "q95": first_ge(sdf[c], 0.95)} for c in sdf.columns[1:]}
    am = pd.concat(allm); ap = pd.concat(allp)
    pm = over(am, "grid10", 10)[1]; pp = over(ap, "grid10", 10)[1]
    out["days6000"] = {"no_peak": {"over_pct_mean": float(pm.mean()), "over_pct_min": float(pm.min()), "over_pct_max": float(pm.max()),
                                   "q10": first_ge(pm, 0.1), "q50": first_ge(pm, 0.5), "q90": first_ge(pm, 0.9),
                                   "share_ge5_pct": float((pm >= 5).mean() * 100), "share_ge10_pct": float((pm >= 10).mean() * 100),
                                   "share_ge20_pct": float((pm >= 20).mean() * 100)},
                       "peak": {"over_pct_mean": float(pp.mean()), "over_pct_min": float(pp.min()), "over_pct_max": float(pp.max()),
                                "share_eq125_pct": float((ap["grid10"] == 330).mean() * 100),
                                "share_gt330_pct": float((ap["grid10"] > 330).mean() * 100)}}
    # 頑健性：1時間の人数を変える（各階40・60・100・160人、場面の生成器で200組のあとに6,000日ずつ）
    rob = {}
    for per in (40, 60, 100, 160):
        n = per * (TOP - 1)
        cnt = []
        for _ in range(6000):
            t, _ = gen_morning_day(rng, n)
            cnt.append(grid_max(t, 10))
        cnt = np.array(cnt)
        rob[str(per)] = {"people": n, "over_pct_mean": float((cnt * 6 / n - 1).mean() * 100), "over_pct_max": float((cnt * 6 / n - 1).max() * 100)}
    rob["80"] = {"people": N_MORNING, "over_pct_mean": float(pm.mean()), "over_pct_max": float(pm.max()), "note": "200組の6,000日"}
    out["robust_people"] = rob
    with open(RES / "a1715_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：場の2つの朝の見込みと本当の880人
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    labs = ["山のない朝\n6つの10分", "山のない朝\n0.1秒ずつずらす", "山のある朝\n6つの10分", "山のある朝\n0.1秒ずつずらす"]
    vals = [out["field_no_peak"]["grid10"]["estimate_mean"], out["field_no_peak"]["slide10"]["estimate_mean"],
            out["field_peak"]["grid10"]["estimate_mean"], out["field_peak"]["slide10"]["estimate_mean"]]
    pcts = [out["field_no_peak"]["grid10"]["over_pct_mean"], out["field_no_peak"]["slide10"]["over_pct_mean"],
            out["field_peak"]["grid10"]["over_pct_mean"], out["field_peak"]["slide10"]["over_pct_mean"]]
    ax.bar(range(4), vals, color=[BLUE, LIGHT, ORANGE, "#f4b393"])
    ax.axhline(N_MORNING, color=INK, lw=1.2, ls="--", label="本当の1時間の人数 880人"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    for i, (v, p) in enumerate(zip(vals, pcts)):
        ax.text(i, v + 25, f"{v:.1f}人\n（+{p:.2f}%）", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9); ax.set_ylim(0, 2300)
    ax.set_ylabel("いちばん混む10分×6（人、30日の平均）")
    ax.set_title("いちばん混む10分を6倍した1時間の見込み（場の30日ずつ）", fontsize=12)
    save(fig, "a1715_estimate_field.png", SRC, y=-0.06)
    # 図2：山のない朝の1日ごとの見込みの外れ（200組×30日）
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    cnt = am["grid10"].values; vals_c = np.arange(cnt.min(), cnt.max() + 1)
    ax.bar((vals_c * 6 / N_MORNING - 1) * 100, [(cnt == c).sum() for c in vals_c], width=6 / N_MORNING * 100 * 0.85, color=LIGHT)
    ax.axvline(pm.mean(), color=BLUE, lw=2)
    ax.text(pm.mean() + 0.3, ax.get_ylim()[1] * 0.9, f"平均 +{pm.mean():.2f}%", color=BLUE, fontsize=9.5)
    ax.set_xlabel("多く見込んだ割合（%）＝いちばん混む10分×6÷880−1"); ax.set_ylabel("日の数"); ax.set_xlim(0, 33)
    ax.set_title("山のない朝（6,000日）でも、どの日も多めに出る", fontsize=12)
    save(fig, "a1715_no_peak_days.png", SRC + "。200組×30日。棒1本＝いちばん混む10分の人数1人分", y=-0.06)
    # 図3：区切りの長さと、1時間の人数
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0)); fig.subplots_adjust(wspace=0.35)
    ax = axes[0]
    for key, col, lab in [("field_no_peak", BLUE, "山のない朝"), ("field_peak", ORANGE, "山のある朝")]:
        v = [out[key][f"grid{m}"]["over_pct_mean"] for m in LENS]
        ax.plot(LENS, v, marker="o", color=col, label=lab)
        for x, y in zip(LENS, v):
            ax.text(x, y + 6, f"{y:.1f}", fontsize=8, color=col, ha="center")
    ax.set_xticks(LENS); ax.set_xlabel("区切りの長さ（分）"); ax.set_ylabel("多く見込んだ割合（%）"); ax.set_ylim(0, 160); ax.set_xlim(2, 33)
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("区切りの長さを変える（場の30日、8:00から区切る）", fontsize=11)
    ax = axes[1]
    pers = ["40", "60", "80", "100", "160"]
    v = [rob[p]["over_pct_mean"] for p in pers]
    ax.bar(range(5), v, color=[LIGHT, LIGHT, BLUE, LIGHT, LIGHT])
    for i, y in enumerate(v):
        ax.text(i, y + 0.3, f"{y:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{rob[p]['people']:,}人" for p in pers], fontsize=8.5)
    ax.set_ylabel("多く見込んだ割合（%）"); ax.set_ylim(0, 20)
    ax.set_title("山のない朝で1時間の人数を変える\n（10分×6、6,000日ずつの平均）", fontsize=11)
    save(fig, "a1715_robust_len_people.png", SRC, y=-0.06)


if __name__ == "__main__":
    main()
