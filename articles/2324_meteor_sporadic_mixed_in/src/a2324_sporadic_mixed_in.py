"""2324 群れでない流れ星が1時間に6個まざると、群れの数は何%多く数えるのか？（流れ星の数）

共通の場（場の種2313）の1,000組をそのまま使う。夜ごとの LM・雲そのまま。
観察会の記録（10人の誰か1人でも見た星）で、群れでない星も群れと数えたときの多さ＝群れでない星÷群れの星
（1時間ごとと一晩。1,000組×10夜の合計どうしの比）。
確かめ：群れでない数を3・12個（流れる数そのものが変わるので、記事の種2324で場を引き直す）、
向きで群れでない星の8割を見分けて除く置き方（見分けの乱数は、種2324の別の生成器で、見た群れでない星の順に引く）、1人の記録。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, field_check, FIELD_EXPECTED, PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT,
                    NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT, expected_per_hour,
                    hours_from_midnight, MINUTES, R_POP, LM_REF)

NO = 2324
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。流れ星の数・見える条件は架空の値"
P, L, C = PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT
HOURS = ["20時台", "21時台", "22時台", "23時台", "0時台", "1時台", "2時台", "3時台"]
TM = hours_from_midnight(np.arange(MINUTES) + 0.5)
ID_RATE = 0.8      # 向きで群れでない星を見分けて除く割合（作成者が決めた値）


def hourly(nt, mask):
    return np.bincount((nt["minute"][mask] // 60).astype(int), minlength=8)[:8]


def run_field(seed=2313, sporadic=6.0, ident=False):
    """組×夜の1時間ごとの数を足し上げる。返り値：夜×8時間の（群れ、群れでない）の合計（観察会・1人）"""
    A = np.zeros((NIGHTS, 8, 2), np.int64); O = np.zeros((NIGHTS, 8, 2), np.int64)
    I = np.zeros((NIGHTS, 8), np.int64)
    rid = np.random.default_rng(NO) if ident else None
    for nights in iter_field(seed=seed, sporadic=sporadic):
        for k, nt in enumerate(nights):
            v, sn = seen_matrix(nt, L[k], C[k])
            sh = nt["shower"]; g = sn.any(1)
            A[k, :, 0] += hourly(nt, g & sh); A[k, :, 1] += hourly(nt, g & ~sh)
            O[k, :, 0] += hourly(nt, sn[:, 0] & sh); O[k, :, 1] += hourly(nt, sn[:, 0] & ~sh)
            if ident:
                m = g & ~sh
                keep = rid.random(int(m.sum())) >= ID_RATE    # 見分けられずにまざる群れでない星
                idx = np.flatnonzero(m)[keep]
                I[k] += np.bincount((nt["minute"][idx] // 60).astype(int), minlength=8)[:8]
    return A, O, I


def over(a):
    """a：…×2（群れ、群れでない）→ 多く数える割合（%）"""
    return 100.0 * a[..., 1] / a[..., 0]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    A, O, I = run_field(ident=True)
    print("main pass", round(time.time() - t0, 1))
    e = expected_per_hour(TM, 60.0) / 60.0          # 山60・6.5等・空全体・雲なしの分ごとの見込み
    e_h = np.array([e[60 * i:60 * i + 60].sum() for i in range(8)])
    S60 = float(e.sum())
    w = np.array([R_POP ** (L[k] - LM_REF) * (1 - C[k]) for k in range(NIGHTS)])
    pk = np.array(P, float)
    hourly_sim = over(A.sum(0)); night_sim = float(over(A.sum((0, 1))))
    out["main"] = {
        "count": "観察会の記録",
        "night_over_pct": night_sim,
        "hourly_over_pct": [float(v) for v in hourly_sim],
        "formula_night_over_pct": float(100 * 48 / (S60 * pk.mean() / 60)),
        "formula_hourly_over_pct_peak60": [float(100 * 6 / v) for v in e_h],
        "formula_night_over_pct_weighted": float(100 * 48 * w.sum() / (S60 / 60 * (w * pk).sum())),
        "formula_hourly_over_pct_weighted": [float(100 * 6 * w.sum() / (v / 60 * (w * pk).sum())) for v in e_h],
        "formula_night_sky_peak60": S60,
        "mean_per_night_shower": float(A[..., 0].sum() / (1000 * NIGHTS)),
        "mean_per_night_sporadic": float(A[..., 1].sum() / (1000 * NIGHTS)),
        "hourly_mean_shower": [float(v) for v in A[..., 0].sum(0) / (1000 * NIGHTS)],
        "hourly_mean_sporadic": [float(v) for v in A[..., 1].sum(0) / (1000 * NIGHTS)],
        "by_night": [{"night": k + 1, "peak": P[k], "lm": L[k], "cloud": C[k],
                      "over_pct": float(over(A[k].sum(0))), "formula_over_pct": float(100 * 48 / (S60 * P[k] / 60)),
                      "mean_shower": float(A[k, :, 0].sum() / 1000), "mean_sporadic": float(A[k, :, 1].sum() / 1000)}
                     for k in range(NIGHTS)],
        "weights_note": "weighted＝夜ごとに 2.5^(LM−6.5)×(1−雲の割合) の重みを付けた式（参考）",
    }
    rob = [{"variant": "群れでない6個（主）", "night_over_pct": night_sim, "formula_night_over_pct": out["main"]["formula_night_over_pct"],
            "h20_over_pct": float(hourly_sim[0]), "h01_over_pct": float(hourly_sim[5])}]
    for sp in (3.0, 12.0):
        A2, _, _ = run_field(seed=NO, sporadic=sp)
        h2 = over(A2.sum(0))
        rob.append({"variant": f"群れでない{int(sp)}個（種2324で引き直し）", "night_over_pct": float(over(A2.sum((0, 1)))),
                    "formula_night_over_pct": float(100 * 8 * sp / (S60 * pk.mean() / 60)),
                    "h20_over_pct": float(h2[0]), "h01_over_pct": float(h2[5])})
        print("sporadic", sp, round(time.time() - t0, 1))
    hi = 100.0 * I.sum(0) / A[..., 0].sum(0)
    rob.append({"variant": "群れでない星の8割を見分けて除く", "night_over_pct": float(100 * I.sum() / A[..., 0].sum()),
                "formula_night_over_pct": float((1 - ID_RATE) * out["main"]["formula_night_over_pct"]),
                "h20_over_pct": float(hi[0]), "h01_over_pct": float(hi[5])})
    ho = over(O.sum(0))
    rob.append({"variant": "1人の記録", "night_over_pct": float(over(O.sum((0, 1)))),
                "formula_night_over_pct": out["main"]["formula_night_over_pct"],
                "h20_over_pct": float(ho[0]), "h01_over_pct": float(ho[5])})
    out["robust"] = rob
    out["robust_one_hourly_over_pct"] = [float(v) for v in ho]
    out["robust_ident_hourly_over_pct"] = [float(v) for v in hi]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "hourly.csv", "w", encoding="utf-8") as f:
        f.write("hour,mean_shower,mean_sporadic,over_pct,formula_over_pct_peak60,formula_over_pct_weighted,one_over_pct\n")
        m = out["main"]
        for i in range(8):
            f.write(f"{HOURS[i]},{m['hourly_mean_shower'][i]:.6f},{m['hourly_mean_sporadic'][i]:.6f},{m['hourly_over_pct'][i]:.6f},"
                    f"{m['formula_hourly_over_pct_peak60'][i]:.6f},{m['formula_hourly_over_pct_weighted'][i]:.6f},{ho[i]:.6f}\n")
    with open(DATA / "night_hour_totals.csv", "w", encoding="utf-8") as f:
        f.write("night,hour,shower_union,sporadic_union,shower_one,sporadic_one\n")
        for k in range(NIGHTS):
            for i in range(8):
                f.write(f"{k + 1},{HOURS[i]},{A[k, i, 0]},{A[k, i, 1]},{O[k, i, 0]},{O[k, i, 1]}\n")

    m = out["main"]
    # 図1：1時間ごとの多さ
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.bar(range(8), m["hourly_over_pct"], color=BLUE, width=0.6, label="シミュレーション（1,000組×10夜の合計どうし）")
    ax.scatter(range(8), m["formula_hourly_over_pct_peak60"], marker="_", s=300, color=INK, zorder=3,
               label="式：6÷（山60の本当の数×sin h）")
    for i, v in enumerate(m["hourly_over_pct"]):
        ax.text(i, max(v, m["formula_hourly_over_pct_peak60"][i]) + 6, f"+{v:.1f}%", ha="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)
    ax.axhline(night_sim, color=ORANGE, ls="--", lw=1, label=f"一晩（+{night_sim:.2f}%）")
    ax.set_xticks(range(8)); ax.set_xticklabels(HOURS, fontsize=9.5)
    ax.set_ylabel("群れの数より多く数える割合（%）", fontsize=9.5)
    ax.set_ylim(0, max(m["formula_hourly_over_pct_peak60"]) * 1.15)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("群れでない星（1時間6個）がまざると、何%多く数えるか", fontsize=12)
    save(fig, f"a{NO}_hourly_over.png", SRC + "。観察会の記録（10人の誰か1人でも）、場の種2313の1,000組")

    # 図2：1時間ごとの数の内わけ
    fig, ax = plt.subplots(figsize=(9, 4.3))
    hs, hb = np.array(m["hourly_mean_shower"]), np.array(m["hourly_mean_sporadic"])
    ax.bar(range(8), hs, color=BLUE, width=0.6, label="群れの星")
    ax.bar(range(8), hb, bottom=hs, color=GRAY, width=0.6, label="群れでない星")
    for i in range(8):
        ax.text(i, hs[i] + hb[i] + 0.3, f"{hb[i]:.2f}", ha="center", fontsize=8.5, color=GRAY)
    ax.set_xticks(range(8)); ax.set_xticklabels(HOURS, fontsize=9.5)
    ax.set_ylabel("1時間に数えた数（個、10夜×1,000組の平均）", fontsize=9.5)
    ax.set_ylim(0, (hs + hb).max() * 1.15)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("群れでない星の数はどの時間もほぼ同じ（棒の上の数字）", fontsize=12)
    save(fig, f"a{NO}_hourly_counts.png", SRC + "。観察会の記録")

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(9, 4.0))
    labs = [r["variant"] for r in rob]
    y = np.arange(len(rob))[::-1]
    sim = [r["night_over_pct"] for r in rob]; fm = [r["formula_night_over_pct"] for r in rob]
    ax.barh(y, sim, color=[ORANGE, BLUE, BLUE, GREEN, GRAY], height=0.55, label="シミュレーション（一晩）")
    ax.scatter(fm, y, marker="|", s=300, color=INK, zorder=3, label="式")
    for yi, v, f_ in zip(y, sim, fm):
        ax.text(max(v, f_) + 1.5, yi, f"+{v:.2f}%（式{f_:.2f}%）", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5)
    ax.set_xlim(0, max(max(sim), max(fm)) * 1.45)
    ax.set_xlabel("一晩で群れの数より多く数える割合（%）", fontsize=9.5)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title("群れでない数・見分け・数え方を変える", fontsize=12)
    save(fig, f"a{NO}_robust.png", SRC + "。3個・12個は記事の種2324で場を引き直した")
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
