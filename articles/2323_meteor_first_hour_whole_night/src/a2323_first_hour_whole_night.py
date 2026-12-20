"""2323 始めの20時から1時間の数で、翌4時までの一晩の合計を見込むと、何倍外れるのか？（流れ星の数）

共通の場（場の種2313）の1,000組をそのまま使う。夜ごとの LM・雲そのまま。
観察会の記録（10人の誰か1人でも見た群れの星）の20時台の数×8 を一晩の見込みとし、
何倍外れるか＝一晩の合計÷見込み（1,000組×10夜の合計どうしの比）。20時台が0個の夜の割合も出す。
確かめのうち「山を23:00 にする」は、流れる数そのものが変わるので、記事の種2323で引き直す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, draw_night, seen_matrix, field_check, q_inv, FIELD_EXPECTED, PEAK_PER_NIGHT,
                    LM_PER_NIGHT, CLOUD_PER_NIGHT, NIGHTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT,
                    hours_from_midnight, sin_alt, MINUTES, WIDTH_H, R_POP, M_FAINT, LM_REF, SPORADIC_PER_H)

NO = 2323
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。流れ星の数・見える条件は架空の値"
P, L, C = PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT
RUNS = 1000
TM = hours_from_midnight(np.arange(MINUTES) + 0.5)
HOURS = ["20時台", "21時台", "22時台", "23時台", "0時台", "1時台", "2時台", "3時台"]


def shape(peak_h=1.0):
    """分ごとの、本当の数×sin h の形（山の高さ1）"""
    return np.exp(-((TM - peak_h) ** 2) / (2 * WIDTH_H ** 2)) * sin_alt(TM)


def formula_ratio(start_hour=0, peak_h=1.0):
    """式：一晩の見込みの合計÷(8×始めの1時間の見込み)。山の高さ・LM・雲は割り算で消える"""
    e = shape(peak_h)
    return float(e.sum() / (8 * e[60 * start_hour:60 * start_hour + 60].sum()))


def hourly(nt, mask):
    return np.bincount((nt["minute"][mask] // 60).astype(int), minlength=8)[:8]


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def evaluate(H, start_hour=0):
    """H：組×夜×8時間。start_hour の1時間×8 で一晩を見込む"""
    tot = H.sum(2).astype(float)
    est = 8.0 * H[:, :, start_hour]
    pos = est > 0
    return {
        "ratio_of_sums": float(tot.sum() / est.sum()),
        "first_hour_mean": float(H[:, :, start_hour].mean()), "night_total_mean": float(tot.mean()),
        "first_hour_zero_share_pct": float(100 * np.mean(~pos)),
        "per_night_ratio_nonzero": summ(tot[pos] / est[pos]),
        "est_over_total": summ(est[tot > 0] / tot[tot > 0]),
        "by_night_ratio_of_sums": [float(tot[:, k].sum() / est[:, k].sum()) for k in range(H.shape[1])],
        "by_night_zero_share_pct": [float(100 * np.mean(est[:, k] == 0)) for k in range(H.shape[1])],
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    HU = np.zeros((RUNS, NIGHTS, 8), np.int32)
    H1 = np.zeros((RUNS, NIGHTS, 8), np.int32)
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            v, sn = seen_matrix(nt, L[k], C[k])
            sh = nt["shower"]
            HU[r, k] = hourly(nt, sn.any(1) & sh)
            H1[r, k] = hourly(nt, sn[:, 0] & sh)
    print("field pass", round(time.time() - t0, 1))

    # 確かめ：山を23:00（t＝−1）にする。記事の種2323で引き直す（組→夜の順）
    rng = np.random.default_rng(NO)
    k7 = R_POP ** (M_FAINT - LM_REF)
    lam_b = np.full(MINUTES, SPORADIC_PER_H * k7 / 60.0)
    HP = np.zeros((RUNS, NIGHTS, 8), np.int32)
    for r in range(RUNS):
        for k in range(NIGHTS):
            lam_s = P[k] * shape(-1.0) * k7 / 60.0
            nt = draw_night(rng, P[k], lam=(lam_s, lam_b))
            v, sn = seen_matrix(nt, L[k], C[k])
            HP[r, k] = hourly(nt, sn.any(1) & nt["shower"])
    print("peak23 pass", round(time.time() - t0, 1))

    main_ev = evaluate(HU, 0)
    e = shape(1.0)
    out["main"] = {
        "count": "観察会の記録", "start": "20時台", **main_ev,
        "formula_ratio": formula_ratio(0),
        "formula_first_hour_sky_peak60": float(60 * e[:60].sum() / 60), "formula_night_sky_peak60": float(60 * e.sum() / 60),
        "hourly_mean_all_nights": [float(v) for v in HU.mean((0, 1))],
        "formula_hourly_share_pct": [float(100 * e[60 * i:60 * i + 60].sum() / e.sum()) for i in range(8)],
        "sim_hourly_share_pct": [float(100 * v / HU.sum()) for v in HU.sum((0, 1))],
    }
    rob = []
    for name, H, sh_, pk in (("観察会の記録・20時台（主）", HU, 0, 1.0), ("観察会の記録・21時台", HU, 1, 1.0),
                             ("観察会の記録・22時台", HU, 2, 1.0), ("1人の記録・20時台", H1, 0, 1.0),
                             ("山を23:00・観察会の記録・20時台", HP, 0, -1.0)):
        ev = evaluate(H, sh_)
        rob.append({"variant": name, "ratio_of_sums": ev["ratio_of_sums"], "formula_ratio": formula_ratio(sh_, pk),
                    "first_hour_mean": ev["first_hour_mean"], "night_total_mean": ev["night_total_mean"],
                    "first_hour_zero_share_pct": ev["first_hour_zero_share_pct"],
                    "per_night_ratio_nonzero_q10": ev["per_night_ratio_nonzero"]["q10"],
                    "per_night_ratio_nonzero_q50": ev["per_night_ratio_nonzero"]["q50"],
                    "per_night_ratio_nonzero_q90": ev["per_night_ratio_nonzero"]["q90"]})
    out["robust"] = rob
    out["robust_one_detail"] = evaluate(H1, 0)
    out["robust_peak23_detail"] = evaluate(HP, 0)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "by_night.csv", "w", encoding="utf-8") as f:
        f.write("night,peak,lm,cloud,first_hour_mean,night_total_mean,ratio_of_sums,first_hour_zero_share_pct\n")
        for k in range(NIGHTS):
            f.write(f"{k + 1},{P[k]},{L[k]},{C[k]},{HU[:, k, 0].mean():.6f},{HU[:, k].sum(1).mean():.6f},"
                    f"{main_ev['by_night_ratio_of_sums'][k]:.6f},{main_ev['by_night_zero_share_pct'][k]:.6f}\n")
    with open(DATA / "hourly_counts.csv", "w", encoding="utf-8") as f:
        f.write("run,night," + ",".join(f"h{20 + i if i < 4 else i - 4}" for i in range(8)) + ",total\n")
        for r in range(RUNS):
            for k in range(NIGHTS):
                f.write(f"{r + 1},{k + 1}," + ",".join(str(v) for v in HU[r, k]) + f",{HU[r, k].sum()}\n")
    print("written", round(time.time() - t0, 1))

    # 図1：1時間ごとの数（10夜の平均）と、20時台×8
    hm = np.array(out["main"]["hourly_mean_all_nights"])
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.bar(range(8), hm, color=[ORANGE] + [BLUE] * 7, width=0.65)
    for i, v in enumerate(hm):
        if v > 5:
            ax.text(i, v - 0.4, f"{v:.2f}", ha="center", va="top", fontsize=9, color="white")
        else:
            ax.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(hm.sum() / 8, color=INK, ls="--", lw=1)
    ax.text(-0.4, hm.sum() / 8 + 0.4, f"一晩の合計÷8＝{hm.sum() / 8:.2f}", ha="left", fontsize=9)
    ax.set_xticks(range(8)); ax.set_xticklabels(HOURS, fontsize=9.5)
    ax.set_ylabel("1時間に数えた数（個、10夜×1,000組の平均）", fontsize=9.5)
    ax.set_ylim(0, hm.max() * 1.18)
    ax.set_title(f"20時台（{hm[0]:.2f}個）×8 では一晩の合計（{hm.sum():.2f}個）の{100 * 8 * hm[0] / hm.sum():.1f}%", fontsize=12)
    save(fig, f"a{NO}_hourly.png", SRC + "。観察会の記録（10人の誰か1人でも）、場の種2313の1,000組×10夜")

    # 図2：20時台の数の分布（夜ごとの0個の割合）
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    zs = main_ev["by_night_zero_share_pct"]; zs1 = evaluate(H1, 0)["by_night_zero_share_pct"]
    xx = np.arange(NIGHTS); w = 0.38
    ax.bar(xx - w / 2, zs, w, color=BLUE, label="観察会の記録")
    ax.bar(xx + w / 2, zs1, w, color=GRAY, label="1人の記録")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"夜{k + 1}\n山{P[k]}\n{L[k]:.1f}等\n雲{C[k]:.1f}" for k in range(NIGHTS)], fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("20時台が0個だった割合（%、1,000組）", fontsize=9.5)
    ax.set_title("20時台が0個で、見込みが0になる夜の割合", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_zero_share.png", SRC + "。山は山の高さ（1時間あたり）、等は見える限界の明るさ、雲は空の割合", y=-0.06)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(9, 4.0))
    labs = [r["variant"] for r in rob]
    y = np.arange(len(rob))[::-1]
    sim = [r["ratio_of_sums"] for r in rob]; fm = [r["formula_ratio"] for r in rob]
    ax.barh(y, sim, color=[ORANGE] + [BLUE] * 2 + [GRAY, GREEN], height=0.55, label="シミュレーション（合計どうしの比）")
    ax.scatter(fm, y, marker="|", s=300, color=INK, zorder=3, label="式（作りどおり）")
    for yi, v, f_ in zip(y, sim, fm):
        ax.text(max(v, f_) + 0.3, yi, f"{v:.2f}倍（式{f_:.2f}）", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5)
    ax.set_xlim(0, max(max(sim), max(fm)) * 1.35)
    ax.set_xlabel("一晩の合計÷（始めの1時間×8）", fontsize=9.5)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.set_title("始めの1時間・数え方・山の時刻を変える", fontsize=12)
    save(fig, f"a{NO}_robust.png", SRC + "。山を23:00 にした置き方は記事の種2323で引き直した")
    print("total", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
