"""2313 出てくる方向の高さが30度のとき、真上にあれば1時間に60個の流れ星は、何個見えるのか？（流れ星の数）

企画127の共通の場の作り（common.py の draw_night・seen_matrix）を使い、1時間だけ・本当の数60で一定・
出てくる方向の高さ一定・見える限界の明るさ6.5等・雲なしの置き方を、記事の種2313で2,000回引く。
数える量：空全体の見える数（主）と1人の記録（0番目の人、方位0度・高さ50度を向く。従）。
高さは 30度（主）と 15・45・60・90度（確かめ）。どの高さも種2313から引き直す（同じ乱数の並びを当てる）。
1人の向く高さ（30・50・70・90度）も、高さ30度の2,000回で確かめる。
共通の場の確かめの値（場の種2313、1,000組）も流して照らし合わせる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, draw_night, seen_matrix, field_check, coverage_one, sin_alt, q_inv, FIELD_EXPECTED, R_POP, M_FAINT,
                    LM_REF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED = 2313
REPS = 2000
TRUE_PER_H = 60.0
ALTS = (15, 30, 45, 60, 90)
OBS_ALTS = (30, 50, 70, 90)
SRC = "出典：作成者が置いた架空のデータ（記事2313、乱数 seed 2313）"


def L(x, nd):
    """図の数字：四捨五入（round half up）で丸めて書く"""
    return f"{round_half_up(x, nd):.{nd}f}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def run_alt(h):
    """高さ h 度で一定の1時間を2,000回。空全体の見える数と、向く高さごとの1人の記録"""
    rng = np.random.default_rng(SEED)
    lam = (np.full(60, TRUE_PER_H * np.sin(np.radians(h)) * R_POP ** (M_FAINT - LM_REF) / 60.0), np.zeros(60))
    sky, one = [], {a: [] for a in OBS_ALTS}
    for _ in range(REPS):
        nt = draw_night(rng, TRUE_PER_H, lam=lam)
        for a in OBS_ALTS:
            v, sn = seen_matrix(nt, LM_REF, 0.0, obs_idx=[0], obs_alt=a)
            one[a].append(int(sn[:, 0].sum()))
        sky.append(int(v.sum()))
    return np.array(sky), {a: np.array(x) for a, x in one.items()}


def main():
    t0 = time.time()
    raw = {}
    got = field_check(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    cov = {a: coverage_one(a) for a in OBS_ALTS}
    rows, keep = [], {}
    for h in ALTS:
        sky, one = run_alt(h)
        keep[h] = (sky, one)
        f = TRUE_PER_H * np.sin(np.radians(h))
        rows.append({"alt_deg": h, "formula_sin": f, "misread_linear": TRUE_PER_H * h / 90.0,
                     "sky_mean": float(sky.mean()), "sky_q10": float(q_inv(sky, 0.1)), "sky_q90": float(q_inv(sky, 0.9)),
                     "sky_sd": float(sky.std()), "sky_minus_formula": float(sky.mean() - f),
                     "one_mean": float(one[50].mean()), "one_q10": float(q_inv(one[50], 0.1)),
                     "one_q90": float(q_inv(one[50], 0.9)), "one_formula": f * cov[50],
                     "one_over_sky": float(one[50].sum() / sky.sum())})
        print("alt", h, round(time.time() - t0, 1))
    sky30, one30 = keep[30]
    f30 = TRUE_PER_H * np.sin(np.radians(30))
    # 共通の場で高さが30度になる時刻（参考）：sin h＝0.5 を 1秒刻みで探す
    tt = np.arange(-4 * 3600, 4 * 3600 + 1) / 3600.0
    t30 = float(tt[np.argmax(sin_alt(tt) >= 0.5)])
    out["main"] = {
        "reps": REPS, "true_per_hour": TRUE_PER_H, "alt_deg": 30, "lm": LM_REF, "cloud": 0.0,
        "sky": summ(sky30), "one": summ(one30[50]),
        "formula_sky": f30, "misread_linear": TRUE_PER_H * 30 / 90.0,
        "sky_over_true": float(sky30.mean() / TRUE_PER_H), "sky_over_misread": float(sky30.mean() / (TRUE_PER_H * 30 / 90.0)),
        "one_over_sky": float(one30[50].sum() / sky30.sum()), "coverage_one_formula": cov[50],
        "formula_one": f30 * cov[50], "one_over_true": float(one30[50].mean() / TRUE_PER_H),
        "sky_share_le_misread_pct": float(100 * np.mean(sky30 <= TRUE_PER_H * 30 / 90.0)),
        "field_time_alt30_h_from_midnight": t30,
    }
    out["by_alt"] = rows
    out["by_obs_alt_at_alt30"] = [{"obs_alt_deg": a, "one_mean": float(one30[a].mean()), "one_over_sky": float(one30[a].sum() / sky30.sum()),
                                   "coverage_one_formula": cov[a], "formula_one": f30 * cov[a]} for a in OBS_ALTS]

    with open(RES / "a2313_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_alt.csv", rows)
    wcsv(RES / "by_obs_alt.csv", out["by_obs_alt_at_alt30"])
    with open(DATA / "hours_alt30.csv", "w", encoding="utf-8") as f:
        f.write("rep,sky_visible,one_observer\n")
        for i in range(REPS):
            f.write(f"{i + 1},{sky30[i]},{one30[50][i]}\n")

    # ---- 図1：高さと見える数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    hh = np.linspace(0, 90, 181)
    ax.plot(hh, TRUE_PER_H * np.sin(np.radians(hh)), color=INK, lw=1.4, label="式：60×sin（高さ）")
    ax.plot(hh, TRUE_PER_H * hh / 90, color=GRAY, lw=1.2, ls="--", label="読み違い：60×高さ÷90")
    xs = [r["alt_deg"] for r in rows]
    ax.plot(xs, [r["sky_mean"] for r in rows], "o", color=BLUE, ms=7, label="空全体の見える数（2,000回の平均）")
    ax.plot(xs, [r["one_mean"] for r in rows], "s", color=ORANGE, ms=6, label="1人の記録（2,000回の平均）")
    for r in rows:
        ax.text(r["alt_deg"] + 1.5, r["sky_mean"] - 4.5, f"{L(r['sky_mean'], 2)}", fontsize=8.5, color=BLUE)
    ax.set_xlim(0, 95); ax.set_ylim(0, 68); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("出てくる方向の高さ（度）"); ax.set_ylabel("1時間に見える数")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("真上なら1時間60個の群れ：高さ30度では半分の約30個")
    save(fig, "a2313_count_by_altitude.png", SRC + "。見える限界6.5等・雲なし・1時間")

    # ---- 図2：高さ30度の1時間ごとの数の散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(-0.5, max(sky30.max(), 55) + 1.5, 1)
    ax.hist(one30[50], bins=bins, color=ORANGE, alpha=0.85, label="1人の記録")
    ax.hist(sky30, bins=bins, color=BLUE, alpha=0.75, label="空全体の見える数")
    ax.axvline(f30, color=INK, lw=1.2); ax.text(f30 + 0.5, ax.get_ylim()[1] * 0.92, "式 30", fontsize=9)
    ax.axvline(20, color=GRAY, lw=1.2, ls="--"); ax.text(20.5, ax.get_ylim()[1] * 0.82, "読み違い 20", fontsize=9, color=GRAY)
    ax.set_xlim(0, None); ax.set_xlabel("1時間に見えた数（高さ30度・本当の数60）"); ax.set_ylabel("回の数（2,000回のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("同じ置き方でも1時間の数は振れる")
    save(fig, "a2313_hist_alt30.png", SRC)

    # ---- 図3：1人の向く高さ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bo = out["by_obs_alt_at_alt30"]
    x = np.arange(len(bo))
    v = [b["one_mean"] for b in bo]
    ax.bar(x, v, color=[LIGHT, ORANGE, LIGHT, LIGHT], width=0.55, label="1人の記録（2,000回の平均）")
    ax.plot(x, [b["formula_one"] for b in bo], "o", color=INK, ms=5, label="式：30×1人が見つける割合")
    for xi, vv in zip(x, v):
        ax.text(xi, vv + 0.3, f"{L(vv, 2)}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{b['obs_alt_deg']}度" for b in bo])
    ax.set_xlabel("1人が向く高さ（出てくる方向の高さは30度）"); ax.set_ylabel("1時間に1人が数えた数")
    ax.set_ylim(0, max(v) * 1.3); ax.legend(frameon=False, fontsize=9)
    ax.set_title("1人が数えるのは、空全体の見える数の3割前後")
    save(fig, "a2313_one_observer_alt.png", SRC + "。向く方位は0度、見える限界6.5等・雲なし")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
