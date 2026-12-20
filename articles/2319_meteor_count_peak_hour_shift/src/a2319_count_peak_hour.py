"""2319 1時間に数えた数がいちばん多かった時刻は、群れがいちばん活発な時刻と何時間ずれるのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組×10夜）をそのまま使う。夜ごとの見える限界の明るさ・雲もそのまま。群れの星だけを数える。
観察会の記録（10人の誰か1人でも）を1時間ごと（20時台〜3時台）に数え、夜ごとにいちばん多い時間（同数は早い方）を出す。
ずれ＝その時間の中ほど−群れの山の時刻（1:00）。比べる式：本当の数×sin h の山の時刻。
確かめ：1人の記録（場をそのまま）。山を23:00・3:00、広がりを1.5・4時間にした置き方は、流れる数そのものが変わるので
記事の種2319で引き直す（置き方ごとに default_rng(2319) から、組→夜の順。draw_night の lam に分ごとの見込みを渡す）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, draw_night, seen_matrix, sin_alt, activity, hours_from_midnight, field_check, q_inv,
                    FIELD_EXPECTED, PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT, NIGHTS, MINUTES, R_POP, M_FAINT, LM_REF,
                    SPORADIC_PER_H, PEAK_H, WIDTH_H, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2319
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の流れ星の観察会"
SRC_FIELD = SRC + "、共通の場（1,000組×10夜、乱数 seed 2313）"
R = 1000
T_FINE = np.linspace(-4, 4, 80001)          # 式の山の時刻を探す刻み（0.0001時間）
TM = hours_from_midnight(np.arange(MINUTES) + 0.5)
VARIANTS = [("base", 1.0, 2.5, "基本（山1:00・広がり2.5時間）"), ("peak23", -1.0, 2.5, "山を23:00"), ("peak03", 3.0, 2.5, "山を3:00"),
            ("w15", 1.0, 1.5, "広がり1.5時間"), ("w40", 1.0, 4.0, "広がり4時間")]


def act(t, peak, center, width):
    return peak * np.exp(-((np.asarray(t, float) - center) ** 2) / (2 * width ** 2))


def formula(center, width):
    """本当の数×sin h の山の時刻と、式の1時間ごとの見込み（山の高さ60・6.5等・空全体・雲なし）でいちばん多い時間"""
    f = act(T_FINE, 60, center, width) * sin_alt(T_FINE)
    t_max = float(T_FINE[np.argmax(f)])
    hourly = (act(TM, 60, center, width) * sin_alt(TM) / 60).reshape(8, 60).sum(1)
    return t_max, hourly


def hourly_max(nt, lm, cloud):
    """観察会の記録（10人の誰か1人でも）と1人の記録（列0）の1時間ごとの数と、いちばん多い時間（同数は早い方）"""
    visible, seen = seen_matrix(nt, lm, cloud)
    sh = nt["shower"]; hr = (nt["minute"] // 60).astype(int)
    hu = np.bincount(hr[seen.any(1) & sh], minlength=8)[:8]
    h1 = np.bincount(hr[seen[:, 0] & sh], minlength=8)[:8]
    return hu, h1


def summarize(idx, center):
    idx = np.asarray(idx)
    shift = idx + 0.5 - 4.0 - center
    share = np.bincount(idx, minlength=8) / len(idx)
    return {"share_by_hour": share.tolist(), "mean_shift_h": float(shift.mean()),
            "q10_shift_h": float(q_inv(shift, 0.1)), "q50_shift_h": float(q_inv(shift, 0.5)), "q90_shift_h": float(q_inv(shift, 0.9)),
            "share_after_peak_hour": float(np.mean(idx + 0.5 - 4.0 > center))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 基本：共通の場 ----
    am_u, am_1, ties_u, ties_1 = [], [], 0, 0
    sum_u = np.zeros(8); sum_1 = np.zeros(8)
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            hu, h1 = hourly_max(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k])
            am_u.append(int(np.argmax(hu))); am_1.append(int(np.argmax(h1)))
            ties_u += int((hu == hu.max()).sum() > 1); ties_1 += int((h1 == h1.max()).sum() > 1)
            sum_u += hu; sum_1 += h1
    print("field", round(time.time() - t0, 1))
    t_max, f_hourly = formula(PEAK_H, WIDTH_H)
    act_hourly = (act(TM, 60, PEAK_H, WIDTH_H) / 60).reshape(8, 60).sum(1)
    base = {"union10": summarize(am_u, PEAK_H), "one": summarize(am_1, PEAK_H),
            "union10_tie_share": ties_u / len(am_u), "one_tie_share": ties_1 / len(am_1),
            "union10_mean_hourly": (sum_u / len(am_u)).tolist(), "one_mean_hourly": (sum_1 / len(am_1)).tolist(),
            "union10_argmax_of_mean_hourly": int(np.argmax(sum_u)),
            "formula_count_peak_t": t_max, "formula_shift_h": t_max - PEAK_H,
            "formula_hourly_expected_peak60": f_hourly.tolist(), "formula_argmax_hour": int(np.argmax(f_hourly)),
            "activity_hourly_peak60": act_hourly.tolist()}
    out["main"] = base

    # ---- 確かめ：山の時刻・広がりを変える（記事の種2319で引き直す） ----
    var = []
    for name, center, width, label in VARIANTS:
        tv, fh = formula(center, width)
        row = {"variant": name, "label": label, "center_t": center, "width_h": width, "formula_count_peak_t": tv,
               "formula_shift_h": tv - center, "formula_argmax_hour": int(np.argmax(fh))}
        if name == "base":
            row.update(sim_mean_shift_h=base["union10"]["mean_shift_h"], sim_share_by_hour=base["union10"]["share_by_hour"],
                       seed="2313（共通の場）")
        else:
            rng = np.random.default_rng(NO)
            lam_b = np.full(MINUTES, SPORADIC_PER_H * R_POP ** (M_FAINT - LM_REF) / 60.0)
            k_r = R_POP ** (M_FAINT - LM_REF)
            idx = []
            for r in range(R):
                for k in range(NIGHTS):
                    lam_s = act(TM, PEAK_PER_NIGHT[k], center, width) * sin_alt(TM) * k_r / 60.0
                    nt = draw_night(rng, PEAK_PER_NIGHT[k], lam=(lam_s, lam_b))
                    hu, _ = hourly_max(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k])
                    idx.append(int(np.argmax(hu)))
            s = summarize(idx, center)
            row.update(sim_mean_shift_h=s["mean_shift_h"], sim_share_by_hour=s["share_by_hour"], seed=str(NO))
            print(name, round(time.time() - t0, 1))
        var.append(row)
    out["variants"] = var

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    hours = [f"{(20 + i) % 24}時台" for i in range(8)]
    rows = [{"hour_index": i, "hour": hours[i], "union10_share": base["union10"]["share_by_hour"][i],
             "one_share": base["one"]["share_by_hour"][i], "union10_mean_count": base["union10_mean_hourly"][i],
             "one_mean_count": base["one_mean_hourly"][i], "formula_expected_sky_peak60": float(f_hourly[i]),
             "activity_peak60": float(act_hourly[i])} for i in range(8)]
    wcsv(RES / "max_hour_share.csv", rows)
    wcsv(RES / "variants.csv", [{k: v for k, v in x.items() if k != "sim_share_by_hour"} for x in var])
    tt = np.round(TM, 6)
    wcsv(DATA / "curve.csv", [{"t_from_midnight_h": float(tt[i]), "activity_peak60": float(act(tt[i], 60, PEAK_H, WIDTH_H)),
                               "activity_x_sin_alt": float(act(tt[i], 60, PEAK_H, WIDTH_H) * sin_alt(tt[i]))} for i in range(MINUTES)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：本当の数と、空に流れる数（本当の数×sin h） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    a = act(T_FINE, 60, PEAK_H, WIDTH_H); b = a * sin_alt(T_FINE)
    ax.plot(T_FINE, a / a.max(), color=GRAY, lw=2, label="本当の数（群れの活発さ）")
    ax.plot(T_FINE, b / b.max(), color=BLUE, lw=2, label="本当の数×sin（出てくる方向の高さ）")
    ax.axvline(PEAK_H, color=GRAY, ls="--", lw=1); ax.axvline(t_max, color=BLUE, ls="--", lw=1)
    hh = int(t_max); mm = int(round((t_max - hh) * 60))
    ax.text(PEAK_H - 0.08, 0.08, "活発さの山 1:00", ha="right", fontsize=9, color=GRAY)
    ax.text(t_max + 0.08, 0.08, f"数の山 {hh}:{mm:02d}\n（+{t_max - PEAK_H:.2f}時間）", ha="left", fontsize=9, color=BLUE)
    ax.set_xticks(range(-4, 5)); ax.set_xticklabels([f"{(24 + h) % 24}:00" for h in range(-4, 5)])
    ax.set_ylim(0, 1.12); ax.set_ylabel("いちばん高い所を1とした大きさ"); ax.set_xlabel("時刻")
    ax.set_title("出てくる方向が夜の間ずっと上がるので、数の山は後ろへずれる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_curves.png", SRC + "。式の値（山の高さで割った形）")

    # ---- 図2：いちばん多かった時間の割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(8); w = 0.38
    vu = np.array(base["union10"]["share_by_hour"]) * 100; v1 = np.array(base["one"]["share_by_hour"]) * 100
    ax.bar(x - w / 2, vu, w, color=BLUE, label="観察会の記録（10人の誰か1人でも）")
    ax.bar(x + w / 2, v1, w, color=ORANGE, label="1人の記録")
    for xi, a1, a2 in zip(x, vu, v1):
        if a1 >= 0.05:
            ax.text(xi - w / 2, a1 + 0.8, f"{a1:.1f}", ha="center", fontsize=7.5)
        if a2 >= 0.05:
            ax.text(xi + w / 2, a2 + 0.8, f"{a2:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(hours)
    ax.axvline(4.5, color=GRAY, ls="--", lw=1); ax.text(4.55, max(vu.max(), v1.max()) * 1.08, "活発さの山 1:00", fontsize=8.5, color=GRAY)
    ax.set_ylim(0, max(vu.max(), v1.max()) * 1.18)
    ax.set_ylabel("その時間がいちばん多かった夜の割合（%）"); ax.set_xlabel("数えた数がいちばん多かった1時間（同数は早い方）")
    ax.set_title("いちばん多い時間は、1時台と2時台に分かれる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_max_hour_share.png", SRC_FIELD + "。10,000夜")

    # ---- 図3：置き方を変えたときの、式のずれと数えたずれ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(len(var)); w = 0.38
    vf = [v["formula_shift_h"] for v in var]; vs = [v["sim_mean_shift_h"] for v in var]
    ax.bar(x - w / 2, vf, w, color=LIGHT, label="式（本当の数×sin h の山）")
    ax.bar(x + w / 2, vs, w, color=BLUE, label="観察会の記録でいちばん多い時間の中ほど（平均）")
    for xi, a1, a2 in zip(x, vf, vs):
        ax.text(xi - w / 2, a1 + 0.04, f"+{a1:.2f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, max(a2, 0) + 0.04, "0.00" if abs(a2) < 0.005 else f"{a2:+.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([v["label"].replace("（", "\n（") for v in var], fontsize=8.5)
    ax.set_ylim(0, max(vf + vs) * 1.25); ax.set_ylabel("群れの山の時刻からのずれ（時間）")
    ax.set_title("山が早いほど、広がりが大きいほど、数の山は大きく後ろへずれる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_variants.png", SRC + "。基本は共通の場（seed 2313）、ほかは記事の種2319で引き直した1,000組×10夜")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
