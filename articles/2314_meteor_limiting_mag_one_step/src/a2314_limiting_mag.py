"""2314 見える限界の明るさが1段下がると、見える数は何割になるのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組＝10,000夜）の流れ星をそのまま使い、全夜の見える限界の明るさを
6.5等と5.5等（1段＝1等下がる）にそろえ、雲なしで、空全体の見える数と1人の記録（0番目の人）を数える。
主な値は 5.5÷6.5 の比（1,000組の合計どうし）。限界を4.5〜7.0等で0.5等ずつ変えた並びも数える。
確かめ：1等明るくなるごとの数の減り方 R を2.0・3.0にした場（記事の種2314で引き直す。比べのため R＝2.5 も同じ種で引く）。
共通の場の確かめの値も流して照らし合わせる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, seen_matrix, detect_prob, field_check, q_inv, expected_per_hour, hours_from_midnight,
                    FIELD_EXPECTED, PEAK_PER_NIGHT, MINUTES, R_POP, LM_REF, OBS_ALT_DEG, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED = 2314
LMS = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0)
SRC = "出典：作成者が置いた架空のデータ（記事2314、場の乱数 seed 2313）"


def L(x, nd):
    """図の数字：四捨五入（round half up）で丸めて書く"""
    return f"{round_half_up(x, nd):.{nd}f}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def count_field(field_iter, lms=LMS, check=False):
    """1組ずつ、夜ごと・限界ごとの空全体の見える数と1人の記録（群れの星だけ、雲なし）。返り値 [組, 夜, 限界]"""
    sky, one = [], []
    for r, nights in enumerate(field_iter):
        s_r, o_r = [], []
        for nt in nights:
            sh = nt["shower"]
            det0 = nt["u_obs"][:, 0] < detect_prob(nt["alt"], nt["az"], 0.0, OBS_ALT_DEG)
            s_r.append([int(((nt["mag"] <= lm) & sh).sum()) for lm in lms])
            o_r.append([int(((nt["mag"] <= lm) & det0 & sh).sum()) for lm in lms])
            if check and r == 0:
                # 共通の場の seen_matrix（雲なし）と同じ数になることを確かめる
                for j, lm in enumerate(lms):
                    v, sn = seen_matrix(nt, lm, 0.0, obs_idx=[0])
                    assert s_r[-1][j] == int((v & sh).sum()) and o_r[-1][j] == int((sn[:, 0] & sh).sum())
        sky.append(s_r); one.append(o_r)
    return np.array(sky), np.array(one)


def main():
    t0 = time.time()
    raw = {}
    got = field_check(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    sky, one = count_field(iter_field(), check=True)
    print("field", round(time.time() - t0, 1))
    i65, i55, i60 = LMS.index(6.5), LMS.index(5.5), LMS.index(6.0)
    tot_s, tot_o = sky.sum(axis=(0, 1)), one.sum(axis=(0, 1))

    def ratios(a, ia, ib):
        """合計どうしの比、組ごと（10夜の合計）の比、夜ごとの比（6.5等で1個以上の夜）"""
        run_r = a[:, :, ia].sum(1) / a[:, :, ib].sum(1)
        na, nb = a[:, :, ia].ravel(), a[:, :, ib].ravel()
        ok = nb > 0
        return {"ratio_total": float(na.sum() / nb.sum()), "per_run": summ(run_r), "per_night": summ(na[ok] / nb[ok]),
                "n_nights_used": int(ok.sum())}, na[ok] / nb[ok]

    m_s, night_s = ratios(sky, i55, i65)
    m_o, night_o = ratios(one, i55, i65)
    h_s, _ = ratios(sky, i60, i65)
    h_o, _ = ratios(one, i60, i65)
    # 式：空全体・雲なしで 6.5等の1夜の見込み（夜ごと、10夜の平均）
    tm = hours_from_midnight(np.arange(MINUTES) + 0.5)
    f_night = [float(expected_per_hour(tm, p, LM_REF).sum() / 60) for p in PEAK_PER_NIGHT]
    out["main"] = {
        "runs": int(sky.shape[0]), "nights": int(sky.shape[0] * sky.shape[1]), "cloud": 0.0,
        "sky_mean_night_65": float(sky[:, :, i65].mean()), "sky_mean_night_55": float(sky[:, :, i55].mean()),
        "one_mean_night_65": float(one[:, :, i65].mean()), "one_mean_night_55": float(one[:, :, i55].mean()),
        "formula_sky_mean_night_65": float(np.mean(f_night)),
        "sky_55_over_65": m_s, "one_55_over_65": m_o, "formula_55_over_65": 1 / R_POP,
        "sky_60_over_65": h_s, "one_60_over_65": h_o, "formula_60_over_65": R_POP ** -0.5,
        "one_over_sky_65": float(tot_o[i65] / tot_s[i65]), "one_over_sky_55": float(tot_o[i55] / tot_s[i55]),
    }
    ladder = [{"lm": lm, "sky_total": int(tot_s[j]), "one_total": int(tot_o[j]),
               "sky_mean_night": float(tot_s[j] / sky.shape[0] / sky.shape[1]),
               "one_mean_night": float(tot_o[j] / one.shape[0] / one.shape[1]),
               "sky_over_65": float(tot_s[j] / tot_s[i65]), "one_over_65": float(tot_o[j] / tot_o[i65]),
               "formula_over_65": R_POP ** (lm - LM_REF)} for j, lm in enumerate(LMS)]
    out["ladder"] = ladder

    # ---- 確かめ：R を変えた場（記事の種2314で引き直す） ----
    rob = []
    for r in (2.0, 2.5, 3.0):
        s2, o2 = count_field(iter_field(seed=SEED, r=r), lms=(5.5, 6.0, 6.5))
        ts, to = s2.sum(axis=(0, 1)), o2.sum(axis=(0, 1))
        rob.append({"r": r, "seed": SEED, "sky_mean_night_65": float(s2[:, :, 2].mean()),
                    "sky_55_over_65": float(ts[0] / ts[2]), "one_55_over_65": float(to[0] / to[2]), "formula_55": 1 / r,
                    "sky_60_over_65": float(ts[1] / ts[2]), "one_60_over_65": float(to[1] / to[2]), "formula_60": r ** -0.5})
        print("R", r, round(time.time() - t0, 1))
    out["robust_r"] = rob

    with open(RES / "a2314_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "ladder.csv", ladder)
    wcsv(RES / "robust_r.csv", rob)
    with open(DATA / "nights_65_55.csv", "w", encoding="utf-8") as f:
        f.write("run,night,sky_65,sky_55,one_65,one_55\n")
        for r in range(sky.shape[0]):
            for k in range(sky.shape[1]):
                f.write(f"{r + 1},{k + 1},{sky[r, k, i65]},{sky[r, k, i55]},{one[r, k, i65]},{one[r, k, i55]}\n")

    # ---- 図1：限界の明るさと見える数の比 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xx = np.linspace(4.4, 7.1, 100)
    ax.plot(xx, R_POP ** (xx - LM_REF), color=INK, lw=1.3, label="式：2.5^(限界−6.5)")
    ax.plot(LMS, [l["sky_over_65"] for l in ladder], "o", color=BLUE, ms=7, label="空全体の見える数")
    ax.plot(LMS, [l["one_over_65"] for l in ladder], "s", color=ORANGE, ms=5, label="1人の記録")
    for l in ladder:
        ax.text(l["lm"] - 0.05, l["sky_over_65"] + 0.07, f"{L(l['sky_over_65'], 4)}", fontsize=8.5, ha="right", color=BLUE)
    ax.set_xlabel("見える限界の明るさ（等。数が大きいほど暗い星まで見える）"); ax.set_ylabel("6.5等のときの何倍か")
    ax.set_ylim(0, 1.75); ax.set_xlim(4.1, 7.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("限界が1等下がる（6.5→5.5）と、見える数は0.4倍")
    save(fig, "a2314_ratio_by_limit.png", SRC + "。1,000組×10夜の合計どうしの比、雲なし")

    # ---- 図2：夜ごとの比の散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0, 1.0001, 0.025)
    ax.hist(night_o, bins=bins, color=ORANGE, alpha=0.8, label="1人の記録")
    ax.hist(night_s, bins=bins, color=BLUE, alpha=0.75, label="空全体の見える数")
    top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top)
    ax.axvline(0.4, color=INK, lw=1.2); ax.text(0.41, top * 0.95, "式 0.4", fontsize=9, va="top")
    ax.set_xlim(0, 1); ax.set_xlabel("1夜の数の比（5.5等÷6.5等）"); ax.set_ylabel("夜の数（10,000夜のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1夜ずつの比は、数の少ない1人の記録ほど振れる")
    save(fig, "a2314_ratio_per_night.png", SRC + "。6.5等で1個以上の夜")

    # ---- 図3：R を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(rob)); w = 0.36
    vs = [b["sky_55_over_65"] for b in rob]; vo = [b["one_55_over_65"] for b in rob]
    ax.bar(x - w / 2, vs, w, color=BLUE, label="空全体の見える数")
    ax.bar(x + w / 2, vo, w, color=ORANGE, label="1人の記録")
    ax.hlines([b["formula_55"] for b in rob], x - w, x + w, color=INK, lw=2, label="式：1÷R")
    for xi, a, b in zip(x, vs, vo):
        ax.text(xi - w / 2, a + 0.01, f"{L(a, 4)}", ha="center", fontsize=8)
        ax.text(xi + w / 2, b + 0.01, f"{L(b, 4)}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"R＝{b['r']}" for b in rob])
    ax.set_ylabel("5.5等÷6.5等"); ax.set_ylim(0, 0.66)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("1等で何分の1になるか（R）を変えても、比は1÷R")
    save(fig, "a2314_robust_r.png", "出典：作成者が置いた架空のデータ（記事2314、乱数 seed 2314 で引き直した場）。1,000組×10夜、雲なし")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
