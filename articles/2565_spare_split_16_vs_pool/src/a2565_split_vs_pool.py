"""2565 1日に平均1個要る拠点16か所で、それぞれ足りない日を2%以下にすると、予備の合計は1か所にまとめたときの何倍要るのか？（予備の置き分け）

企画148の共通の場（場の種2565）。分けて置く（16拠点それぞれが S）と、1か所にまとめる（16拠点の要る数の合計を1つの置き場で受ける）を比べる。
S は式（common.need_S）で決め、シミュレーション（common.short_days、360日を1,000回）で確かめる。
場を作り直す確かめだけ make_demand(seed=256501〜256505) を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, round_half_up, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, TARGET, WARM, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2565
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"


def rate_by_weekday(S, m, lead=LEAD, review=REVIEW):
    """曜日0〜6ごとの式の足りない日の割合"""
    from common import _pmf
    out = []
    for kk in protect(lead, review):
        out.append(float(1.0 - _pmf(kk * m, int(S)).sum()))
    return out


def sim_by_weekday(short):
    """シミュレーションの足りない日を曜日（日 mod 7）ごとに平均"""
    d = np.arange(short.shape[1]) % 7
    return [float(short[:, d == w].mean()) for w in range(7)]


def variant(name, mu=MU, lead=LEAD, target=TARGET):
    s1 = need_S(mu, lead, REVIEW, target)
    sp = need_S(mu * N_SITES, lead, REVIEW, target)
    return {"variant": name, "mu": mu, "lead": lead, "target_pct": target * 100, "S_site": s1, "S_sep_total": s1 * N_SITES,
            "S_pool": sp, "ratio_sep_pool": s1 * N_SITES / sp,
            "rate_site_formula_pct": 100 * short_rate(s1, mu, lead), "rate_pool_formula_pct": 100 * short_rate(sp, mu * N_SITES, lead)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    k = protect()
    S1, Sp = need_S(MU), need_S(MU * N_SITES)
    sep = short_days(dem, S1)
    pool = short_days(dem.sum(axis=2), Sp)
    kmean = float(k.mean())
    main_ = {
        "protect_days": [int(v) for v in k], "protect_mean": kmean,
        "S_site": S1, "S_sep_total": S1 * N_SITES, "S_pool": Sp, "ratio_sep_pool": S1 * N_SITES / Sp,
        "extra_sep_minus_pool": S1 * N_SITES - Sp, "cut_pct_pool_vs_sep": 100 * (1 - Sp / (S1 * N_SITES)),
        "mean_need_site": MU * kmean, "mean_need_pool": MU * N_SITES * kmean,
        "buffer_site": S1 - MU * kmean, "buffer_sep_total": S1 * N_SITES - MU * N_SITES * kmean,
        "buffer_pool": Sp - MU * N_SITES * kmean,
        "buffer_ratio_pool_over_site": (Sp - MU * N_SITES * kmean) / (S1 - MU * kmean),
        "rate_site_formula_pct": 100 * short_rate(S1, MU), "rate_site_formula_S_minus1_pct": 100 * short_rate(S1 - 1, MU),
        "rate_pool_formula_pct": 100 * short_rate(Sp, MU * N_SITES),
        "rate_pool_formula_S_minus1_pct": 100 * short_rate(Sp - 1, MU * N_SITES),
        "rate_site_sim_pct": 100 * float(sep.mean()), "rate_site_sim_count": int(sep.sum()), "rate_site_sim_denom": int(sep.size),
        "rate_pool_sim_pct": 100 * float(pool.mean()), "rate_pool_sim_count": int(pool.sum()), "rate_pool_sim_denom": int(pool.size),
        "rate_site_sim_by_site_min_pct": 100 * float(sep.mean(axis=(0, 1)).min()),
        "rate_site_sim_by_site_max_pct": 100 * float(sep.mean(axis=(0, 1)).max()),
    }
    wk = []
    fs, fp = rate_by_weekday(S1, MU), rate_by_weekday(Sp, MU * N_SITES)
    ss, sp_ = sim_by_weekday(sep), sim_by_weekday(pool)
    for w in range(7):
        wk.append({"weekday": w, "protect_days": int(k[w]), "site_formula_pct": 100 * fs[w], "site_sim_pct": 100 * ss[w],
                   "pool_formula_pct": 100 * fp[w], "pool_sim_pct": 100 * sp_[w]})
    main_["by_weekday"] = wk
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：上限・平均・届くまで（倍率だけ並べる） ----
    var = [variant("共通の場（平均1・届くまで5日・2%）"),
           variant("上限1%", target=0.01), variant("上限5%", target=0.05),
           variant("1拠点の平均0.5", mu=0.5), variant("1拠点の平均2", mu=2.0), variant("1拠点の平均3", mu=3.0),
           variant("届くまで3日", lead=3), variant("届くまで10日", lead=10)]
    out["variants"] = var

    # ---- 確かめ（レビューで足した）：7曜日の平均でなく、どの曜日も2% 以下にする決まり ----
    # 割合がいちばん高いのは守る日数のいちばん長い曜日（12日）なので、その曜日で2% 以下になるいちばん小さい S（式）
    from common import _pmf
    kmax = int(k.max())

    def need_S_each_day(m, target=TARGET):
        S = 0
        while 1.0 - _pmf(kmax * m, S).sum() > target:
            S += 1
        return S
    e1, ep = need_S_each_day(MU), need_S_each_day(MU * N_SITES)
    out["each_weekday_rule"] = {
        "protect_days_max": kmax, "S_site": e1, "S_sep_total": e1 * N_SITES, "S_pool": ep,
        "ratio_sep_pool": e1 * N_SITES / ep, "cut_pct_pool_vs_sep": 100 * (1 - ep / (e1 * N_SITES)),
        "rate_site_worst_day_pct": 100 * float(1.0 - _pmf(kmax * MU, e1).sum()),
        "rate_pool_worst_day_pct": 100 * float(1.0 - _pmf(kmax * MU * N_SITES, ep).sum()),
        "rate_site_avg_pct": 100 * short_rate(e1, MU), "rate_pool_avg_pct": 100 * short_rate(ep, MU * N_SITES),
    }

    # ---- 確かめ：場を作り直す（シミュレーションの割合） ----
    rs = []
    for kk in range(1, 6):
        d2 = make_demand(seed=NO * 100 + kk)
        a = short_days(d2, S1); b = short_days(d2.sum(axis=2), Sp)
        rs.append({"seed": NO * 100 + kk, "rate_site_sim_pct": 100 * float(a.mean()), "rate_pool_sim_pct": 100 * float(b.mean())})
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[c]:.6f}" if isinstance(x[c], float) else str(x[c]) for c in ks) + "\n")
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "reseed.csv", rs)
    wcsv(DATA / "rate_by_weekday.csv", wk)
    curve = []
    for S in range(0, 31):
        curve.append({"S_site": S, "site_formula_pct": 100 * short_rate(S, MU)})
    wcsv(DATA / "site_rate_by_S.csv", curve)

    # ---- 図1：予備の合計の内わけ ----
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labs = ["分けて置く\n（16拠点×17個）", "1か所にまとめる"]
    mean_part = [main_["mean_need_pool"], main_["mean_need_pool"]]
    buf = [main_["buffer_sep_total"], main_["buffer_pool"]]
    ax.bar([0, 1], mean_part, color=LIGHT, width=0.55, label="守る日数の要る数の平均（9日×16個＝144個）")
    ax.bar([0, 1], buf, bottom=mean_part, color=BLUE, width=0.55, label="ばらつきに備える分")
    for i in range(2):
        ax.text(i, mean_part[i] + buf[i] + 4, f"{mean_part[i] + buf[i]:.0f}個", ha="center", fontsize=10)
        ax.text(i, mean_part[i] + buf[i] / 2, f"{buf[i]:.0f}個", ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs)
    ax.set_ylim(0, 320); ax.set_ylabel("予備の合計（個）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(f"足りない日2%以下に要る予備：{main_['ratio_sep_pool']:.4f}倍")
    save(fig, f"a{NO}_totals.png", SRC + "。S は式で決めた値")

    # ---- 図2：条件を変えたときの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = np.arange(len(var))[::-1]
    r = [v["ratio_sep_pool"] for v in var]
    ax.barh(y, r, color=[ORANGE] + [LIGHT] * (len(var) - 1), height=0.6)
    for yi, v in zip(y, var):
        ax.text(v["ratio_sep_pool"] + 0.01, yi, f"{v['ratio_sep_pool']:.4f}倍（{v['S_sep_total']}個÷{v['S_pool']}個）",
                va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in var], fontsize=9)
    ax.set_xlim(0, 2.0); ax.set_xlabel("分けて置く合計 ÷ 1か所にまとめた予備")
    ax.axvline(1, color=GRAY, lw=0.8)
    ax.set_title("条件を変えても、分けて置くほうが多く要る")
    save(fig, f"a{NO}_ratio_variants.png", SRC + "。どれも式で決めた S")

    # ---- 図3：曜日ごとの足りない日の割合（式とシミュレーション） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    x = np.arange(7)
    for ax, key, title, col in [(axes[0], "site", f"分けて置く（1拠点 S＝{S1}）", BLUE),
                                (axes[1], "pool", f"1か所にまとめる（S＝{Sp}）", ORANGE)]:
        ax.bar(x, [w[f"{key}_formula_pct"] for w in wk], color=col, alpha=0.35, width=0.6, label="式")
        ax.plot(x, [w[f"{key}_sim_pct"] for w in wk], "o", color=INK, ms=5, label="シミュレーション（1,000回）")
        ax.axhline(2, color=GRAY, ls="--", lw=0.9)
        ax.set_xticks(x); ax.set_xticklabels([f"{w}\n({int(k[w])}日)" for w in range(7)], fontsize=8.5)
        ax.set_xlabel("曜日（日 mod 7）と守る日数"); ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("足りない日の割合（%）")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("守る日数が長い曜日ほど足りなくなりやすい（破線は2%）", y=1.02)
    save(fig, f"a{NO}_rate_by_weekday.png", SRC + "。7曜日の平均が2%以下になる S", y=-0.07)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
