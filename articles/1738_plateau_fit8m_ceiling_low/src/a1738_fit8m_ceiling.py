"""1738 新規の山より前の8か月分でS字を当てはめると、天井をどれだけ低く見込み、その見込みは回ごとにどれだけ振れるのか？"""
import time
import numpy as np
import matplotlib.pyplot as plt
import common as C

T0 = time.time()
SEED = 1738
FIT_M = 8                      # 新規の山（式の道で14か月目）の6か月前まで
CHECK_Q = {"q10": 57815, "q50": 58902, "q90": 60084}   # 共通の場に書かれた場面2の確かめの値
INITS = [("K の初期値＝最後の累積の1.5倍", 1.5, 0.3), ("K の初期値＝最後の累積の5倍", 5.0, 0.3),
         ("k の初期値＝0.1", 2.0, 0.1), ("k の初期値＝0.5", 2.0, 0.5)]
PARAMS = [("外0.005・まわり0.25", 0.005, 0.25), ("外0.02・まわり0.25", 0.02, 0.25),
          ("外0.01・まわり0.20", 0.01, 0.20), ("外0.01・まわり0.35", 0.01, 0.35)]
SRC_TXT = "出典：作成者が置いた架空の会員制のサービス（企画79の共通の場：天井200,000人、外から0.01・まわりから0.25。場は乱数 seed 1737、くり返し1,000回は seed 1738）"


def fit(cum, m, kmul=2.0, k0=0.3):
    y = np.asarray(cum[1:m + 1], float)
    return C.fit_s(np.arange(1, m + 1), y, K0=kmul * y[-1], k0=k0)


def summarize(fits, cums=None, m=FIT_M, peak_months=None):
    K = np.array([f[0] for f in fits]); st = np.array([f[3] for f in fits])
    ok = st == "ok"; Ko = K[ok]
    d = {"n": len(fits), "n_upper": int(np.sum(st == "upper")), "n_fail": int(np.sum(st == "fail")),
         "K_mean": float(Ko.mean()), "K_q10": C.first_ge(Ko, 0.1), "K_q50": C.first_ge(Ko, 0.5),
         "K_q90": C.first_ge(Ko, 0.9), "K_min": float(Ko.min()), "K_max": float(Ko.max())}
    d["K_q50_pct_of_cap"] = d["K_q50"] / C.CAP * 100
    d["K_q10_pct_of_cap"] = d["K_q10"] / C.CAP * 100
    d["K_q90_pct_of_cap"] = d["K_q90"] / C.CAP * 100
    d["spread_q90_q10"] = d["K_q90"] - d["K_q10"]
    d["spread_q90_q10_pct_of_q50"] = (d["K_q90"] - d["K_q10"]) / d["K_q50"] * 100
    d["K_max_pct_of_cap"] = d["K_max"] / C.CAP * 100
    if cums is not None:
        r = np.array([f[0] / c[m] for f, c in zip(fits, cums)])[ok]
        d["K_over_cum_last_q50"] = C.first_ge(r, 0.5)
        t0 = np.array([f[2] for f in fits])[ok]
        d["t0_q10"], d["t0_q50"], d["t0_q90"] = C.first_ge(t0, 0.1), C.first_ge(t0, 0.5), C.first_ge(t0, 0.9)
    if peak_months is not None:
        pm = np.asarray(peak_months)
        d["true_peak_month_q10"], d["true_peak_month_q50"], d["true_peak_month_q90"] = (
            C.first_ge(pm, 0.1), C.first_ge(pm, 0.5), C.first_ge(pm, 0.9))
    return d


def main():
    chk = C.field_check()
    C.write_field_csv()
    _, enew, ecum = C.expected_path()
    _, _, fnew, fcum = C.make_field()

    def single(cum, new):
        K, k, t0, st = fit(cum, FIT_M)
        pr = C.s_curve(np.arange(0, C.MONTHS + 1), K, k, t0)
        return {"K": K, "k": k, "t0": t0, "status": st, "K_pct_of_cap": K / C.CAP * 100,
                "cum_m8": float(cum[FIT_M]), "K_over_cum_m8": K / cum[FIT_M], "cap_over_cum_m8": C.CAP / cum[FIT_M],
                "cum_m8_pct_of_cap": float(cum[FIT_M] / C.CAP * 100), "true_peak_month": int(np.argmax(new)),
                "fit_m24": float(pr[24]), "actual_m24": float(cum[24]), "fit_m24_pct_of_actual": float(pr[24] / cum[24] * 100),
                "fit_new_peak_month": int(round(t0))}, pr
    E, epr = single(ecum, enew)
    F, fpr = single(fcum.astype(float), fnew)

    # くり返し1,000回（60か月の道を1本ずつ作る）
    rng = np.random.default_rng(SEED)
    paths = [C.gen_path(rng) for _ in range(C.REPS)]
    cums = [p[3].astype(float) for p in paths]
    peaks = [int(np.argmax(p[2])) for p in paths]
    fits = [fit(c, FIT_M) for c in cums]
    main_s = summarize(fits, cums, peak_months=peaks)
    cum8 = np.array([c[FIT_M] for c in cums])
    main_s["cum_m8_q10"], main_s["cum_m8_q50"], main_s["cum_m8_q90"] = (C.first_ge(cum8, 0.1), C.first_ge(cum8, 0.5), C.first_ge(cum8, 0.9))
    main_s["cum_m8_spread_q90_q10_pct_of_q50"] = (main_s["cum_m8_q90"] - main_s["cum_m8_q10"]) / main_s["cum_m8_q50"] * 100
    f24 = np.array([C.s_curve(24, f[0], f[1], f[2]) / c[24] * 100 for f, c in zip(fits, cums) if f[3] == "ok"])
    main_s["fit_m24_pct_of_actual_q50"] = C.first_ge(f24, 0.5)
    main_s["field_K_le_share_pct"] = float(np.mean(np.array([f[0] for f in fits]) <= F["K"]) * 100)
    rows = ["run,K,k,t0,status,cum_m8,true_peak_month"]
    for r, (f, c, pm) in enumerate(zip(fits, cums, peaks)):
        rows.append(f"{r+1},{f[0]:.3f},{f[1]:.6f},{f[2]:.4f},{f[3]},{int(c[FIT_M])},{pm}")
    (C.RES / "reps1000_fit8.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 共通の場の確かめの値との照らし合わせ（作り方を変えた2通りも）
    rng_b = np.random.default_rng(SEED)
    fits_b = [fit(C.gen_path(rng_b, T=FIT_M)[3].astype(float), FIT_M) for _ in range(C.REPS)]
    sb = summarize(fits_b)
    check = {"expected": CHECK_Q, "got_60month_paths": {k: round(main_s["K_" + k]) for k in CHECK_Q},
             "got_8month_paths": {k: round(sb["K_" + k]) for k in CHECK_Q},
             "match_60": all(round(main_s["K_" + k]) == v for k, v in CHECK_Q.items()),
             "match_8": all(round(sb["K_" + k]) == v for k, v in CHECK_Q.items()),
             "diff_q50_60": round(main_s["K_q50"]) - CHECK_Q["q50"],
             "diff_q50_60_pct_of_cap": (round(main_s["K_q50"]) - CHECK_Q["q50"]) / C.CAP * 100,
             "n_upper_60": main_s["n_upper"], "n_fail_60": main_s["n_fail"]}

    # 初期値を変えた確かめ（式の道と場の道）
    inits = []
    for name, km, k0 in INITS:
        e1 = fit(ecum, FIT_M, km, k0); f1 = fit(fcum.astype(float), FIT_M, km, k0)
        inits.append({"name": name, "K_mult": km, "k0": k0, "expected_K": e1[0], "expected_status": e1[3],
                      "expected_K_pct_of_cap": e1[0] / C.CAP * 100, "field_K": f1[0], "field_status": f1[3],
                      "field_K_pct_of_cap": f1[0] / C.CAP * 100})

    # 広がり方の値を変えた確かめ（山の6か月前まで当てはめる。1,000回は同じ生成器で続けて作る）
    prm = []
    for name, a, b in PARAMS:
        _, n2, c2 = C.expected_path(a=a, b=b)
        pk = int(np.argmax(n2)); m = pk - 6
        e1 = fit(c2, m)
        cs = [C.gen_path(rng, a=a, b=b)[3].astype(float) for _ in range(C.REPS)]
        s = summarize([fit(c, m) for c in cs])
        prm.append({"name": name, "a": a, "b": b, "expected_peak_month": pk, "fit_months": m,
                    "expected_cum_last_pct_of_cap": float(c2[m] / C.CAP * 100), "expected_K": e1[0],
                    "expected_K_pct_of_cap": e1[0] / C.CAP * 100,
                    **{x: s[x] for x in ("n_upper", "n_fail", "K_q10", "K_q50", "K_q90", "K_q50_pct_of_cap",
                                         "spread_q90_q10_pct_of_q50")}})

    out = {"field_check": chk, "scene2_check": check, "expected": E, "field": F, "reps1000": main_s,
           "robust_inits": inits, "robust_params": prm}

    # 図1：場の道で当てはめたS字と本当の累積
    fig, ax = plt.subplots(figsize=(8, 4.8))
    t = np.arange(1, 37)
    ax.plot(t, fcum[1:37], color=C.BLUE, lw=2.2, label="本当の累積（場の道）")
    ax.plot(np.arange(1, FIT_M + 1), fcum[1:FIT_M + 1], "o", color=C.INK, ms=5, label="当てはめに使った1〜8か月目")
    ax.plot(t, fpr[1:37], color=C.ORANGE, lw=2, ls="--", label=f"当てはめたS字（天井 {F['K']:,.0f}人）")
    ax.axhline(C.CAP, color=C.GRAY, lw=1, ls=":")
    ax.text(1, C.CAP * 1.02, "本当の天井 200,000人", color=C.GRAY, fontsize=9, va="bottom")
    ax.axvline(F["true_peak_month"], color=C.GRAY, lw=1, ls="--")
    ax.text(F["true_peak_month"] + 0.3, 20_000, f"新規の山\n{F['true_peak_month']}か月目", fontsize=9, color=C.GRAY)
    ax.set_ylim(0, 220_000); ax.set_xlim(0.5, 36.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("か月目"); ax.set_ylabel("会員の累積（人）")
    ax.set_title(f"8か月分で当てはめたS字は、天井を本当の{F['K_pct_of_cap']:.2f}%に見込んだ（場の道）")
    ax.legend(fontsize=9, frameon=False, loc="center right")
    C.save(fig, "a1738_fit_vs_actual.png", SRC_TXT)

    # 図2：1,000回の天井の見込み
    fig, ax = plt.subplots(figsize=(8, 4.3))
    Kok = np.array([f[0] for f in fits if f[3] == "ok"])
    ax.hist(Kok, bins=np.arange(0, 212_000, 2_000), color=C.LIGHT, edgecolor=C.BLUE, lw=0.6)
    ax.axvline(C.CAP, color=C.ORANGE, lw=2)
    ax.text(C.CAP - 2_000, ax.get_ylim()[1] * 0.9, "本当の天井\n200,000人", ha="right", color=C.ORANGE, fontsize=9)
    ax.text(main_s["K_q90"] + 4_000, ax.get_ylim()[1] * 0.6,
            f"1,000回の10%点〜90%点\n{main_s['K_q10']:,.0f}〜{main_s['K_q90']:,.0f}人", fontsize=9, color=C.BLUE)
    ax.set_xlim(0, 210_000)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("8か月分で当てはめた天井（人）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("見込みは回ごとにほとんど振れず、本当の天井から離れた所に集まる")
    C.save(fig, "a1738_ceiling_hist.png", SRC_TXT)

    # 図3：置き方を変えた確かめ（当てはめた天井÷本当の天井）
    labels = ["共通の場（1〜8か月目、1,000回の50%点）"] + [f"{p['name']}（1〜{p['fit_months']}か月目、1,000回の50%点）" for p in prm] + \
             [f"{i['name']}（式の道）" for i in inits]
    vals = [main_s["K_q50_pct_of_cap"]] + [p["K_q50_pct_of_cap"] for p in prm] + [i["expected_K_pct_of_cap"] for i in inits]
    cols = [C.ORANGE] + [C.BLUE] * len(prm) + [C.GRAY] * len(inits)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi, f"{v:.2f}%", va="center", fontsize=9)
    ax.axvline(100, color=C.GRAY, lw=1, ls=":")
    ax.set_xlim(0, 105); ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("当てはめた天井÷本当の天井（%）")
    ax.set_title("広がり方の値や初期値を変えても、山の6か月前までの当てはめは天井を低く見込む", fontsize=11.5)
    C.save(fig, "a1738_robust_ceiling_pct.png", SRC_TXT)

    C.dump_json(out, "a1738_main.json")
    print(f"done {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
