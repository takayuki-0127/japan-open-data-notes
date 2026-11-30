"""1737 最初の6か月の伸びを、伸び率一定のまま伸ばすと、24か月目の会員を何倍に見込むのか？"""
import time
import numpy as np
import matplotlib.pyplot as plt
import common as C

T0 = time.time()
SEED = 1737            # 場面の乱数（場と同じ番号だが、生成器は作り直す）
WIN, H = 6, 24
WINDOWS = [4, 5, 6, 8, 10, 12]
HORIZONS = [12, 18, 24, 36]
PARAMS = [("外0.005・まわり0.25", 0.005, 0.25), ("外0.02・まわり0.25", 0.02, 0.25),
          ("外0.01・まわり0.20", 0.01, 0.20), ("外0.01・まわり0.35", 0.01, 0.35)]
SRC_TXT = "出典：作成者が置いた架空の会員制のサービス（企画79の共通の場：天井200,000人、外から0.01・まわりから0.25。場は乱数 seed 1737、くり返し1,000回は seed 1737 の別の生成器）"


def project(cum, k, h):
    s, c = C.fit_growth(np.arange(1, k + 1), cum[1:k + 1])
    return np.exp(s) - 1, float(np.exp(c + s * h)), s, c


def summ(x):
    x = np.asarray(x, float)
    return {"mean": float(np.mean(x)), "q10": C.first_ge(x, 0.1), "q50": C.first_ge(x, 0.5),
            "q90": C.first_ge(x, 0.9), "min": float(x.min()), "max": float(x.max())}


def main():
    chk = C.field_check()
    C.write_field_csv()
    _, enew, ecum = C.expected_path()
    _, _, fnew, fcum = C.make_field()

    # 式の道と場の道
    def one(cum):
        g, p24, s, c = project(cum, WIN, H)
        proj = np.exp(c + s * np.arange(0, C.MONTHS + 1))
        over = int(np.argmax(proj > C.CAP))
        return {"growth_pct": g * 100, "proj_m24": p24, "actual_m24": float(cum[24]), "ratio_m24": p24 / cum[24],
                "proj_m12": float(proj[12]), "actual_m12": float(cum[12]), "ratio_m12": float(proj[12] / cum[12]),
                "ratio_m7": float(proj[7] / cum[7]), "ratio_m8": float(proj[8] / cum[8]),
                "first_month_proj_over_cap": over, "actual_cum_at_that_month": float(cum[over]),
                "actual_cum_at_that_month_pct": float(cum[over] / C.CAP * 100)}, proj
    E, eproj = one(ecum)
    F, fproj = one(fcum.astype(float))
    first_ratio_over = {}
    for lim in (1.5, 2.0, 10.0):
        first_ratio_over[str(lim)] = int(np.argmax(eproj[7:] / ecum[7:] > lim)) + 7

    rows = ["month,expected_cum,expected_projection,expected_ratio,field_cum,field_projection,field_ratio"]
    for t in range(1, 37):
        rows.append(f"{t},{ecum[t]:.3f},{eproj[t]:.3f},{eproj[t]/ecum[t]:.6f},{fcum[t]},{fproj[t]:.3f},{fproj[t]/fcum[t]:.6f}")
    (C.RES / "proj_vs_actual.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # くり返し1,000回（場面の種1737、場とは別の生成器）
    rng = np.random.default_rng(SEED)
    paths = [C.gen_path(rng)[3].astype(float) for _ in range(C.REPS)]
    G, P, A, R = [], [], [], []
    rows = ["run,growth_pct,proj_m24,actual_m24,ratio_m24"]
    for r, cum in enumerate(paths):
        g, p24, _, _ = project(cum, WIN, H)
        G.append(g * 100); P.append(p24); A.append(cum[24]); R.append(p24 / cum[24])
        rows.append(f"{r+1},{g*100:.6f},{p24:.3f},{int(cum[24])},{p24/cum[24]:.6f}")
    (C.RES / "reps1000.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    reps = {"growth_pct": summ(G), "proj_m24": summ(P), "actual_m24": summ(A), "ratio_m24": summ(R),
            "share_ratio_ge_100_pct": float(np.mean(np.array(R) >= 100) * 100),
            "field_ratio_le_share_pct": float(np.mean(np.array(R) <= F["ratio_m24"]) * 100)}

    # 当てはめる月の数 × 見込む月
    wh = []
    rows = ["window_months,horizon_month,expected_ratio,reps_median_ratio,reps_q10_ratio,reps_q90_ratio"]
    for k in WINDOWS:
        for h in HORIZONS:
            if h <= k:
                continue
            er = project(ecum, k, h)[1] / ecum[h]
            rr = [project(c, k, h)[1] / c[h] for c in paths]
            d = {"window": k, "horizon": h, "expected_ratio": er, "reps_q10": C.first_ge(rr, 0.1),
                 "reps_q50": C.first_ge(rr, 0.5), "reps_q90": C.first_ge(rr, 0.9)}
            wh.append(d)
            rows.append(f"{k},{h},{er:.6f},{d['reps_q50']:.6f},{d['reps_q10']:.6f},{d['reps_q90']:.6f}")
    (C.RES / "window_horizon.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 広がり方の値を変えた確かめ（式の道）
    prm = []
    for name, a, b in PARAMS:
        _, n2, c2 = C.expected_path(a=a, b=b)
        g, p24, _, _ = project(c2, WIN, H)
        prm.append({"name": name, "a": a, "b": b, "growth_pct": g * 100, "proj_m24": p24, "actual_m24": float(c2[24]),
                    "ratio_m24": p24 / c2[24], "peak_month": int(np.argmax(n2)), "cum_m6_pct": float(c2[6] / C.CAP * 100)})

    out = {"field_check": chk, "expected": E, "expected_first_month_ratio_over": first_ratio_over, "field": F,
           "reps1000": reps, "window_horizon": wh, "robust_params": prm}

    # 図1：伸ばした線と本当の累積
    fig, ax = plt.subplots(figsize=(8, 4.8))
    t = np.arange(1, 25)
    ax.plot(t, ecum[1:25], color=C.BLUE, lw=2.2, label="本当の累積（式の道）")
    ax.plot(t, fcum[1:25], "o", color=C.BLUE, ms=3.5, alpha=0.7, label="本当の累積（場の道）")
    ax.plot(t, eproj[1:25], color=C.ORANGE, lw=2, ls="--", label="1〜6か月目の伸び率で伸ばした線（式の道）")
    ax.axhline(C.CAP, color=C.GRAY, lw=1, ls=":")
    ax.text(1, C.CAP * 1.04, "天井 200,000人", color=C.GRAY, fontsize=9)
    ax.axvspan(0.5, 6.5, color=C.LIGHT, alpha=0.35, lw=0)
    ax.text(1, 900_000, "当てはめた\n1〜6か月目", fontsize=9, color=C.INK, va="top")
    ax.set_ylim(0, 1_000_000); ax.set_xlim(0.5, 24.5)
    ax.text(14.6, 930_000, f"点線は図の上へ伸び続け、24か月目の見込みは {E['proj_m24']:,.0f}人\n（本当の {E['actual_m24']:,.0f}人の {E['ratio_m24']:.1f}倍）", fontsize=9, color=C.ORANGE, va="top")
    ax.set_xlabel("か月目"); ax.set_ylabel("会員の累積（人）")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title(f"最初の6か月の伸び率で伸ばした線は、{E['first_month_proj_over_cap']}か月目に天井を超える（式の道）")
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(0.02, 0.55), frameon=False)
    C.save(fig, "a1737_projection_vs_actual.png", SRC_TXT)

    # 図2：当てはめる月の数と24か月目の倍率
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ks = [d["window"] for d in wh if d["horizon"] == 24]
    ev = [d["expected_ratio"] for d in wh if d["horizon"] == 24]
    q50 = [d["reps_q50"] for d in wh if d["horizon"] == 24]
    ax.plot(ks, ev, "o-", color=C.ORANGE, lw=2, label="式の道")
    ax.plot(ks, q50, "s", color=C.BLUE, ms=5, mfc="none", label="1,000回の50%点")
    for k, v in zip(ks, ev):
        ax.text(k, v * 1.35, f"{v:,.1f}倍", ha="center", fontsize=9)
    ax.set_yscale("log"); ax.axhline(1, color=C.GRAY, lw=1, ls=":")
    ax.set_ylim(0.8, 20_000)
    ax.set_xlim(3.3, 12.7); ax.set_xticks(ks); ax.set_xlabel("伸び率を当てはめた月の数（1か月目から）")
    ax.set_ylabel("24か月目の見込み÷本当（倍、対数の目盛り）")
    ax.set_title(f"当てはめる月を増やすと倍率は下がるが、1〜12か月目でも{ev[-1]:.1f}倍（24か月目）")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    C.save(fig, "a1737_window_ratio.png", SRC_TXT)

    # 図3：1,000回の倍率
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.hist(R, bins=40, color=C.LIGHT, edgecolor=C.BLUE, lw=0.6)
    ax.axvline(E["ratio_m24"], color=C.ORANGE, lw=1.8, label=f"式の道 {E['ratio_m24']:.1f}倍")
    ax.axvline(F["ratio_m24"], color=C.INK, lw=1.2, ls="--", label=f"場の道 {F['ratio_m24']:.1f}倍")
    ax.set_xlabel("24か月目の見込み÷本当（倍）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("新規の振れを入れた1,000回でも、24か月目の見込みは本当の数百倍")
    ax.legend(fontsize=9, frameon=False)
    C.save(fig, "a1737_reps_ratio_hist.png", SRC_TXT)

    C.dump_json(out, "a1737_main.json")
    print(f"done {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
