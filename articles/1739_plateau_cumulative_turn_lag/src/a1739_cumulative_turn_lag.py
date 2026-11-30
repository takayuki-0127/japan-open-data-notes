"""1739 累積の会員だけを見ると、新規が減りはじめた月を何か月遅れて読むのか？"""
import time
import numpy as np
import matplotlib.pyplot as plt
import common as C

T0 = time.time()
SEED = 1739
L0, TH0, ASP0 = 3, 10.0, 1.6     # 既定の読み方：3か月の線、10度、図の横÷縦1.6
LS, THS, ASPS = [2, 3, 6], [0.0, 5.0, 10.0, 20.0], [1.0, 1.6, 2.5]
PARAMS = [("外0.005・まわり0.25", 0.005, 0.25), ("外0.02・まわり0.25", 0.02, 0.25),
          ("外0.01・まわり0.20", 0.01, 0.20), ("外0.01・まわり0.35", 0.01, 0.35)]
SRC_TXT = "出典：作成者が置いた架空の会員制のサービス（企画79の共通の場：天井200,000人、外から0.01・まわりから0.25。場は乱数 seed 1737、くり返し1,000回は seed 1739）"


def angles(cum, m, L, asp):
    """その月 m までの累積を、横1〜m・縦0〜累積の1.05倍・横÷縦 asp の図に描いたときの、
    直近 L か月の線の角度と、その前の L か月の線の角度（度）"""
    H = 1.05 * cum[m]; w = asp / (m - 1)
    a1 = np.degrees(np.arctan((cum[m] - cum[m - L]) / H / (L * w)))
    a0 = np.degrees(np.arctan((cum[m - L] - cum[m - 2 * L]) / H / (L * w)))
    return a0, a1


def read_cum(cum, L=L0, th=TH0, asp=ASP0):
    """累積だけで読む：直近 L か月の線の角度が、その前の L か月より th 度以上（th=0 は0度を超えて）下がった最初の月"""
    for m in range(2 * L + 1, len(cum)):
        a0, a1 = angles(cum, m, L, asp)
        if (a0 - a1 >= th) if th > 0 else (a0 - a1 > 0):
            return m
    return None


def read_new(new):
    """比べ：月ごとの新規で読む。新規が2か月続けて前の月より減った2か月目"""
    for m in range(3, len(new)):
        if new[m] < new[m - 1] and new[m - 1] < new[m - 2]:
            return m
    return None


def truth_start(new):
    return int(np.argmax(new)) + 1     # 新規が山を付けた月の次の月＝減りはじめた月


def lag_stats(lags):
    v = np.array([x for x in lags if x is not None], float)
    d = {"n_read": int(len(v)), "n_not_read": int(sum(x is None for x in lags))}
    if len(v):
        d.update({"mean": float(v.mean()), "q10": C.first_ge(v, 0.1), "q50": C.first_ge(v, 0.5),
                  "q90": C.first_ge(v, 0.9), "min": float(v.min()), "max": float(v.max()),
                  "share_le0_pct": float(np.mean(v <= 0) * 100), "share_lt0_pct": float(np.mean(v < 0) * 100),
                  "share_ge6_pct": float(np.mean(v >= 6) * 100)})
    return d


def one_path(new, cum, **kw):
    ts = truth_start(new); rm = read_cum(cum, **kw); rn = read_new(new)
    d = {"peak_month": ts - 1, "truth_start_month": ts, "cum_at_truth_start_pct": float(cum[ts] / C.CAP * 100),
         "read_month_cum": rm, "lag_cum": None if rm is None else rm - ts,
         "read_month_new": rn, "lag_new": None if rn is None else rn - ts}
    if rm is not None:
        d["cum_at_read_pct"] = float(cum[rm] / C.CAP * 100)
        d["new_at_read_pct_of_peak"] = float(new[rm] / new.max() * 100)
        d["angle_prev_at_read"], d["angle_last_at_read"] = angles(cum, rm, kw.get("L", L0), kw.get("asp", ASP0))
    return d


def main():
    chk = C.field_check()
    C.write_field_csv()
    _, enew, ecum = C.expected_path()
    _, _, fnew, fcum = C.make_field()
    E = one_path(enew, ecum); F = one_path(fnew.astype(float), fcum.astype(float))

    # 式の道で、月ごとの角度
    rows = ["month,expected_new,expected_cum,angle_prev3,angle_last3,angle_drop,field_new,field_cum,field_angle_drop"]
    for m in range(7, 37):
        a0, a1 = angles(ecum, m, L0, ASP0); b0, b1 = angles(fcum.astype(float), m, L0, ASP0)
        rows.append(f"{m},{enew[m]:.3f},{ecum[m]:.3f},{a0:.4f},{a1:.4f},{a0-a1:.4f},{fnew[m]},{fcum[m]},{b0-b1:.4f}")
    (C.RES / "angles_by_month.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # くり返し1,000回
    rng = np.random.default_rng(SEED)
    paths = [C.gen_path(rng) for _ in range(C.REPS)]
    P = [(p[2].astype(float), p[3].astype(float)) for p in paths]
    per = [one_path(n, c) for n, c in P]
    rows = ["run,peak_month,truth_start_month,read_month_cum,lag_cum,read_month_new,lag_new,cum_at_read_pct"]
    for r, d in enumerate(per):
        rows.append(",".join(str(x) for x in [r + 1, d["peak_month"], d["truth_start_month"], d["read_month_cum"],
                                               d["lag_cum"], d["read_month_new"], d["lag_new"],
                                               f"{d.get('cum_at_read_pct', float('nan')):.4f}"]))
    (C.RES / "reps1000.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    reps = {"lag_cum": lag_stats([d["lag_cum"] for d in per]), "lag_new": lag_stats([d["lag_new"] for d in per])}
    cr = np.array([d["cum_at_read_pct"] for d in per if "cum_at_read_pct" in d])
    reps["cum_at_read_pct"] = {"q10": C.first_ge(cr, 0.1), "q50": C.first_ge(cr, 0.5), "q90": C.first_ge(cr, 0.9)}
    nr = np.array([d["new_at_read_pct_of_peak"] for d in per if "new_at_read_pct_of_peak" in d])
    reps["new_at_read_pct_of_peak"] = {"q10": C.first_ge(nr, 0.1), "q50": C.first_ge(nr, 0.5), "q90": C.first_ge(nr, 0.9)}
    ts = np.array([d["truth_start_month"] for d in per])
    reps["truth_start_month"] = {"q10": C.first_ge(ts, 0.1), "q50": C.first_ge(ts, 0.5), "q90": C.first_ge(ts, 0.9),
                                 "min": int(ts.min()), "max": int(ts.max())}
    lc = [d["lag_cum"] for d in per]
    reps["lag_cum_hist"] = {str(k): int(sum(1 for x in lc if x == k)) for k in sorted(set(x for x in lc if x is not None))}
    ln = [d["lag_new"] for d in per]
    reps["lag_new_hist"] = {str(k): int(sum(1 for x in ln if x == k)) for k in sorted(set(x for x in ln if x is not None))}

    # 読み方を変えた確かめ（線の長さ×角度、図の横÷縦）
    grid = []
    rows = ["L_months,threshold_deg,aspect,expected_read_month,expected_lag,reps_lag_q10,reps_lag_q50,reps_lag_q90,reps_not_read,reps_lag_lt0_pct"]
    combos = [(L, th, ASP0) for L in LS for th in THS] + [(L0, TH0, a) for a in ASPS if a != ASP0]
    for L, th, asp in combos:
        er = read_cum(ecum, L, th, asp)
        lags = []
        for (n, c), d in zip(P, per):
            rm = read_cum(c, L, th, asp)
            lags.append(None if rm is None else rm - d["truth_start_month"])
        s = lag_stats(lags)
        g = {"L": L, "th": th, "aspect": asp, "expected_read_month": er,
             "expected_lag": None if er is None else er - E["truth_start_month"], **s}
        grid.append(g)
        rows.append(",".join(str(x) for x in [L, th, asp, er, g["expected_lag"], s.get("q10"), s.get("q50"), s.get("q90"),
                                               s["n_not_read"], s.get("share_lt0_pct")]))
    (C.RES / "robust_rules.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 広がり方の値を変えた確かめ（既定の読み方。1,000回は同じ生成器で続けて作る）
    prm = []
    for name, a, b in PARAMS:
        _, n2, c2 = C.expected_path(a=a, b=b)
        e1 = one_path(n2, c2)
        pp = [C.gen_path(rng, a=a, b=b) for _ in range(C.REPS)]
        q = [one_path(p[2].astype(float), p[3].astype(float)) for p in pp]
        s = lag_stats([d["lag_cum"] for d in q])
        cr2 = np.array([d["cum_at_read_pct"] for d in q if "cum_at_read_pct" in d])
        prm.append({"name": name, "a": a, "b": b, "expected_truth_start": e1["truth_start_month"],
                    "expected_read_month": e1["read_month_cum"], "expected_lag": e1["lag_cum"],
                    "expected_cum_at_read_pct": e1.get("cum_at_read_pct"), "reps_cum_at_read_q50": C.first_ge(cr2, 0.5), **s})

    out = {"field_check": chk, "expected": E, "field": F, "reps1000": reps, "robust_rules": grid, "robust_params": prm}
    C.dump_json(out, "a1739_main.json")

    # 図1：場の道の新規と、読めた月に描いた累積の図
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    t = np.arange(1, 31)
    ax1.bar(t, fnew[1:31], color=C.LIGHT, edgecolor=C.BLUE, lw=0.5)
    ax1.axvline(F["truth_start_month"], color=C.ORANGE, lw=1.6)
    ax1.text(F["truth_start_month"] + 0.4, fnew.max() * 1.02, f"新規が減りはじめた月\n{F['truth_start_month']}か月目", color=C.ORANGE, fontsize=9, va="bottom", bbox=dict(fc="white", ec="none", pad=1))
    ax1.axvline(F["read_month_cum"], color=C.INK, lw=1.2, ls="--")
    ax1.text(F["read_month_cum"] + 0.4, fnew.max() * 0.75, f"累積だけで\n読めた月\n{F['read_month_cum']}か月目", color=C.INK, fontsize=9)
    ax1.set_ylim(0, fnew.max() * 1.25)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.set_xlabel("か月目"); ax1.set_ylabel("月の新規（人）"); ax1.set_title("月ごとの新規（場の道）", fontsize=12)
    m = F["read_month_cum"]; c = fcum.astype(float)
    tt = np.arange(1, m + 1)
    ax2.plot(tt, c[1:m + 1], color=C.BLUE, lw=2)
    ax2.plot([m - 6, m - 3], [c[m - 6], c[m - 3]], color=C.GRAY, lw=4, alpha=0.8, label=f"その前の3か月の線 {F['angle_prev_at_read']:.1f}度")
    ax2.plot([m - 3, m], [c[m - 3], c[m]], color=C.ORANGE, lw=4, alpha=0.9, label=f"直近3か月の線 {F['angle_last_at_read']:.1f}度")
    ax2.set_xticks(range(1, m + 1, 4)); ax2.set_xlim(1, m); ax2.set_ylim(0, 1.05 * c[m]); ax2.set_box_aspect(1 / 1.6)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.set_xlabel("か月目"); ax2.set_ylabel("会員の累積（人）")
    ax2.set_title(f"{m}か月目に描いた累積の図（線が10度以上寝た）", fontsize=12)
    ax2.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.suptitle(f"新規は{F['truth_start_month']}か月目から減っているが、累積の図で線が寝たと読めたのは{m}か月目（場の道）", fontsize=13)
    fig.tight_layout()
    C.save(fig, "a1739_new_vs_cum_chart.png", SRC_TXT)

    # 図2：1,000回の遅れ
    ks = sorted(set(int(k) for k in reps["lag_cum_hist"]) | set(int(k) for k in reps["lag_new_hist"]))
    x = np.arange(min(ks), max(ks) + 1)
    hc = [reps["lag_cum_hist"].get(str(k), 0) for k in x]; hn = [reps["lag_new_hist"].get(str(k), 0) for k in x]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar(x - 0.2, hc, width=0.4, color=C.ORANGE, label="累積の図の線の角度で読む（3か月の線、10度）")
    ax.bar(x + 0.2, hn, width=0.4, color=C.BLUE, label="月の新規で読む（2か月続けて減った）")
    ax.set_xticks(x); ax.set_ylim(0, max(hc + hn) * 1.15)
    ax.axvline(0, color=C.GRAY, lw=1, ls=":")
    ax.set_xlabel("読んだ月−新規が本当に減りはじめた月（か月）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("累積の図で読むと、1,000回のどれも数か月遅れる")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    C.save(fig, "a1739_lag_hist.png", SRC_TXT)

    # 図3：読み方・広がり方を変えた確かめ（遅れの50%点）
    def lab(g):
        base = f"{g['L']}か月の線・{g['th']:.0f}度" + ("を超えて" if g["th"] == 0 else "以上")
        if g["aspect"] != ASP0:
            base += f"・横÷縦{g['aspect']}"
        return base
    items = [(lab(g), g, C.ORANGE if (g["L"], g["th"], g["aspect"]) == (L0, TH0, ASP0) else C.GRAY) for g in grid] + \
            [(f"{p['name']}（3か月の線・10度以上）", p, C.BLUE) for p in prm]
    fig, ax = plt.subplots(figsize=(9.5, 7))
    yy = np.arange(len(items))[::-1]
    xmax = max(g.get("q50") or 0 for _, g, _ in items) * 1.3
    for yi, (lb, g, col) in zip(yy, items):
        v = g.get("q50")
        if g["n_read"] == 0:
            ax.text(0.1, yi, "1,000回とも60か月目まで読めない", va="center", fontsize=8.5, color=C.GRAY)
            continue
        ax.barh(yi, v, color=col, height=0.6)
        note = f"{v:.0f}か月" + (f"（{g['n_not_read']}回は読めない）" if g["n_not_read"] else "")
        ax.text(v + 0.1, yi, note, va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([it[0] for it in items], fontsize=8.5); ax.set_xlim(0, xmax)
    ax.set_xlabel("遅れの50%点（か月、1,000回。読めた回だけ）")
    ax.set_title("読み方（灰）や広がり方の値（青）を変えた遅れ。橙が既定", fontsize=12)
    C.save(fig, "a1739_robust_lag.png", SRC_TXT)

    print(f"done {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
