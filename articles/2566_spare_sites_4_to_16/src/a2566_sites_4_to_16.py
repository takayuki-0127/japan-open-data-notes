"""2566 拠点を4か所から16か所に増やすと、同じ足りない日2%に要る予備の合計は4倍になるのか、何倍で済むのか？（予備の置き分け）

企画148の共通の場（場の種2565）。どの拠点も平均1。1か所にまとめて受ける置き方で、受ける拠点を S01〜S04 の4か所と
S01〜S16 の16か所にする。S は式（common.need_S、m＝拠点の数×1）で決め、シミュレーション（360日を1,000回）で確かめる。
分けて置くなら拠点ごとの S（17個）は変わらないので、合計はちょうど拠点の数に比例する（作りどおり）。
場を作り直す確かめだけ make_demand(seed=256601〜256605) を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2566
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
CURVE_N = [1, 2, 4, 8, 12, 16, 32, 64]


def variant(name, lead=LEAD, target=TARGET):
    s4 = need_S(4 * MU, lead, REVIEW, target); s16 = need_S(16 * MU, lead, REVIEW, target)
    s1 = need_S(MU, lead, REVIEW, target)
    return {"variant": name, "lead": lead, "target_pct": target * 100, "S_pool4": s4, "S_pool16": s16,
            "ratio_16_over_4": s16 / s4, "S_site": s1, "S_sep4": 4 * s1, "S_sep16": 16 * s1, "ratio_sep": 4.0}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    kmean = float(protect().mean())
    S1 = need_S(MU)
    curve = []
    for n in range(1, 65):
        s = need_S(n * MU)
        row = {"n_sites": n, "S_pool": s, "S_sep": n * S1, "S_pool_per_site": s / n, "mean_need": n * MU * kmean,
               "buffer_pool": s - n * MU * kmean, "rate_formula_pct": 100 * short_rate(s, n * MU),
               "rate_sim_pct": None}
        if n <= N_SITES:
            sh = short_days(dem[:, :, :n].sum(axis=2), s)
            row["rate_sim_pct"] = 100 * float(sh.mean())
        curve.append(row)
    c = {r["n_sites"]: r for r in curve}
    main_ = {
        "S_site": S1, "protect_mean": kmean,
        "S_pool4": c[4]["S_pool"], "S_pool16": c[16]["S_pool"], "ratio_pool_16_over_4": c[16]["S_pool"] / c[4]["S_pool"],
        "S_sep4": c[4]["S_sep"], "S_sep16": c[16]["S_sep"], "ratio_sep_16_over_4": c[16]["S_sep"] / c[4]["S_sep"],
        "pool16_short_of_4x": 4 * c[4]["S_pool"] - c[16]["S_pool"],
        "mean_need4": c[4]["mean_need"], "mean_need16": c[16]["mean_need"],
        "buffer_pool4": c[4]["buffer_pool"], "buffer_pool16": c[16]["buffer_pool"],
        "buffer_ratio_16_over_4": c[16]["buffer_pool"] / c[4]["buffer_pool"],
        "rate_pool4_formula_pct": c[4]["rate_formula_pct"], "rate_pool16_formula_pct": c[16]["rate_formula_pct"],
        "rate_pool4_sim_pct": c[4]["rate_sim_pct"], "rate_pool16_sim_pct": c[16]["rate_sim_pct"],
        "rate_pool4_formula_S_minus1_pct": 100 * short_rate(c[4]["S_pool"] - 1, 4 * MU),
        "curve_S_pool": {str(n): c[n]["S_pool"] for n in CURVE_N},
    }
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    var = [variant("共通の場（届くまで5日・2%）"), variant("届くまで3日", lead=3), variant("届くまで10日", lead=10),
           variant("上限1%", target=0.01), variant("上限5%", target=0.05)]
    out["variants"] = var

    rs = []
    for kk in range(1, 6):
        d2 = make_demand(seed=NO * 100 + kk)
        a = short_days(d2[:, :, :4].sum(axis=2), c[4]["S_pool"]); b = short_days(d2.sum(axis=2), c[16]["S_pool"])
        rs.append({"seed": NO * 100 + kk, "rate_pool4_sim_pct": 100 * float(a.mean()), "rate_pool16_sim_pct": 100 * float(b.mean())})
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def fmt(v):
        if v is None:
            return ""
        return f"{v:.6f}" if isinstance(v, float) else str(v)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(fmt(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "reseed.csv", rs)
    wcsv(RES / "curve_points.csv", [c[n] for n in CURVE_N])
    wcsv(DATA / "pool_S_by_sites.csv", curve)

    # ---- 図1：受ける拠点の数と予備 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    n = np.array([r["n_sites"] for r in curve])
    ax.plot(n, n * S1, color=BLUE, lw=1.8, label=f"分けて置く（1拠点{S1}個×拠点の数）")
    ax.plot(n, [r["S_pool"] for r in curve], color=ORANGE, lw=2.2, label="1か所にまとめて受ける")
    ax.plot(n, c[4]["S_pool"] / 4 * n, color=GRAY, ls="--", lw=1, label="4か所でまとめた予備（57個）を拠点の数に比例させた線")
    for m in (4, 16):
        ax.plot(m, c[m]["S_pool"], "o", color=ORANGE, ms=6)
        ax.annotate(f"{m}か所：{c[m]['S_pool']}個", (m, c[m]["S_pool"]), xytext=(-10, 22), textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xlim(0, 66); ax.set_ylim(0, None)
    ax.set_xlabel("受ける拠点の数（どの拠点も1日平均1個）"); ax.set_ylabel("足りない日2%以下に要る予備（個）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("まとめて受けると、拠点の数に比例するより少なく済む")
    save(fig, f"a{NO}_pool_by_sites.png", SRC + "。S は式で決めた値（1〜64か所）")

    # ---- 図2：4か所→16か所の倍率（条件を変える） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(var))[::-1]
    ax.barh(y, [v["ratio_16_over_4"] for v in var], color=[ORANGE] + [LIGHT] * (len(var) - 1), height=0.6)
    for yi, v in zip(y, var):
        ax.text(0.08, yi, f"{v['ratio_16_over_4']:.4f}倍（{v['S_pool4']}→{v['S_pool16']}個）",
                va="center", fontsize=8.5, color=INK)
    ax.axvline(4, color=BLUE, lw=1.2, ls="--")
    ax.text(4.05, y[-1] - 0.45, "分けて置くと\nちょうど4倍", color=BLUE, fontsize=8.5, va="center")
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in var], fontsize=9)
    ax.set_ylim(-1.1, len(var) - 0.4)
    ax.set_xlim(0, 5.3); ax.set_xlabel("16か所でまとめた予備 ÷ 4か所でまとめた予備")
    ax.set_title("拠点の数を4倍にしても、まとめた予備は4倍に届かない")
    save(fig, f"a{NO}_ratio_variants.png", SRC + "。どれも式で決めた S")

    # ---- 図3：1拠点あたりの予備 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(S1, color=BLUE, lw=1.5, label=f"分けて置く（1拠点{S1}個）")
    ax.plot(n, [r["S_pool_per_site"] for r in curve], color=ORANGE, lw=2, label="まとめた予備 ÷ 受ける拠点の数")
    ax.axhline(kmean, color=GRAY, lw=1, ls=":", label=f"守る日数の要る数の平均（{kmean:g}個）")
    for m in (4, 16):
        ax.plot(m, c[m]["S_pool_per_site"], "o", color=ORANGE, ms=6)
        ax.annotate(f"{m}か所：{c[m]['S_pool_per_site']:.2f}個", (m, c[m]["S_pool_per_site"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 66); ax.set_ylim(0, 20)
    ax.set_xlabel("受ける拠点の数"); ax.set_ylabel("1拠点あたりの予備（個）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("1拠点あたりの予備は、受ける拠点が増えるほど下がる")
    save(fig, f"a{NO}_per_site.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
