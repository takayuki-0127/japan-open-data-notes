"""2360 組の間隔を10分にすると、後ろの組の速い人が前の組の遅い人に追いつき始めるのは何km地点からなのか？
企画130の共通の場（場の種2349）。3組・10分おき・速い組から・人数を均等。
追いつき始める地点＝組1の人が組0の人を（組2の人が組1の人を）初めて追い越した位置（km）。
区間の中は速さが一定なので、区間の入口と出口の時刻の差から位置を直線で出す（狭い区間の中では起きない）。"""
import json, time
import numpy as np
from common import *

NO = 2360
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の走る催し、共通の場（3,000人・200回、乱数 seed 2349）"
PAIRS = ((1, 0), (2, 1))          # （後ろの組, 前の組）


def summ(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:                       # 200回とも10km までに起きなかった
        return {"mean": None, "q10": None, "q50": None, "q90": None, "min": None, "max": None, "n": 0}
    return {"mean": float(x.mean()), "q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9)),
            "min": float(x.min()), "max": float(x.max()), "n": int(len(x))}


def first_catch(T, g, p, gl, ge):
    """組 gl の人が組 ge の人を初めて追い越した位置（km）と、その2人の本当の速さ（分/km）。10km までに起きなければ nan"""
    later, earlier = np.where(g == gl)[0], np.where(g == ge)[0]
    for k in range(KM):
        if k == NARROW_KM:
            continue
        # 出口で前の組の誰かより前に出うる人だけに絞る（入れかわる2人は必ずこの中にいるので、結果は絞らないときと同じ）
        L = later[T[later, k + 1] < T[earlier, k + 1].max()]
        E = earlier[T[earlier, k + 1] > T[later, k + 1].min()]
        if len(L) == 0 or len(E) == 0:
            continue
        A0 = T[L, k][:, None] - T[E, k][None, :]                    # 正なら後ろの組の人がまだ後ろ
        A1 = T[L, k + 1][:, None] - T[E, k + 1][None, :]
        msk = (A0 > 0) & (A1 < 0)
        if msk.any():
            x = np.full(A0.shape, np.inf)
            x[msk] = k + A0[msk] / (A0[msk] - A1[msk])
            i, j = np.unravel_index(np.argmin(x), x.shape)
            return float(x[i, j]), float(p[L[i]]), float(p[E[j]])
    return np.nan, np.nan, np.nan


def formula_catch(t0, g, p, gl, ge):
    """比べる式：1kmごとの振れと狭い区間を除き、自分の速さ p 一定で走ると置いたときの、いちばん手前の追いつく位置（km）"""
    later, earlier = np.where(g == gl)[0], np.where(g == ge)[0]
    dt = t0[later][:, None] - t0[earlier][None, :]                  # 秒（後ろの組の方が後に線を越える）
    dp = (p[earlier][None, :] - p[later][:, None]) * 60.0           # 1kmあたりの秒の差（正なら後ろの人が速い）
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(dp > 0, dt / dp, np.inf)
    v = float(x.min())
    return v if v <= KM else np.nan


def run(field, interval_min=10.0, use_true_pace=False):
    res = {pr: {"x": [], "pc": [], "pe": [], "f": []} for pr in PAIRS}
    for z, e, u, w in field:
        s = simulate(z, e, u, w, groups=3, interval_min=interval_min, fast_first=True, use_true_pace=use_true_pace)
        for gl, ge in PAIRS:
            x, pc, pe = first_catch(s["T"], s["g"], s["p"], gl, ge)
            r = res[(gl, ge)]
            r["x"].append(x); r["pc"].append(pc); r["pe"].append(pe)
            r["f"].append(formula_catch(s["t0"], s["g"], s["p"], gl, ge))
    return {pr: {k: np.array(v) for k, v in d.items()} for pr, d in res.items()}


def row(name, r, interval_min, true_pace=False):
    out = {"variant": name, "interval_min": interval_min, "true_pace": true_pace}
    for gl, ge in PAIRS:
        d = r[(gl, ge)]; s = summ(d["x"]); key = f"g{gl}_on_g{ge}"
        out[f"{key}_mean_km"] = s["mean"]; out[f"{key}_q10_km"] = s["q10"]; out[f"{key}_q90_km"] = s["q90"]
        out[f"{key}_not_caught"] = int(np.isnan(d["x"]).sum())
        fx = d["f"]
        out[f"{key}_formula_mean_km"] = float(np.nanmean(fx)) if (~np.isnan(fx)).any() else None
        out[f"{key}_formula_not_within_10km"] = int(np.isnan(fx).sum())
    return out


def main():
    t0 = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", round(time.time() - t0, 1))
    field = list(iter_field())

    # ---- 主な数え：3組・10分おき ----
    rm = run(field, 10.0)
    main_ = {}
    for gl, ge in PAIRS:
        d = rm[(gl, ge)]; x = d["x"]
        main_[f"g{gl}_on_g{ge}"] = {
            "catch_km": summ(x), "not_caught": int(np.isnan(x).sum()),
            "formula_km": summ(d["f"]), "formula_not_within_10km": int(np.isnan(d["f"]).sum()),
            "sim_minus_formula_km": summ(x - d["f"]),
            "catcher_true_pace": summ(d["pc"]), "caught_true_pace": summ(d["pe"]),
            "share_in_km_pct": {f"{k}-{k + 1}": float(100 * np.mean((x >= k) & (x < k + 1))) for k in range(KM)},
            "share_just_after_narrow_5_to_5.1_pct": float(100 * np.mean((x >= 5) & (x < 5.1)))}
    main_["events"] = EVENTS
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [row("3組・10分おき（主な数え）", rm, 10.0)]
    by_iv = {10.0: rm}
    for iv in (5.0, 7.5, 15.0):
        by_iv[iv] = run(field, iv); rob.append(row(f"3組・{iv:g}分おき", by_iv[iv], iv)); print(iv, round(time.time() - t0, 1))
    rt = run(field, 10.0, use_true_pace=True)
    rob.append(row("3組・10分おき・申し込みの誤差0（本当の速さで分ける）", rt, 10.0, True)); print("true", round(time.time() - t0, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        rob.append(row(f"場の種{sd}（3組・10分おき）", run(f2, 10.0), 10.0)); print(sd, round(time.time() - t0, 1))
        del f2
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rob:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(DATA / "catch_km_by_event.csv", "w", encoding="utf-8") as f:
        f.write("event,g1_on_g0_km,g1_on_g0_formula_km,g2_on_g1_km,g2_on_g1_formula_km\n")
        a, b = rm[(1, 0)], rm[(2, 1)]
        for i in range(EVENTS):
            f.write(f"{i + 1},{a['x'][i]:.6f},{a['f'][i]:.6f},{b['x'][i]:.6f},{b['f'][i]:.6f}\n")

    # ---- 図1：追いつき始める位置の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bins = np.arange(0, 7.01, 0.2)
    ax.axvspan(NARROW_KM, NARROW_KM + 1, color=LIGHT, alpha=0.35, lw=0)
    ax.text(NARROW_KM + 0.5, 0.97, "狭い区間\n（中では\n追い越せない）", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK)
    ax.hist(rm[(1, 0)]["x"], bins=bins, color=BLUE, alpha=0.85, label="組1が組0に")
    ax.hist(rm[(2, 1)]["x"], bins=bins, color=ORANGE, alpha=0.75, label="組2が組1に")
    ax.set_xlim(0, 7); ax.set_xlabel("初めて追い越した位置（km）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("3組・10分おき：後ろの組が前の組に追いつき始める位置")
    save(fig, f"a{NO}_catch_hist.png", SRC + "。0.2km ごとの回の数")

    # ---- 図2：間隔と追いつき始める位置 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ivs = [5.0, 7.5, 10.0, 15.0]
    for (gl, ge), c, off, lab in (((1, 0), BLUE, -0.12, "組1が組0に"), ((2, 1), ORANGE, 0.12, "組2が組1に")):
        mm, lo, hi, fm = [], [], [], []
        for iv in ivs:
            s = summ(by_iv[iv][(gl, ge)]["x"]); mm.append(s["mean"]); lo.append(s["mean"] - s["q10"]); hi.append(s["q90"] - s["mean"])
            fm.append(float(np.nanmean(by_iv[iv][(gl, ge)]["f"])))
        xs = np.array(ivs) + off
        ax.errorbar(xs, mm, yerr=[lo, hi], fmt="o", color=c, capsize=3, label=f"{lab}（平均と10%〜90%点）")
        ax.plot(xs, fm, "x", color=c, ms=7, mew=1.6, label=f"{lab}：式（速さ一定と置く）")
        for xv, yv in zip(xs, mm):
            ax.text(xv + (0.25 if off > 0 else -0.25), yv, f"{round_half_up(yv, 3):.3f}", ha="left" if off > 0 else "right", va="center", fontsize=7.5, color=c)
    ax.axhspan(NARROW_KM, NARROW_KM + 1, color=LIGHT, alpha=0.3, lw=0)
    ax.set_xticks(ivs); ax.set_xticklabels([f"{v:g}分" for v in ivs])
    ax.set_xlabel("組の間隔"); ax.set_ylabel("初めて追い越した位置（km）"); ax.set_ylim(0, KM)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("間隔を広げるほど、追いつき始める位置は先へ動く")
    save(fig, f"a{NO}_by_interval.png", SRC + "。200回。帯は狭い区間（4〜5km）")

    # ---- 図3：シミュレーションと式、本当の速さで分けた場合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    cats = ["シミュレーション\n（申し込みの速さで分ける）", "式\n（速さ一定と置く）", "シミュレーション\n（本当の速さで分ける）"]
    x = np.arange(3); wdt = 0.36
    for (gl, ge), c, sgn, lab in (((1, 0), BLUE, -1, "組1が組0に"), ((2, 1), ORANGE, 1, "組2が組1に")):
        v = [float(np.nanmean(rm[(gl, ge)]["x"])), float(np.nanmean(rm[(gl, ge)]["f"]))]
        ax.bar(x[:2] + sgn * wdt / 2, v, wdt, color=c, label=lab)
        for xi, vv in zip(x[:2], v):
            ax.text(xi + sgn * wdt / 2, vv + 0.08, f"{round_half_up(vv, 3):.3f}", ha="center", fontsize=8.5)
    n_t = [int((~np.isnan(rt[pr]["x"])).sum()) for pr in PAIRS]
    ax.text(2, 1.0, f"10km までに追いついた回\n組1→組0：{n_t[0]}回\n組2→組1：{n_t[1]}回\n（200回のうち）",
            ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("初めて追い越した位置（km、200回の平均）"); ax.set_ylim(0, 5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("3組・10分おき：式との比べと、本当の速さで分けた場合")
    save(fig, f"a{NO}_compare.png", SRC + "。式は1kmごとの振れと狭い区間を除いたもの")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
