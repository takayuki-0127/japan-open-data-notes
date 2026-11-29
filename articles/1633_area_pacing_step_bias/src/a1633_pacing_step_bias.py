"""A1633 歩幅で長さを測ると、1歩ごとの振れは歩数が増えると割合で小さくなるのに、
歩幅の思い込みの偏りはなぜ残り、面積ではどれだけになるのか。
企画70の共通の場（区画群A：架空の展示会の区画40個、床B：架空の店の L 字の床 96㎡、歩幅の置き方）。seed 1633"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1633
SRC = "出典：架空の展示会の区画40個と架空の店の床（作成者が置いた本当の寸法と歩幅の乱数、seed 1633）"
STEP = 0.70       # 本当の歩幅（m）
STEP_SD = 0.04    # 1歩ごとの振れ（m）
BELIEF = 0.75     # 測る人の思い込みの歩幅（m）
LENGTHS = [3.0, 4.0, 6.0, 9.0, 12.0, 30.0, 100.0]
N_REP = 100_000
rng = np.random.default_rng(SEED)


def make_booths(rng):
    w = rng.integers(30, 61, 40) / 10.0   # 間口 3.0〜6.0m（0.1m 刻み）
    d = rng.integers(30, 41, 40) / 10.0   # 奥行き 3.0〜4.0m（0.1m 刻み）
    return pd.DataFrame({"booth": [f"A{i:02d}" for i in range(1, 41)], "width_m": w, "depth_m": d,
                         "area_m2": np.round(w * d, 4)})


def pace(L, rng, n, step=STEP, sd=STEP_SD, whole=False):
    """長さ L を歩いて数えた歩数。基本（whole=False）：最後の1歩の途中までを割合で数える（端数まで数える）。
    whole=True：終わりにいちばん近い1歩で止めて整数で数える（確かめ）"""
    m = int(np.ceil(L / step * 1.4)) + 8
    x = rng.normal(step, sd, (n, m))
    S = np.cumsum(x, axis=1)
    k = (S <= L).sum(axis=1)                       # S_k <= L < S_{k+1} となる k
    Sk = np.where(k > 0, S[np.arange(n), np.maximum(k - 1, 0)], 0.0)
    Sk1 = S[np.arange(n), k]
    if whole:
        return np.where(L - Sk < Sk1 - L, k, k + 1).astype(float)
    return k + (L - Sk) / (Sk1 - Sk)


def summ(est, true):
    e = (est / true - 1.0) * 100.0
    return {"mean_pct": round(float(e.mean()), 4), "sd_pct": round(float(e.std()), 4),
            "p10_pct": round(float(np.quantile(e, .1)), 4), "p90_pct": round(float(np.quantile(e, .9)), 4)}


def area_targets(bo, rng, n, belief, sd=STEP_SD, whole=False, calib=None):
    """代表の大きさの面積を歩いて出す。calib=(長さ, 回数)なら、その長さを歩いて歩幅を出し直してから使う"""
    if calib is None:
        b = np.full(n, belief)
    else:
        Lc, times = calib
        cnt = sum(pace(Lc, rng, n, STEP, sd, False) for _ in range(times))
        b = Lc * times / cnt
    P = lambda L: pace(L, rng, n, STEP, sd, whole) * b
    out = {}
    out["区画 3m×3m（9㎡）"] = summ(P(3.0) * P(3.0), 9.0)
    out["区画 6m×4m（24㎡）"] = summ(P(6.0) * P(4.0), 24.0)
    out["床B（L字 96㎡）"] = summ(P(12.0) * P(9.0) - P(4.0) * P(3.0), 96.0)
    tot = np.zeros(n)
    for W, D in zip(bo.width_m, bo.depth_m):
        tot += P(W) * P(D)
    out["区画40個の合計"] = summ(tot, float((bo.width_m * bo.depth_m).sum()))
    return out


def main():
    bo = make_booths(rng)
    bo.to_csv(DATA / "booths.csv", index=False)
    TOT = float((bo.width_m * bo.depth_m).sum())

    # 1) 長さごと：思い込み 0.75m（基本）と、本当の歩幅 0.70m を使った場合、整数で数える・端数まで数える
    rows = []
    for L in LENGTHS:
        n = N_REP if L <= 30 else 40_000
        cw = pace(L, rng, n, whole=True)
        cf = pace(L, rng, n, whole=False)
        r = {"length_m": L, "steps_frac_mean": round(float(cf.mean()), 3), "steps_whole_mean": round(float(cw.mean()), 3)}
        for tag, c in [("whole", cw), ("frac", cf)]:
            s75 = summ(c * BELIEF, L); s70 = summ(c * STEP, L)
            r.update({f"{tag}_b075_mean_pct": s75["mean_pct"], f"{tag}_b075_sd_pct": s75["sd_pct"],
                      f"{tag}_b070_mean_pct": s70["mean_pct"], f"{tag}_b070_sd_pct": s70["sd_pct"],
                      f"{tag}_b070_p10_pct": s70["p10_pct"], f"{tag}_b070_p90_pct": s70["p90_pct"]})
        r["formula_step_sd_pct"] = round(100 * STEP_SD / STEP / np.sqrt(L / STEP), 4)
        r["formula_count_sd_pct"] = round(100 * STEP / np.sqrt(12) / L, 4)
        rows.append(r)
    by_len = pd.DataFrame(rows)
    by_len.to_csv(RES / "by_length.csv", index=False)

    # 2) 面積：基本（思い込み0.75m、整数で数える）、本当の歩幅0.70mを使う、端数まで数える
    cases = [("思い込み0.75m・端数まで数える（基本）", BELIEF, False, None),
             ("本当の歩幅0.70m・端数まで数える", STEP, False, None),
             ("思い込み0.75m・整数の歩数で数える", BELIEF, True, None),
             ("20mを1回歩いて歩幅を出し直す", None, False, (20.0, 1)),
             ("20mを3回歩いて歩幅を出し直す", None, False, (20.0, 3))]
    arows = []
    for cname, b, whole, cal in cases:
        res = area_targets(bo, rng, 40_000, b, STEP_SD, whole, cal)
        for t, v in res.items():
            arows.append({"case": cname, "target": t, **v})
    area_tab = pd.DataFrame(arows)
    area_tab.to_csv(RES / "area_cases.csv", index=False)

    # 3) 確かめ：思い込み4通り×1歩の振れ3通り（端数まで数える）
    rob = []
    for b in [0.70, 0.72, 0.75, 0.80]:
        for sd in [0.02, 0.04, 0.08]:
            res = area_targets(bo, rng, 20_000, b, sd, False, None)
            L3 = summ(pace(3.0, rng, 20_000, STEP, sd) * b, 3.0)
            L30 = summ(pace(30.0, rng, 20_000, STEP, sd) * b, 30.0)
            rob.append({"belief_m": b, "step_sd_m": sd,
                        "len3_mean_pct": L3["mean_pct"], "len3_sd_pct": L3["sd_pct"],
                        "len30_mean_pct": L30["mean_pct"], "len30_sd_pct": L30["sd_pct"],
                        "b33_mean_pct": res["区画 3m×3m（9㎡）"]["mean_pct"], "b33_sd_pct": res["区画 3m×3m（9㎡）"]["sd_pct"],
                        "floorB_mean_pct": res["床B（L字 96㎡）"]["mean_pct"], "floorB_sd_pct": res["床B（L字 96㎡）"]["sd_pct"],
                        "total_mean_pct": res["区画40個の合計"]["mean_pct"], "total_sd_pct": res["区画40個の合計"]["sd_pct"],
                        "formula_area_bias_pct": round(((b / STEP) ** 2 - 1) * 100, 4)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # 1回分（data）：区画40個を思い込み0.75m・端数まで数えて歩いた結果
    cw = np.array([pace(W, rng, 1)[0] for W in bo.width_m]); cd = np.array([pace(D, rng, 1)[0] for D in bo.depth_m])
    one = bo.copy()
    one["steps_width"] = np.round(cw, 3); one["steps_depth"] = np.round(cd, 3)
    one["paced_area_m2"] = np.round(cw * BELIEF * cd * BELIEF, 4)
    one["err_pct"] = np.round((one.paced_area_m2 / one.area_m2 - 1) * 100, 4)
    one.to_csv(DATA / "paced_one.csv", index=False)

    out = {"booths": {"n": 40, "total_m2": round(TOT, 4)},
           "formula": {"length_bias_pct": round((BELIEF / STEP - 1) * 100, 4),
                       "area_bias_pct": round(((BELIEF / STEP) ** 2 - 1) * 100, 4),
                       "area_over_length": round(((BELIEF / STEP) ** 2 - 1) / (BELIEF / STEP - 1), 4),
                       "step_sd_rel_pct": round(100 * STEP_SD / STEP, 4)},
           "by_length": rows, "area": arows,
           "one_draw": {"err_min_pct": float(one.err_pct.min()), "err_max_pct": float(one.err_pct.max()),
                        "err_mean_pct": round(float(one.err_pct.mean()), 4),
                        "total_err_pct": round(float((one.paced_area_m2.sum() / TOT - 1) * 100), 4),
                        "booths_over_true": int((one.err_pct > 0).sum())},
           "robust": {"b33_mean_range_pct": [float(rob.b33_mean_pct.min()), float(rob.b33_mean_pct.max())],
                      "total_mean_range_pct": [float(rob.total_mean_pct.min()), float(rob.total_mean_pct.max())],
                      "total_sd_range_pct": [float(rob.total_sd_pct.min()), float(rob.total_sd_pct.max())]}}
    json.dump(out, open(RES / "a1633_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：長さごとの長さの誤差（偏りと振れ）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(LENGTHS))
    ax.errorbar(x - 0.1, by_len.frac_b075_mean_pct, yerr=by_len.frac_b075_sd_pct, fmt="o", color=ORANGE, capsize=3,
                label="思い込みの歩幅0.75mで掛ける（点は平均、線は±標準偏差）")
    ax.errorbar(x + 0.1, by_len.frac_b070_mean_pct, yerr=by_len.frac_b070_sd_pct, fmt="s", color=BLUE, capsize=3,
                label="本当の歩幅0.70mで掛けた場合")
    ax.axhline(0, color=GRAY, lw=.8); ax.axhline(out["formula"]["length_bias_pct"], color=ORANGE, lw=.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([f"{L:g}m" for L in LENGTHS])
    ax.set_xlabel("本当の長さ（歩数は最後の1歩の端数まで数える）"); ax.set_ylabel("長さの誤差（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.47))
    ax.set_title(f"長くなるほど振れは縮むが、+{out['formula']['length_bias_pct']}%（式）の偏りは残る", fontsize=12)
    save(fig, "a1633_by_length.png", SRC)

    # 図2：振れの分け方（本当の歩幅で掛けたときの標準偏差：整数の歩数と端数まで）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(x, by_len.frac_b070_sd_pct, "s-", color=BLUE, label="端数まで数える（基本：1歩ごとの振れだけ）")
    ax.plot(x, by_len.whole_b070_sd_pct, "o-", color=INK, label="整数の歩数で数える（確かめ）")
    ax.plot(x, by_len.formula_step_sd_pct, ":", color=BLUE, label="式：1歩の振れ5.714%÷√歩数")
    ax.set_xticks(x); ax.set_xticklabels([f"{L:g}m" for L in LENGTHS]); ax.set_ylim(0, None)
    ax.set_xlabel("本当の長さ"); ax.set_ylabel("長さの誤差の標準偏差（%）")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("振れは歩数の平方根で縮む。整数で数えると短い長さで刻みの分が足される", fontsize=11)
    save(fig, "a1633_spread.png", SRC)

    # 図3：面積の誤差（基本と出し直し）
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 4.2), sharey=True)
    cols = [ORANGE, BLUE, GREEN, INK]
    labs = ["思い込み\n0.75m", "本当の\n0.70m", "20m×1回\n出し直し", "20m×3回\n出し直し"]
    for ax, t in zip(axs, ["区画 3m×3m（9㎡）", "区画 6m×4m（24㎡）", "床B（L字 96㎡）", "区画40個の合計"]):
        g = area_tab[(area_tab.target == t) & (~area_tab.case.str.contains("整数"))].reset_index(drop=True)
        for i, r in g.iterrows():
            ax.plot([i, i], [r.p10_pct, r.p90_pct], color=cols[i], lw=3); ax.plot(i, r.mean_pct, "o", color=cols[i])
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=7.5); ax.set_title(t, fontsize=9.5)
    axs[0].set_ylabel("面積の誤差（%、点は平均・線は10〜90%）")
    base = area_tab[area_tab.case.str.contains("基本")].mean_pct
    fig.suptitle(f"思い込みの歩幅のままでは、どの大きさでも面積は平均+{base.min():.4f}〜+{base.max():.4f}%大きく出る", fontsize=11.5)
    save(fig, "a1633_area.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:5000]); print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
