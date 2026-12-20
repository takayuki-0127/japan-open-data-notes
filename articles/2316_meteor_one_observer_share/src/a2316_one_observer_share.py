"""2316 1人で数えると、空全体に流れた数の何割を数えるのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組＝10,000夜）の流れ星をそのまま使い、全夜を見える限界6.5等・雲なしにそろえ、
1人の記録（0番目の人：方位0度・高さ50度を向く）÷空全体の見える数（群れの星だけ）を数える。
比べる式：coverage_one()（見つける確率を空全体で平均した値）。
確かめ：向く高さ30・70・90度、中心の確率0.8、確率が平らな範囲を20度・40度（60度で0は同じ）、10人それぞれ（方位36×j度）。
共通の場の確かめの値も流して照らし合わせる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, seen_matrix, detect_prob, field_check, coverage_one, q_inv, FIELD_EXPECTED, N_OBS,
                    ALT_MIN_DEG, OBS_ALT_DEG, P_CENTER, D_FLAT, D_ZERO, LM_REF, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2316、場の乱数 seed 2313）"
# (名前, 向く高さ, 中心の確率, 平らな範囲) すべて0番目の人（方位0度、u_obs の列0）
VARIANTS = [("base", 50.0, P_CENTER, D_FLAT), ("alt30", 30.0, P_CENTER, D_FLAT), ("alt70", 70.0, P_CENTER, D_FLAT),
            ("alt90", 90.0, P_CENTER, D_FLAT), ("p08", 50.0, 0.8, D_FLAT), ("flat20", 50.0, P_CENTER, 20.0),
            ("flat40", 50.0, P_CENTER, 40.0)]
VNAME = {"base": "高さ50度・0.9・30度まで平ら（共通の場）", "alt30": "向く高さ30度", "alt70": "向く高さ70度", "alt90": "向く高さ90度（真上）",
         "p08": "中心の確率0.8", "flat20": "平らな範囲20度", "flat40": "平らな範囲40度"}


def L(x, nd):
    """図の数字：四捨五入（round half up）で丸めて書く"""
    return f"{round_half_up(x, nd):.{nd}f}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def coverage(obs_alt, p0, d_flat, n=2000):
    """式（数値積分）：common.coverage_one と同じ格子で、中心の確率・平らな範囲も変えられるもの"""
    s_lo = np.sin(np.radians(ALT_MIN_DEG))
    s = s_lo + (1 - s_lo) * (np.arange(n) + 0.5) / n
    az = 360.0 * (np.arange(n) + 0.5) / n
    S, AZ = np.meshgrid(s, az, indexing="ij")
    return float(detect_prob(np.degrees(np.arcsin(S)), AZ, 0.0, obs_alt, p0, d_flat, D_ZERO).mean())


def main():
    t0 = time.time()
    raw = {}
    got = field_check(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED, "raw": raw}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    sky_n, var_n, obs_n, sky_h, one_h = [], [], [], [], []
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            vis = (nt["mag"] <= LM_REF) & nt["shower"]
            hr = (nt["minute"] // 60).astype(int)
            cnt = []
            for name, a, p0, df in VARIANTS:
                s = vis & (nt["u_obs"][:, 0] < detect_prob(nt["alt"], nt["az"], 0.0, a, p0, df, D_ZERO))
                cnt.append(int(s.sum()))
                if name == "base":
                    s_base = s
            obs = [int((vis & (nt["u_obs"][:, j] < detect_prob(nt["alt"], nt["az"], 36.0 * j, OBS_ALT_DEG))).sum())
                   for j in range(N_OBS)]
            if r == 0:
                v, sn = seen_matrix(nt, LM_REF, 0.0)
                assert int((v & nt["shower"]).sum()) == int(vis.sum())
                assert [int((sn[:, j] & nt["shower"]).sum()) for j in range(N_OBS)] == obs and obs[0] == cnt[0]
            sky_n.append(int(vis.sum())); var_n.append(cnt); obs_n.append(obs)
            sky_h.append(np.bincount(hr[vis], minlength=8)[:8]); one_h.append(np.bincount(hr[s_base], minlength=8)[:8])
    print("field", round(time.time() - t0, 1))
    sky_n, var_n, obs_n = np.array(sky_n), np.array(var_n), np.array(obs_n)
    sky_h, one_h = np.array(sky_h).ravel(), np.array(one_h).ravel()

    f_base = coverage_one()
    rows = []
    for i, (name, a, p0, df) in enumerate(VARIANTS):
        f = coverage(a, p0, df)
        rows.append({"variant": name, "obs_alt_deg": a, "p_center": p0, "d_flat_deg": df,
                     "share_sim_pct": float(100 * var_n[:, i].sum() / sky_n.sum()), "share_formula_pct": 100 * f,
                     "one_mean_night": float(var_n[:, i].mean())})
    per_night = var_n[:, 0] / sky_n
    okh = sky_h >= 20
    per_hour = one_h[okh] / sky_h[okh]
    out["main"] = {
        "runs": 1000, "nights": int(len(sky_n)), "lm": LM_REF, "cloud": 0.0,
        "sky_mean_night": float(sky_n.mean()), "one_mean_night": float(var_n[:, 0].mean()),
        "share_pct": float(100 * var_n[:, 0].sum() / sky_n.sum()),
        "coverage_one_formula_pct": 100 * f_base, "coverage_check_same_grid": coverage(OBS_ALT_DEG, P_CENTER, D_FLAT) == f_base,
        "times_to_sky": float(sky_n.sum() / var_n[:, 0].sum()), "times_to_sky_formula": 1 / f_base,
        "per_night_share_pct": summ(100 * per_night),
        "per_hour_share_pct_sky_ge20": {"n_hours": int(okh.sum()), **summ(100 * per_hour)},
    }
    out["variants"] = rows
    out["by_observer"] = [{"observer": j, "az_deg": 36.0 * j, "share_sim_pct": float(100 * obs_n[:, j].sum() / sky_n.sum())}
                          for j in range(N_OBS)]
    sh_obs = [o["share_sim_pct"] for o in out["by_observer"]]
    out["by_observer_range_pct"] = [float(min(sh_obs)), float(max(sh_obs))]

    with open(RES / "a2316_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", rows)
    wcsv(RES / "by_observer.csv", out["by_observer"])
    with open(DATA / "nights_share.csv", "w", encoding="utf-8") as f:
        f.write("run,night,sky_visible,one_observer\n")
        for i in range(len(sky_n)):
            f.write(f"{i // 10 + 1},{i % 10 + 1},{sky_n[i]},{var_n[i, 0]}\n")

    # ---- 図1：向く高さと割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    aa = np.arange(20, 91, 5)
    ax.plot(aa, [100 * coverage(a, P_CENTER, D_FLAT, n=600) for a in aa], color=INK, lw=1.3, label="式：見つける確率を空全体で平均")
    al = [r for r in rows if r["variant"] in ("alt30", "base", "alt70", "alt90")]
    al.sort(key=lambda r: r["obs_alt_deg"])
    ax.plot([r["obs_alt_deg"] for r in al], [r["share_sim_pct"] for r in al], "o", color=ORANGE, ms=7,
            label="1人の記録÷空全体の見える数（10,000夜）")
    for r in al:
        ax.text(r["obs_alt_deg"], r["share_sim_pct"] - 2.6, f"{L(r['share_sim_pct'], 2)}%", ha="center", fontsize=8.5)
    ax.set_xlabel("1人が向く高さ（度）"); ax.set_ylabel("空全体の見える数のうち数えた割合（%）")
    ax.set_ylim(0, 40); ax.set_xlim(15, 95)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("1人が数えるのは空全体の約3割")
    save(fig, "a2316_share_by_obs_alt.png", SRC + "。全夜6.5等・雲なし、群れの星だけ")

    # ---- 図2：夜ごと・1時間ごとの割合の散らばり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.arange(0, 70.001, 2)
    axes[0].hist(100 * per_night, bins=bins, color=ORANGE, alpha=0.85)
    axes[1].hist(100 * per_hour, bins=bins, color=BLUE, alpha=0.85)
    for ax, tt in [(axes[0], "1夜ずつ（10,000夜）"), (axes[1], f"1時間ずつ（空全体で20個以上の{int(okh.sum()):,}時間）")]:
        top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top)
        ax.axvline(100 * f_base, color=INK, lw=1.2, ls="--")
        ax.text(100 * f_base + 1, top * 0.95, f"式 {L(100 * f_base, 2)}%", fontsize=8.5, va="top")
        ax.set_xlabel("1人の記録÷空全体の見える数（%）"); ax.set_title(tt, fontsize=11.5); ax.set_xlim(0, 70)
    axes[0].set_ylabel("夜の数"); axes[1].set_ylabel("時間の数")
    save(fig, "a2316_share_spread.png", SRC + "。全夜6.5等・雲なし")

    # ---- 図3：見つける確率の形を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vv = [r for r in rows if r["variant"] in ("base", "p08", "flat20", "flat40")]
    x = np.arange(len(vv))
    ax.bar(x, [r["share_sim_pct"] for r in vv], 0.55, color=[ORANGE, LIGHT, LIGHT, LIGHT], label="シミュレーション（10,000夜）")
    ax.plot(x, [r["share_formula_pct"] for r in vv], "o", color=INK, ms=5, label="式")
    for xi, r in zip(x, vv):
        ax.text(xi, r["share_sim_pct"] + 1.3, f"{L(r['share_sim_pct'], 2)}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([VNAME[r["variant"]].replace("・0.9", "\n0.9") for r in vv], fontsize=8.5)
    ax.set_ylabel("空全体の見える数のうち数えた割合（%）"); ax.set_ylim(0, 48)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("割合は、置いた見つける確率の形でそのまま動く")
    save(fig, "a2316_detect_shape.png", SRC + "。見つける確率は作成者が置いた形（60度で0）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
