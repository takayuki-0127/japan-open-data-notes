"""2267 来ない人の割合が日ごとに3〜15%と振れると、館内の人数の山は60日でどれだけ振れるのか？（時間指定の入場）

企画123の共通の場（場の種2265）の60日に、日ごとの来ない割合 p_d を当てる。
p_d＝np.random.default_rng(2267).uniform(0.03, 0.15, 60)（最初に60個まとめて引く）。来ないのは u[j] ＜ p_d（場の u をそのまま使う）。
日ごとの山（9:00〜17:30 の1分ごとの最大）の最小・最大・幅・標準偏差（60で割る）・10%点〜90%点を、8%固定（共通の場）と比べる。
確かめ：振れ幅を5〜11%・0〜20%（同じ60個の一様乱数 v を使い、p_d＝下の端＋幅×v）、p_d を別の種（1〜10）で引き直す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, field_check, q_inv, FIELD_EXPECTED, DAYS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2267）。架空の展示館、企画123の共通の場（場の種2265）、来ない割合の種2267"
SCENE_SEED = 2267


def spread(pk):
    pk = np.asarray(pk, dtype=float)
    return {"mean": float(pk.mean()), "min": float(pk.min()), "max": float(pk.max()), "range": float(pk.max() - pk.min()),
            "sd": float(pk.std()), "q10": float(q_inv(pk, 0.1)), "q90": float(q_inv(pk, 0.9)),
            "q90_minus_q10": float(q_inv(pk, 0.9) - q_inv(pk, 0.1))}


def peaks(field, p):
    """日ごとの来ない割合 p（長さ60、または数）で、日ごとの山と来た人"""
    pk, come = [], []
    for d, (u, za, zp, zr) in enumerate(field):
        pd = p if np.ndim(p) == 0 else float(p[d])
        q = build_day(u, za, zp, zr, noshow_p=pd)
        pk.append(int(count_inside(q["entry"], q["exit"]).max())); come.append(len(q["j"]))
    return np.array(pk), np.array(come)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED,
                           "n_items": len(FIELD_EXPECTED)}}
    field = list(iter_field())

    p_d = np.random.default_rng(SCENE_SEED).uniform(0.03, 0.15, DAYS)
    v = np.random.default_rng(SCENE_SEED).random(DAYS)
    same_v = bool(np.array_equal(p_d, 0.03 + 0.12 * v))     # uniform(a, b) が a＋(b−a)×random と同じことの確かめ

    pk_s, come_s = peaks(field, p_d)
    pk_b, come_b = peaks(field, 0.08)
    s, b = spread(pk_s), spread(pk_b)
    out["main"] = {
        "p_d_first3": [float(x) for x in p_d[:3]], "p_d_mean": float(p_d.mean()), "p_d_min": float(p_d.min()),
        "p_d_max": float(p_d.max()),
        "swing": s, "fixed_8pct": b,
        "range_ratio_swing_over_fixed": s["range"] / b["range"], "sd_ratio_swing_over_fixed": s["sd"] / b["sd"],
        "corr_p_d_peak": float(np.corrcoef(p_d, pk_s)[0, 1]),
        "slope_peak_per_1pt_noshow": float(np.polyfit(100 * p_d, pk_s, 1)[0]),
        "come_swing": spread(come_s), "come_fixed": spread(come_b),
        "corr_p_d_come": float(np.corrcoef(p_d, come_s)[0, 1]),
        "days_peak_outside_fixed_range": int(((pk_s < b["min"]) | (pk_s > b["max"])).sum()),
        "uniform_equals_scaled_random": same_v,
    }
    print("main", round(time.time() - t0, 1))

    rob = [{"variant": "8%固定（共通の場）", "seed": "", "lo": 0.08, "hi": 0.08, **{k: b[k] for k in ("mean", "min", "max", "range", "sd")}},
           {"variant": "3〜15%（主な比べ、種2267）", "seed": "2267", "lo": 0.03, "hi": 0.15,
            **{k: s[k] for k in ("mean", "min", "max", "range", "sd")}}]
    for lo, hi in [(0.05, 0.11), (0.0, 0.20)]:
        a, _ = peaks(field, lo + (hi - lo) * v)
        sa = spread(a)
        rob.append({"variant": f"{100 * lo:g}〜{100 * hi:g}%（同じ v）", "seed": "2267", "lo": lo, "hi": hi,
                    **{k: sa[k] for k in ("mean", "min", "max", "range", "sd")}})
    other = []
    for sd in range(1, 11):
        a, _ = peaks(field, np.random.default_rng(sd).uniform(0.03, 0.15, DAYS))
        sa = spread(a)
        other.append(sa)
        rob.append({"variant": "3〜15%（別の種）", "seed": str(sd), "lo": 0.03, "hi": 0.15,
                    **{k: sa[k] for k in ("mean", "min", "max", "range", "sd")}})
    print("robust", round(time.time() - t0, 1))
    out["robust"] = rob
    out["robust_other_seeds_summary"] = {
        "seeds": "1〜10", "range_min": min(o["range"] for o in other), "range_max": max(o["range"] for o in other),
        "sd_min": min(o["sd"] for o in other), "sd_max": max(o["sd"] for o in other)}

    with open(RES / "a2267_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "daily_peak.csv", "w", encoding="utf-8") as f:
        f.write("day,noshow_p_d,peak_swing,come_swing,peak_fixed_8pct,come_fixed_8pct\n")
        for d in range(DAYS):
            f.write(f"{d + 1},{p_d[d]:.6f},{pk_s[d]},{come_s[d]},{pk_b[d]},{come_b[d]}\n")

    # ---- 図1：60日の山 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    dd = np.arange(1, DAYS + 1)
    ax.plot(dd, pk_s, "-o", color=BLUE, ms=3.5, lw=1.2, label="来ない割合が日ごとに3〜15%")
    ax.plot(dd, pk_b, "-o", color=GRAY, ms=3, lw=1.0, label="来ない割合8%固定")
    ax.axhspan(b["min"], b["max"], color=GRAY, alpha=0.12, lw=0)
    ax.set_xlim(0, DAYS + 1); ax.set_ylim(340, 440)
    ax.set_xlabel("日"); ax.set_ylabel("館内の人数の山（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title(f"山の幅：8%固定で{b['range']:.0f}人、3〜15%に振れると{s['range']:.0f}人")
    save(fig, "a2267_daily_peak.png", SRC + "。灰色の帯は8%固定の最小〜最大")

    # ---- 図2：来ない割合と山 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(100 * p_d, pk_s, color=BLUE, s=22)
    ax.set_xlabel("その日の来ない割合（%）"); ax.set_ylabel("その日の館内の人数の山（人）")
    ax.set_xlim(2, 16)
    ax.set_title(f"来ない割合が高い日ほど山は低い（相関 {out['main']['corr_p_d_peak']:.3f}）")
    save(fig, "a2267_noshow_vs_peak.png", SRC)

    # ---- 図3：振れ幅を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    sel = [rob[0], rob[2], rob[1], rob[3]]
    names = ["8%固定", "5〜11%", "3〜15%\n（主な比べ）", "0〜20%"]
    vals = [r["range"] for r in sel]; sds = [r["sd"] for r in sel]
    xx = np.arange(4)
    ax.bar(xx - 0.2, vals, 0.4, color=BLUE, label="幅（最大−最小）")
    ax.bar(xx + 0.2, sds, 0.4, color=ORANGE, label="標準偏差")
    for i in range(4):
        ax.text(i - 0.2, vals[i] + 1.5, f"{vals[i]:.0f}人", ha="center", fontsize=8.5)
        ax.text(i + 0.2, sds[i] + 1.5, f"{sds[i]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.2); ax.set_ylabel("60日の山の振れ（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("来ない割合の振れ幅が広いほど、山の振れも広い")
    save(fig, "a2267_robust.png", SRC + "。5〜11%・0〜20%は同じ60個の一様乱数を当てた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
