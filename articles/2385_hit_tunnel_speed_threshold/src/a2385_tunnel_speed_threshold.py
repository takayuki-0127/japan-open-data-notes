"""2385 1秒に60回の刻みで、刻みの終わりの位置だけで確かめると、大きさ4の弾が厚さ10の壁をすり抜け始めるのは、
速さがいくつを超えたときなのか？（当たり判定）

企画133の共通の場（場の種2385、1,000面×2,000個）の乱数をそのまま使う。大きさ s＝4・厚さ w＝10 に置きかえ、
向き θ と位相は場のまま。速さを全部の弾で同じ値にして1ずつ上げ、200万個のうち1個でも見逃しが出る最小の整数の速さを探す。
比べる式：真っすぐ（θ＝0）なら 1刻みに進む距離 v/hz が w＋s を超えるとすり抜け得る → v＞(w＋s)×hz。
確かめ：θ＝0 に固定、大きさ2・10・20、厚さ5・20、1秒に30・120回。
この場面は場面の乱数を使わない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tick_times, slab_interval, detect, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2385
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の面、共通の場（1,000面×2,000個、乱数 seed 2385）"
S0, W0, HZ0 = 4.0, 10.0, 60


def miss(F, hz, v, s=S0, w=W0, theta=None):
    ticks, per = tick_times(hz)
    t_in, t_out, _ = slab_interval(F, per, s=s, v=float(v), w=w, theta=theta)
    found, _ = detect(t_in, t_out, ticks, "end")
    n = int((~found).sum())
    return n, 100.0 * n / found.size


def threshold(F, hz=HZ0, s=S0, w=W0, theta=None, span=12):
    """式の速さ (w+s)×hz の前後 span ずつを1ずつ調べ、見逃しが初めて出る整数の速さと、その前後の見逃しの数を返す"""
    vf = (w + s) * hz
    rows = []
    first = None
    for v in range(int(vf) - span, int(vf) + span + 1):
        n, p = miss(F, hz, v, s, w, theta)
        rows.append({"v": v, "miss_n": n, "miss_pct": p})
        if n > 0 and first is None:
            first = v
    return {"hz": hz, "s": s, "w": w, "theta": "場のまま" if theta is None else theta,
            "formula_v": vf, "first_v_with_miss": first,
            "miss_n_at_first": next(r["miss_n"] for r in rows if r["v"] == first) if first else None,
            "miss_n_at_formula": next(r["miss_n"] for r in rows if r["v"] == int(vf)),
            "scan": rows}


def formula_mean(F, hz, v, s=S0, w=W0, theta=None):
    """1個ずつの見逃しの確率 max(0, 1−(w+s)/(v·cosθ/hz)) の200万個の平均（%）"""
    th = F["theta"] if theta is None else theta
    vx = v * np.cos(np.deg2rad(th))
    p = np.maximum(0.0, 1.0 - (w + s) / (vx / hz))
    return 100.0 * float(np.mean(p))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    print("field", round(time.time() - t0, 1))

    # ---- 主な問い：大きさ4・厚さ10・60回のすり抜け始める速さ ----
    th_main = threshold(F)
    pts = []
    for v in (850, 900, 1000, 1200, 1680):
        n, p = miss(F, HZ0, v)
        pts.append({"v": v, "miss_n": n, "miss_pct": p, "formula_mean_pct": formula_mean(F, HZ0, v),
                    "formula_theta0_pct": 100.0 * max(0.0, 1 - (W0 + S0) * HZ0 / v)})
    n0, p0 = miss(F, HZ0, 900, theta=0.0)
    # 841 ですり抜けた弾の向き（|θ| の最大）
    ticks, per = tick_times(HZ0)
    t_in, t_out, _ = slab_interval(F, per, s=S0, v=float(th_main["first_v_with_miss"]), w=W0)
    f, _ = detect(t_in, t_out, ticks, "end")
    abs_th_missed = np.abs(F["theta"][~f])
    del t_in, t_out, f
    out["main"] = {"threshold": {k: v for k, v in th_main.items() if k != "scan"},
                   "move_per_tick_at_formula_v": th_main["formula_v"] / HZ0,
                   "first_miss_max_abs_theta_deg": float(abs_th_missed.max()),
                   "first_miss_cos_bound_deg": float(np.rad2deg(np.arccos(th_main["formula_v"] / th_main["first_v_with_miss"]))),
                   "points": pts,
                   "v900_theta0": {"miss_n": n0, "miss_pct": p0, "formula_pct": 100.0 * (1 - 840 / 900)}}
    print("main", round(time.time() - t0, 1))

    # ---- 速さごとの見逃しの割合（図1のもと） ----
    curve = []
    for v in range(800, 3001, 50):
        n, p = miss(F, HZ0, v)
        nz, pz = miss(F, HZ0, v, theta=0.0)
        curve.append({"v": v, "miss_pct": p, "formula_mean_pct": formula_mean(F, HZ0, v),
                      "miss_pct_theta0": pz, "formula_theta0_pct": 100.0 * max(0.0, 1 - (W0 + S0) * HZ0 / v)})
    print("curve", round(time.time() - t0, 1))

    # ---- 確かめ：置き方を変える ----
    variants = [("共通の置き方（大きさ4・厚さ10・60回）", dict()),
                ("θ＝0 に固定", dict(theta=0.0)),
                ("大きさ2", dict(s=2.0)), ("大きさ10", dict(s=10.0)), ("大きさ20", dict(s=20.0)),
                ("厚さ5", dict(w=5.0)), ("厚さ20", dict(w=20.0)),
                ("1秒に30回", dict(hz=30)), ("1秒に120回", dict(hz=120))]
    checks = []
    for name, kw in variants:
        r = th_main if not kw else threshold(F, span=3, **kw)
        hz = kw.get("hz", HZ0); s = kw.get("s", S0); w = kw.get("w", W0); th = kw.get("theta", None)
        v12 = 1.2 * r["formula_v"]           # 式の速さの1.2倍での見逃し
        n, p = miss(F, hz, v12, s, w, th)
        checks.append({"variant": name, "hz": hz, "s": s, "w": w, "theta": r["theta"],
                       "formula_v": r["formula_v"], "first_v_with_miss": r["first_v_with_miss"],
                       "miss_n_at_formula": r["miss_n_at_formula"], "miss_n_at_first": r["miss_n_at_first"],
                       "v_1_2x": v12, "miss_pct_1_2x": p, "formula_mean_pct_1_2x": formula_mean(F, hz, v12, s, w, th)})
    out["checks"] = checks
    out["scan_main"] = th_main["scan"]
    print("checks", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "threshold_checks.csv", checks)
    wcsv(DATA / "miss_by_speed.csv", curve)
    wcsv(DATA / "scan_828_852.csv", th_main["scan"])

    # ---- 図1：速さと見逃しの割合 ----
    vv = np.array([c["v"] for c in curve])
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(vv, [c["miss_pct"] for c in curve], "-", color=BLUE, lw=2.2, label="数えた値（向きは場のまま ±30度）")
    ax.plot(vv, [c["formula_mean_pct"] for c in curve], ":", color=INK, lw=1.2, label="式（1個ずつの確率の平均）")
    ax.plot(vv, [c["miss_pct_theta0"] for c in curve], "-", color=ORANGE, lw=1.6, label="数えた値（θ＝0 に固定）")
    ax.plot(vv, [c["formula_theta0_pct"] for c in curve], "--", color=GRAY, lw=1.2, label="式 1−840/v（θ＝0）")
    ax.axvline(840, color=GREEN, lw=1)
    ax.text(860, 52, "840（1刻みに14進む）", color=GREEN, fontsize=9, va="top")
    ax.set_xlim(800, 3000); ax.set_ylim(0, 75)
    ax.set_xlabel("弾の速さ（全部の弾で同じ、1秒あたりの長さ）"); ax.set_ylabel("見逃しの割合（200万個のうちの%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("大きさ4・厚さ10・1秒に60回：840を超えると見逃しが出始める")
    save(fig, f"a{NO}_miss_by_speed.png", SRC + "。刻みの終わりの位置だけで確かめた場合")

    # ---- 図2：840の前後の見逃しの数 ----
    sc = th_main["scan"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.array([r["v"] for r in sc]); y = np.array([r["miss_n"] for r in sc])
    ax.bar(x, y, 0.7, color=[BLUE if n > 0 else LIGHT for n in y])
    for xi, yi in zip(x, y):
        if xi >= 838 and xi <= 846:
            ax.text(xi, yi + 30, f"{yi:,}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.axvline(840.5, color=GREEN, lw=1, ls="--")
    ax.text(839.8, max(y) * 0.95, "式の境 840", color=GREEN, fontsize=9, ha="right", va="top")
    ax.set_ylim(0, max(y) * 1.12)
    ax.set_xticks(x[::2])
    ax.set_xlabel("弾の速さ（1ずつ）"); ax.set_ylabel("見逃しの数（200万個のうち）")
    ax.set_title("840までは0個、841で初めて見逃しが出る")
    save(fig, f"a{NO}_scan_near_840.png", SRC)

    # ---- 図3：置き方を変えた確かめ（式の速さと初めて見逃しが出た速さ） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    yy = np.arange(len(checks))[::-1]
    ax.barh(yy, [c["formula_v"] for c in checks], 0.6, color=LIGHT, label="式の速さ（厚さ＋大きさ）×1秒の回数")
    ax.plot([c["first_v_with_miss"] for c in checks], yy, "D", color=ORANGE, ms=6, label="初めて見逃しが出た速さ（数えた値）")
    for y_, c in zip(yy, checks):
        ax.text(c["formula_v"] + 40, y_, f"{c['formula_v']:,.0f} → {c['first_v_with_miss']:,}", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([c["variant"] for c in checks], fontsize=9)
    ax.set_xlim(0, 2300)
    ax.set_xlabel("弾の速さ")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("どの置き方でも、式の速さ＋1で初めて見逃しが出た", pad=26)
    save(fig, f"a{NO}_threshold_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
