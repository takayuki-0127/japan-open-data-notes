"""3406 灯りごとの進む速さのばらつきが半分になると、同じそろい具合にするのに要る強さは何分の1になるのか？（点滅のそろい）

式で決まる答え（2分の1）を、時間も2倍にした場で確かめ、60秒のまま・決まった時刻まで・形の変わる縮め方ではどうずれるかを数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3405）"
REMAKE = tuple(340501 + i for i in range(5))
SHAPES = (("均しい", "flat"), ("散らばりの大きい灯りがまざる", "tails"), ("速い組と遅い組が半分ずつ", "camps"))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def err(rows, mid, low, high):
    return [[r[mid] - r[low] for r in rows], [r[high] - r[mid] for r in rows]]


HALF = SPREAD / 2
GRID = (.7, .8, .9, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2.)      # ばらつき0.5で試す強さ。0.25ではこの半分ずつ
NARROW = (1., 1.05, 1.1, 1.15, 1.2)                             # 作り直しで試す強さ
WIDE = (.8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.7)                 # 速さの形を替えたときに試す強さ


def levels(speed, start, ks, **kw):
    """強さ ks ごとのそろい具合［回×強さ］"""
    return np.stack([settled(shine(speed, start, k, **kw)["level"]) for k in ks], 1)


def need(m, ks, line=.8):
    """そろい具合の平均が line に届く強さ（表の間はまっすぐ結んで読む）"""
    y = m.mean(0); assert y[0] < line < y[-1], "試した強さの中で届かない"
    return float(np.interp(line, y, ks))


def pair(p, q, kp, kq, line=.8):
    """ばらつき0.5の表 p と、縮めた場の表 q から、要る強さとその比（回を選び直した幅つき）"""
    r = boot_band(lambda a, b: need(b, kq, line) / need(a, kp, line), p, q)
    return {"need_wide": need(p, kp, line), "need_half": need(q, kq, line), "ratio": r[0], "ratio_low": r[1], "ratio_high": r[2]}


def halves(ks):
    return tuple(k / 2 for k in ks)


def main():
    out = {"field_check": checked()}; z, a = make_field(); p, q = levels(SPREAD * z, a, GRID), levels(HALF * z, a, halves(GRID))
    out["speed_sd"] = {"wide": float((SPREAD * z).std()), "half": float((HALF * z).std())}
    # ---- 式の確かめ：速さの差も強さも半分、時間は2倍 ----
    same = []
    for see in ("all", "ring", "grid"):
        for k in (1., 2.):
            x = shine(SPREAD * z, a, k, see)["level"]; y = shine(HALF * z, a, k / 2, see, seconds=120, step=.2)["level"]
            t = reach(x); u = first_cross(y, .9 * settled(y, 60, .2), True, .2)
            same.append({"see": see, "strength_wide": k, "strength_half": k / 2, "largest_gap": float(np.abs(x - y).max()), "runs_all_equal": int((x == y).all(0).sum()), "reach_wide": float(t.mean()), "reach_half": float(u.mean()), "largest_gap_reach_from_double": float(np.abs(u - 2 * t).max())})
    out["same_path"] = same; out["turning_point"] = {"wide": turning_point(), "half": turning_point(HALF)}
    # ---- どちらも60秒のまま ----
    out["main"] = {"0.8": pair(p, q, GRID, halves(GRID))}
    out["other_lines"] = {str(l): pair(p, q, GRID, halves(GRID), l) for l in (.5, .9)}
    table = []
    for i, k in enumerate(GRID):
        m, h, d = mean_band(p[:, i]), mean_band(q[:, i]), mean_band(q[:, i] - p[:, i])
        table.append({"strength_wide": k, "level_wide": m[0], "wide_low": m[1], "wide_high": m[2], "strength_half": k / 2, "level_half": h[0], "half_low": h[1], "half_high": h[2], "gap": d[0], "gap_low": d[1], "gap_high": d[2], "rule": level_by_rule(k)})
    out["by_strength"] = table
    # ---- かかる時間 ----
    time_rows, keep = [], {}
    for k in (1., 1.5, 2., 4.):
        t, u = reach(shine(SPREAD * z, a, k)["level"]), reach(shine(HALF * z, a, k / 2)["level"]); keep[k] = t, u; m, h, r = mean_band(t), mean_band(u), ratio_band(u, t)
        time_rows.append({"strength_wide": k, "sec_wide": m[0], "wide_low": m[1], "wide_high": m[2], "strength_half": k / 2, "sec_half": h[0], "half_low": h[1], "half_high": h[2], "ratio": r[0], "ratio_low": r[1], "ratio_high": r[2]})
    out["time"] = time_rows
    # ---- 逆の例：決まった時刻まで、形の変わる縮め方 ----
    ways = [{"way": "全部の差を半分（60秒）"} | out["main"]["0.8"]]; ks = tuple(round(.2 * i, 1) for i in range(1, 21))
    for sec in (10, 5):
        f = lambda s: np.stack([shine(s * z, a, k, seconds=sec)["level"][-1] for k in ks], 1)
        ways.append({"way": f"全部の差を半分（{sec}秒の時点）"} | pair(f(SPREAD), f(HALF), ks, ks))
    w = z.copy(); w[25:] = 0; kk = tuple(round(.05 * i, 2) for i in range(1, 25)); out["speed_sd"]["three_quarters_same"] = float((SPREAD * w).std())
    ways.append({"way": "4個に3個を同じ速さに（60秒）"} | pair(p, levels(SPREAD * w, a, kk), GRID, kk)); out["ways"] = ways
    out["see_few"] = {}
    for see in ("grid", "ring"):
        x, y = settled(shine(SPREAD * z, a, 2., see)["level"]), settled(shine(HALF * z, a, 1., see)["level"]); out["see_few"][see] = {"wide_2": mean_band(x), "half_1": mean_band(y), "gap": mean_band(y - x)}
    # ---- 速さの形・場の作り直し ----
    shapes = []
    for nm, s in SHAPES:
        zz, aa = make_field(shape=s); shapes.append({"shape": nm} | pair(levels(SPREAD * zz, aa, WIDE), levels(HALF * zz, aa, halves(WIDE)), WIDE, halves(WIDE)))
    out["shapes"] = shapes; remake = []
    for s in REMAKE:
        zz, aa = make_field(s); remake.append({"seed": s} | pair(levels(SPREAD * zz, aa, NARROW), levels(HALF * zz, aa, halves(NARROW)), NARROW, halves(NARROW)))
    out["remake"] = remake; out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in ("need_wide", "need_half", "ratio")}
    json.dump(out, open(RES / "a3406_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_strength.csv", table); write_csv(RES / "time.csv", time_rows); write_csv(RES / "same_path.csv", same); write_csv(RES / "ways.csv", ways); write_csv(RES / "shapes.csv", shapes); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "level_wide_1": float(p[i, 3]), "level_half_0.5": float(q[i, 3]), "sec_wide_1": float(keep[1.][0][i]), "sec_half_0.5": float(keep[1.][1][i]), "sec_wide_2": float(keep[2.][0][i]), "sec_half_1": float(keep[2.][1][i])} for i in range(RUNS)])

    # ---- 図1：強さとそろい具合 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); m = out["main"]["0.8"]
    ax.plot(GRID, p.mean(0), color=BLUE, marker="o", ms=7, lw=1.6, label="速さのばらつき0.5"); ax.plot(halves(GRID), q.mean(0), color=BLUE, marker="o", ms=7, mfc="white", lw=1.6, label="速さのばらつき0.25")
    ax.axhline(.8, color=INK, ls=":", lw=1.2)
    for k, t in ((m["need_half"], "ばらつき0.25は"), (m["need_wide"], "ばらつき0.5は")):
        ax.plot([k, k], [0, .8], color=INK, ls=":", lw=1.2); ax.text(k + .02, .06, f"{t}\n強さ{two(k, 4)}", fontsize=10)
    ax.text(2.03, .735, "そろい具合0.8", ha="right", fontsize=9.5); ax.set_xlim(0, 2.05); ax.set_ylim(0, 1.05); ax.set_xlabel("合わせる強さ"); ax.set_ylabel("そろい具合"); ax.legend(fontsize=10, frameon=False, loc="lower right", bbox_to_anchor=(1, .22))
    ax.set_title("ばらつきが半分なら、同じそろい具合に要る強さもほぼ半分（60秒）", fontsize=12)
    save(fig, "a3406_by_strength.png", SRC + "。100個、全部が見える。1,000回の平均、30〜60秒")

    # ---- 図2：そろうまでの時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(time_rows))
    for s, n, lb, fc in ((-.2, "wide", "ばらつき0.5", BLUE), (.2, "half", "ばらつき0.25・強さは半分", "white")):
        y = [r["sec_" + n] for r in time_rows]; ax.bar(x + s, y, .38, color=fc, edgecolor=BLUE, lw=1.5, label=lb); ax.errorbar(x + s, y, yerr=err(time_rows, "sec_" + n, n + "_low", n + "_high"), fmt="none", ecolor=INK, lw=1, capsize=3)
        for i, r in enumerate(time_rows):
            ax.text(i + s, r[n + "_high"] + .4, two(y[i]) + "秒", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"強さ{r['strength_wide']:g}と{r['strength_half']:g}\n（{two(r['ratio'])}倍）" for r in time_rows]); ax.set_ylim(0, 26); ax.set_ylabel("そろうまでの時間（秒）"); ax.legend(fontsize=10, frameon=False)
    ax.set_title("強さは半分で足りるが、そろうまでの時間はほぼ2倍になる", fontsize=12)
    save(fig, "a3406_time.png", SRC + "。落ち着いた値の9割に初めて届いた時刻、1,000回の平均。縦の細い線は95%の幅")

    # ---- 図3：縮め方・時刻ごとの倍 ----
    fig, ax = plt.subplots(figsize=(8, 3.8)); y = np.arange(4)[::-1]; r = [w["ratio"] for w in ways]
    ax.barh(y, r, .6, color="white", edgecolor=INK, lw=1.2, label="要る強さの倍（ばらつき0.5の場と比べて）"); ax.errorbar(r, y, xerr=err(ways, "ratio", "ratio_low", "ratio_high"), fmt="none", ecolor=INK, lw=1, capsize=3)
    for b, w_ in zip(y, ways):
        ax.text(w_["ratio_high"] + .015, b, two(w_["ratio"], 4) + "倍", va="center", fontsize=10)
    ax.axvline(.5, color=GRAY, ls="--", lw=2, label="式（ちょうど2分の1）"); ax.set_yticks(y); ax.set_yticklabels([w_["way"] for w_ in ways]); ax.set_xlim(0, 1); ax.set_xlabel("そろい具合0.8に要る強さは何倍か")
    ax.legend(fontsize=9.5, frameon=False, loc="upper center", bbox_to_anchor=(.4, -.2), ncol=2); ax.set_title("時刻を決めると半分では足りず、縮め方が違えば4分の1ほどで済む", fontsize=12)
    save(fig, "a3406_ways.png", SRC + "。どの縮め方も標準偏差はほぼ半分。横の細い線は95%の幅", y=-.13)


if __name__ == "__main__":
    main()
