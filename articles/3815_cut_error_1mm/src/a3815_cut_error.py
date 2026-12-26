"""3815 4本の棒を切る長さがそれぞれ1mmほどばらつくと、1回りできなくなる仕掛けは何%で、ゆれ幅が3度より大きくずれる仕掛けは何%あるのか？（四つの棒の仕掛け）

20,000組の4本それぞれに切り違いを足して数える。5mm・1cm刻みにそろえた場合も数える。
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_bars, some_bar_turns, hand_bar_turns, swings, field, swing, ends, turn, tight, share_band, median_band, median_ratio_band, q_inv,
                    field_check, rounded, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS, LOW, HIGH, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

NO = 3815
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の四つの棒の仕掛け、乱数の種 {FIELD_SEED}"
PLACES = {"長さ10〜20cm": dict(low=10., high=20.), "長さ2〜20cm": dict(low=2., high=20.), "短い棒ほど出やすい": dict(how="short"),
          "1cmおきの長さだけ": dict(how="whole"), "きつい角度のない組だけ": dict(only=True), "長さ8〜12cm": dict(low=8., high=12.)}


def med(x):
    return float(q_inv(x, .5)) if len(x) else float("nan")


def pc(h):
    return 100 * float(np.mean(h)) if len(h) else float("nan")


def nd(x, n=2):
    """図の字：四捨五入"""
    return f"{Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)}"


def sets_of(k=0, only=False, **kw):
    """主に見る組。k=0 は主な場、1〜5 は作り直し。only＝きつい角度（30度より小さいか150度より大きい所）のない組だけ"""
    more = bool(kw) or only
    q = field(FIELD_SEED * 100 + k if k else FIELD_SEED, draws=DRAWS * 2 if more else DRAWS, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def span(rows, key):
    v = [r[key] for r in rows]
    return [min(v), max(v)]


def pins(q1, deg):
    """1組の、回す棒が deg 度のときの4つのピンの位置（台の左、回す棒の先、ゆれる棒の先、台の右）"""
    t, link, out = turn(q1[None, :], 720); i = int(round(deg * 2)) % 720; a, b, c, d = q1
    return np.array([[0, 0], [a * np.cos(t[i]), a * np.sin(t[i])], [d + c * np.cos(out[0, i]), c * np.sin(out[0, i])], [d, 0]])


def draw_set(ax, q1, deg, alpha=1.0, lw=6, names=False):
    p = pins(q1, deg)
    for i, (c, n) in enumerate(((ORANGE, "回す棒"), (GREEN, "つなぐ棒"), (BLUE, "ゆれる棒"), (BROWN, "台の棒"))):
        e = p[[i, (i + 1) % 4]]; ax.plot(e[:, 0], e[:, 1], color=c, lw=lw, alpha=alpha, solid_capstyle="round", label=n if names else None, zorder=2)
    ax.plot(p[:, 0], p[:, 1], "o", color="white", mec=INK, ms=6, alpha=alpha, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")


LINE = 3.0      # 「大きくずれる」の線（度）


def miscut(q, seed, sd):
    """4本それぞれに、平均0・標準偏差 sd（cm）の左右対称の山形のばらつきを足す"""
    return q + sd * np.random.default_rng([seed, 1]).standard_normal(q.shape)


def snap(q, step):
    """長さを step cm おきにそろえる（近いほう）"""
    return np.floor(q / step + .5) * step


def after(q, p):
    """切ったあとの p：手で1回りできるか、反対側がゆれるか、（ゆれる組の）ゆれ幅の変わり方（度、印つき）"""
    ok = swings(p)
    return hand_bar_turns(p), ok, swing(p[ok]) - swing(q[ok])


def full(q, p):
    h, ok, e = after(q, p); x = np.abs(e); s = np.sort(p, 1); eq = s[:, 0] + s[:, 3] == s[:, 1] + s[:, 2]
    return {"stop": share_band(~h), "both_turn": pc(h & ~ok), "over3": share_band(x > LINE), "over5": pc(x > 5), "miss": median_band(x), "miss_q90": float(q_inv(x, .9)), "wider_pct": pc(e > 0),
            "over3_wider_pct": pc(e[x > LINE] > 0), "stop_or_over3": (float((~ok).sum() + (x > LINE).sum())) / len(q) * 100, "still_swings": int(ok.sum()),
            "exactly_equal": pc(eq), "stop_not_equal": pc(~h & ~eq), "over3_over_stop": float(np.mean(x > LINE) / np.mean(~h)) if (~h).any() else float("nan")}


def many():
    """別の種（99）で2,000,000回引いた、10倍あまりの組"""
    q = draw_bars(99, 2_000_000); return q[swings(q)]


def by_swing(q, p):
    """始めのゆれ幅で分けた、回れない組と3度より大きくずれる組（%）"""
    s = swing(q); h, ok, e = after(q, p); x = np.abs(e); s0 = s[ok]; cut = (0, 40, 60, 80, 100, 120, 180)
    return [{"from_deg": a, "to_deg": b, "sets": int(((s >= a) & (s < b)).sum()), "stop": pc(~h[(s >= a) & (s < b)]), "over3": pc(x[(s0 >= a) & (s0 < b)] > LINE)} for a, b in zip(cut, cut[1:])]


def short(q, seed):
    f = full(q, miscut(q, seed, .1)); return {"stop": f["stop"][0], "over3": f["over3"][0], "miss": f["miss"][0]}


def main():
    out = {"field_check": checked()}; q = sets_of(); s = swing(q); p = miscut(q, NO, .1)
    ways = {"ばらつき0.5mm": miscut(q, NO, .05), "ばらつき1mm": p, "ばらつき2mm": miscut(q, NO, .2), "5mm刻みにそろえる": snap(q, .5), "1cm刻みにそろえる": snap(q, 1.)}
    out["ways"] = {n: full(q, x) for n, x in ways.items()}; h, ok, e = after(q, p); x = np.abs(e)
    big = many(); bp = miscut(big, 99, .1); calm = ~tight(big); out["by_start_swing"] = by_swing(q, p); out["by_start_swing_other_seed"] = by_swing(big, bp)
    whole = draw_bars(99, 2_000_000, how="whole"); whole = whole[swings(whole)]; wp = miscut(whole, 99, .1)
    out["other_seed"] = {"sets": len(big), "stop": pc(~hand_bar_turns(bp)), "over3": pc(np.abs(after(big, bp)[2]) > LINE), "calm_sets": int(calm.sum()), "calm_stop": int((~hand_bar_turns(bp[calm])).sum()), "whole_cm_sets": len(whole), "whole_cm_stop": int((~hand_bar_turns(wp)).sum())}
    out["lines"] = {str(v): pc(x > v) for v in (1, 2, 3, 5, 10)}
    # 何倍違うか（3度超÷回れない）の幅：組を引き直した400回
    rng = np.random.default_rng([NO, 9]); d = np.zeros(len(q)); d[ok] = x > LINE; v = []
    for _ in range(400):
        i = rng.integers(0, len(q), len(q)); v.append(d[i].sum() / ok[i].sum() / np.mean(~h[i]))
    out["times_more"] = [out["ways"]["ばらつき1mm"]["over3_over_stop"], float(q_inv(v, .025)), float(q_inv(v, .975))]
    out["places"] = {"主な場（5〜20cm）": short(q, NO), **{n: short(sets_of(**kw), NO) for n, kw in PLACES.items()}}
    out["remake"] = [short(sets_of(k), NO * 100 + k) for k in range(1, 6)]; out["remake_range"] = {n: span(out["remake"], n) for n in out["remake"][0]}
    dump(out)
    wcsv(RES / "ways.csv", [{"way": n, "stop_pct": f["stop"][0], "over3_pct": f["over3"][0], "over5_pct": f["over5"], "miss_median_deg": f["miss"][0], "miss_q90_deg": f["miss_q90"], "exactly_equal_pct": f["exactly_equal"]} for n, f in out["ways"].items()])
    wcsv(RES / "places.csv", [{"rule": n, **r} for n, r in out["places"].items()] + [{"rule": f"作り直し{i + 1}", **r} for i, r in enumerate(out["remake"])])
    wcsv(RES / "by_start_swing.csv", [{**r, "sets_other_seed": z["sets"], "stop_other_seed": z["stop"], "over3_other_seed": z["over3"]} for r, z in zip(out["by_start_swing"], out["by_start_swing_other_seed"])])
    s1 = [float(swing(p[i:i + 1])[0]) if ok[i] else "" for i in range(1000)]
    wcsv(DATA / "first_1000_sets.csv", [{"no": i + 1, **{f"{n}_miscut_mm": float((p - q)[i, j] * 10) for j, n in enumerate(("hand_bar", "link_bar", "swing_bar", "base_bar"))}, "swing_before_deg": float(s[i]), "swing_after_deg": s1[i], "hand_bar_turns": int(h[i])} for i in range(1000)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); bins = np.arange(-12, 12.01, .5); f = out["ways"]["ばらつき1mm"]
    ax.hist(e[x <= LINE], bins, color=LIGHT, label="ずれが3度以内"); ax.hist(e[x > LINE], bins, color=PURPLE, label="ずれが3度より大きい")
    for v_ in (-LINE, LINE):
        ax.axvline(v_, color=INK, ls="--", lw=1.2)
    ax.text(3.4, 2700, f"3度より大きくずれる組\n回れる組の{nd(f['over3'][0])}%", fontsize=10.5); ax.text(3.4, 2050, f"（別に、1回りできなくなる組が{nd(f['stop'][0])}%）", fontsize=10); ax.set_xlim(-12, 12)
    ax.set_xlabel("4本を1mmほど切り違えたあとの、ゆれ幅のずれ（度。右が広がる側）"); ax.set_ylabel("組の数（0.5度ごと）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("回れても、動く角度が3度より大きくずれる組がある（この場）")
    save(fig, f"a{NO}_swing_miss.png", SRC + f"。12度より大きいずれ{int((x > 12).sum())}組は図の外")

    # ---- 図2 ----
    names = list(out["ways"]); fig, ax = plt.subplots(figsize=(9.4, 4.6))
    for i, n in enumerate(names):
        f = out["ways"][n]
        for dx, key, fc, lab in ((-.2, "stop", "white", "1回りできなくなる組（全部の組のうち）"), (.2, "over3", PURPLE, "ゆれ幅が3度より大きくずれる組（回れる組のうち）")):
            ax.bar(i + dx, f[key][0], width=.36, color=fc, edgecolor=PURPLE, lw=1.5, label=lab if i == 0 else None); ax.text(i + dx, f[key][0] + .8, f"{nd(f[key][0])}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["ばらつき\n0.5mm", "ばらつき\n1mm", "ばらつき\n2mm", "5mm刻みに\nそろえる", "1cm刻みに\nそろえる"]); ax.set_ylim(0, 54); ax.set_ylabel("%"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("どの切り違いでも、止まる組よりゆれ幅がずれる組のほうが多い（この場）"); save(fig, f"a{NO}_ways.png", SRC)

    # ---- 図3 ----
    names = list(out["places"]); fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for i, n in enumerate(names):
        r = out["places"][n]; c_ = PURPLE if i == 0 else GRAY
        ax.plot(r["over3"], i, "o", color=c_, ms=9, label="ゆれ幅が3度より大きくずれる" if i == 0 else None); ax.plot(r["stop"], i, "o", mfc="white", mec=c_, mew=2, ms=8, label="1回りできなくなる" if i == 0 else None)
        ax.text(r["over3"], i + .4, nd(r["over3"]), ha="center", fontsize=9.5); ax.text(r["stop"], i - .24, nd(r["stop"]), ha="center", fontsize=9.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_ylim(len(names) - .4, -.6); ax.set_xlim(-1.5, 37); ax.set_xlabel("%（4本を1mmほど切り違えたとき）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("棒の長さの範囲で、割合は大きく変わる"); save(fig, f"a{NO}_places.png", SRC + "。灰色は決まりを1つ変えた場（きつい角度のない組は" + f"{len(sets_of(only=True)):,}組）")


if __name__ == "__main__":
    main()
