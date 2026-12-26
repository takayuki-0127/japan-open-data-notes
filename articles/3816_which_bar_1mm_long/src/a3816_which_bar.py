"""3816 4本のうち1本だけを1mm長く切り違えると、ゆれ幅がいちばん大きくずれるのは、どの棒の切り違いで、いちばん小さい棒の何倍なのか？（四つの棒の仕掛け）

同じ20,000組で、1本ずつ長さを変えた4通りのゆれ幅を比べる。短く切った場合、変える長さを替えた場合も数える。
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_bars, some_bar_turns, hand_bar_turns, swings, field, swing, ends, turn, tight, share_band, median_band, median_ratio_band, q_inv,
                    field_check, rounded, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS, LOW, HIGH, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

NO = 3816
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


KINDS = ("回す棒", "つなぐ棒", "ゆれる棒", "台の棒"); COLORS = (ORANGE, GREEN, BLUE, BROWN)


def one_bar(q, step):
    """1本だけを step cm（長さに step×長さ を足すときは、4本分の配列）だけ変えた4通り。返り値：4通りとも反対側がゆれる組か、ゆれ幅の変わり方［4×組］（度、印つき）"""
    ps = [q + (step[:, [k]] if isinstance(step, np.ndarray) else step) * np.eye(4)[k] for k in range(4)]; ok = np.all([swings(p) for p in ps], 0)
    return ok, np.array([swing(p[ok]) - swing(q[ok]) for p in ps])


def summary(q, step, band=False):
    ok, e = one_bar(q, step); y = np.abs(e); m = [med(v) for v in y]
    r = {"left_out": pc(~ok), "sets": int(ok.sum()), "median": dict(zip(KINDS, m)), "ratio": m[0] / m[1], "largest": {n: pc(y.argmax(0) == k) for k, n in enumerate(KINDS)},
         "smallest": {n: pc(y.argmin(0) == k) for k, n in enumerate(KINDS)}, "wider": {n: pc(e[k] > 0) for k, n in enumerate(KINDS)}, "each_set_ratio": med(y[0] / y[1])}
    if band:
        r["median_band"] = {n: median_band(v) for n, v in zip(KINDS, y)}; r["ratio_band"] = median_ratio_band(y[0], y[1], NO); r["not_largest"] = int((y.argmax(0) != 0).sum())
    return r


def short(q, step=.1):
    r = summary(q, step); return {**{k: v for k, v in zip(("hand_bar", "link_bar", "swing_bar", "base_bar"), r["median"].values())}, "ratio": r["ratio"], "hand_bar_largest": r["largest"]["回す棒"], "link_bar_smallest": r["smallest"]["つなぐ棒"]}


def main():
    out = {"field_check": checked()}; q = sets_of()
    out["steps"] = {f"{mm:+g}mm": summary(q, mm / 10, True) for mm in (.5, 1., 2., -.5, -1., -2.)}; out["one_percent"] = summary(q, q * .01, True)
    big = draw_bars(99, 2_000_000); big = big[swings(big)]; ok, e = one_bar(big, .1); y = np.abs(e)
    out["other_seed"] = {"sets": int(ok.sum()), "hand_bar_largest": int((y.argmax(0) == 0).sum()), "hand_bar_wider": int((e[0] > 0).sum()), "hand_over_second_min": float((y[0] / y[1:].max(0)).min())}
    y1 = np.abs(one_bar(big, -.1)[1]); y2 = np.abs(one_bar(big, big * .01)[1]); out["other_seed"].update({"shorter_hand_bar_largest_pct": pc(y1.argmax(0) == 0), "one_percent_hand_bar_largest_pct": pc(y2.argmax(0) == 0)})
    # 両端の向きがそれぞれ何度動くか（回す棒の側へ倒れる向きを＋）
    ok, e = one_bar(q, .1); far0, near0 = ends(q[ok]); out["ends_move"] = {}
    for k, n in enumerate(KINDS):
        far, near = ends(q[ok] + .1 * np.eye(4)[k]); f, g = far - far0, near - near0
        out["ends_move"][n] = {"far_end_median": med(f), "near_end_median": med(g), "both_outward": pc((f < 0) & (g > 0)), "same_way": pc(f * g > 0), "larger_end_abs_median": med(np.maximum(np.abs(f), np.abs(g)))}
    y = np.abs(e); s0 = swing(q[ok]); cut = (0, 40, 60, 80, 100, 180)
    out["by_start_swing"] = [{"from_deg": a, "to_deg": b, "sets": int(((s0 >= a) & (s0 < b)).sum()), **{n: med(v[(s0 >= a) & (s0 < b)]) for n, v in zip(("hand_bar", "link_bar", "swing_bar", "base_bar"), y)}} for a, b in zip(cut, cut[1:])]
    for r in out["by_start_swing"]:
        r["ratio"] = r["hand_bar"] / r["link_bar"]
    out["places"] = {"主な場（5〜20cm）": short(q), **{n: short(sets_of(**kw)) for n, kw in PLACES.items()}}
    rq = [sets_of(k) for k in range(1, 6)]; out["remake"] = [short(x) for x in rq]; out["remake_1mm_shorter"] = [short(x, -.1) for x in rq]
    for n in ("remake", "remake_1mm_shorter"):
        out[n + "_range"] = {k: span(out[n], k) for k in out[n][0]}
    dump(out)
    wcsv(RES / "steps.csv", [{"change": n, "hand_bar_deg": r["median"]["回す棒"], "link_bar_deg": r["median"]["つなぐ棒"], "swing_bar_deg": r["median"]["ゆれる棒"], "base_bar_deg": r["median"]["台の棒"], "ratio": r["ratio"], "hand_bar_largest_pct": r["largest"]["回す棒"], "left_out_pct": r["left_out"]} for n, r in [*out["steps"].items(), ("1%長く", out["one_percent"])]])
    wcsv(RES / "places.csv", [{"rule": n, **r} for n, r in out["places"].items()] + [{"rule": f"作り直し{i + 1}", **r} for i, r in enumerate(out["remake"])] + [{"rule": f"作り直し{i + 1}（1mm短く）", **r} for i, r in enumerate(out["remake_1mm_shorter"])])
    wcsv(RES / "by_start_swing.csv", out["by_start_swing"])
    j = np.flatnonzero(ok)[:1000]; wcsv(DATA / "first_1000_sets.csv", [{"no": int(j[i]) + 1, "swing_before_deg": float(s0[i]), **{f"{n}_1mm_longer_deg": float(e[k, i]) for k, n in enumerate(("hand_bar", "link_bar", "swing_bar", "base_bar"))}} for i in range(1000)])

    # ---- 図1 ----
    m = out["steps"]["+1mm"]; fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.5), gridspec_kw=dict(width_ratios=[1, 1.5])); draw_set(ax, field()[0], 60); P = pins(field()[0], 60)
    for i, (n, dx, dy) in enumerate(zip(KINDS, (-1.1, 0, 1.1, 0), (.6, 1.1, 0, -1.4))):
        c = P[[i, (i + 1) % 4]].mean(0); ax.text(c[0] + dx, c[1] + dy, n, ha=("right", "center", "left", "center")[i], color=COLORS[i], fontsize=11, weight="bold")
    ax.margins(.18)
    for k, n in enumerate(KINDS):
        b = m["median_band"][n]; bx.bar(k, b[0], color=COLORS[k], width=.6); bx.errorbar(k, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); bx.text(k, b[0] + .04, f"{nd(b[0], 3)}度", ha="center")
    bx.set_xticks(range(4)); bx.set_xticklabels(KINDS); bx.set_ylim(0, 1.35); bx.set_ylabel("ゆれ幅のずれ（度、真ん中の値）"); bx.set_xlabel("1mm長く切り違えた棒")
    fig.suptitle(f"いちばん効くのは回す棒で、つなぐ棒の約{nd(m['ratio'], 1)}倍（この場）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_which_bar.png", SRC + "。細い縦線は真ん中の値の幅。左の絵は主に見る組の1組目")

    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for ax, key, t in ((axes[0], "+1mm", "1mm長く切ったとき"), (axes[1], "-1mm", "1mm短く切ったとき")):
        for k, n in enumerate(KINDS):
            w = out["steps"][key]["wider"][n]; ax.barh(k, w, color=COLORS[k], height=.55); ax.barh(k, -(100 - w), color="white", edgecolor=COLORS[k], hatch="///", height=.55, lw=1.4)
            ax.text(103, k, f"{nd(w, 1)}%", va="center", fontsize=9.5); ax.text(-103, k, f"{nd(100 - w, 1)}%", va="center", ha="right", fontsize=9.5)
        ax.axvline(0, color=INK, lw=1); ax.set_xlim(-135, 135); ax.set_xticks([-100, -50, 0, 50, 100]); ax.set_xticklabels([100, 50, 0, 50, 100]); ax.set_xlabel("ゆれ幅が狭まる組（%、斜線）　　広がる組（%、塗り）", fontsize=10); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(range(4)); axes[0].set_yticklabels(KINDS); axes[0].invert_yaxis(); fig.suptitle("長く切ると広がる棒と、狭まることの多い棒がある（この場）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_wider_or_narrower.png", SRC)

    # ---- 図3 ----
    names = list(out["places"]); fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1]))
    for i, n in enumerate(names):
        r = out["places"][n]
        for k, key in enumerate(("hand_bar", "link_bar", "swing_bar", "base_bar")):
            axes[0].plot(r[key], i + (.17 if k == 3 else 0), "o", color=COLORS[k], ms=8, label=KINDS[k] if i == 0 else None)
        axes[1].barh(i, r["ratio"], color=INK if i == 0 else GRAY, height=.5); axes[1].text(r["ratio"] + .15, i, f"{nd(r['ratio'])}倍", va="center", fontsize=10)
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].set_ylim(len(names) - .4, -.6); axes[0].set_xlim(0, None); axes[0].set_xlabel("1mm長く切ったときのゆれ幅のずれ（度、真ん中の値）"); axes[0].legend(frameon=False, loc="upper right"); axes[1].set_xlim(0, 12); axes[1].set_xlabel("回す棒÷つなぐ棒")
    fig.suptitle("どの場でも回す棒が先頭だが、倍率は長さの範囲で変わる", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_places.png", SRC)


if __name__ == "__main__":
    main()
