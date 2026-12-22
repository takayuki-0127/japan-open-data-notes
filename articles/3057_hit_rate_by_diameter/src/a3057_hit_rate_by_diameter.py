"""3057 穴を20mおきに四角く並べると、径10mと径20mの場所に穴が当たる割合は何%ずつか（試し掘りの間隔）

当たる割合は、径が間隔以下なら「場所の面積÷穴1つの受け持ちの広さ」で決まる。式の値と、場所を置いて数えた値を並べ、径を大きくしたときに4倍がどこで崩れるかを見る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hit_count, found_by_count, area_share, mean_band, boot_band, q_inv, round_half_up, field_check,
                    rounded, save, FIELD_EXPECTED, LAND, DATA, RES, BLUE, GRAY, INK)

NO = 3057
SRC = "出典：作成者が置いた架空のデータ（記事3057）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種
STEP = 20.0


def pct(f):
    """1回ごとの割合（%）"""
    return 100.0 * f.mean(-1)


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3057）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(v, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    return {"low": min(v), "high": max(v), "main": now, "main_inside": bool(min(v) <= now <= max(v))}


def bands(ax, xs, bs, **kw):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, **kw)


def cover(d, s):
    """式：1ます（s×s）のうち、場所の真ん中がそこに来ると穴が当たる広さの割合（%）"""
    r, h = d / 2, s / 2
    if d <= s:
        a = np.pi * r * r
    elif d < s * np.sqrt(2):                             # 隣どうしの円が重なった分を除く
        a = np.pi * r * r - 4 * (r * r * np.arccos(h / r) - h * np.sqrt(r * r - h * h))
    else:
        a = s * s
    return float(100 * a / s ** 2)


def slow_hits(xy, d, s):
    """別の作り：土地の穴を全部並べ、1か所ずつ距離を測って数える"""
    g = (np.arange(int(LAND / s)) + .5) * s; out = np.zeros(xy.shape[:-1], int)
    for r in range(xy.shape[0]):
        for k in range(xy.shape[1]):
            for a in g:
                for b in g:
                    dx, dy = abs(xy[r, k, 0] - a), abs(xy[r, k, 1] - b); dx, dy = min(dx, LAND - dx), min(dy, LAND - dy)
                    out[r, k] += dx * dx + dy * dy < d * d / 4
    return out


def main():
    out = {"field_check": check_field()}; F = make_field(); xy = F["xy"]
    ratio = lambda a, b: a / b
    hits, rows = {}, []
    for d in (5., 10., 15., 20., 25., 28., 30., 40.):
        n = hit_count(xy, d, STEP); hits[d] = pct(n > 0); f = pct(found_by_count(n, F["u"]))
        rows.append({"step": STEP, "diam": d, **flat("hit", mean_band(hits[d])), "hit_formula": cover(d, STEP), "area_over_cell": float(100 * np.pi * d * d / 4 / STEP ** 2), "max_holes": int(n.max()),
                     **flat("found50", mean_band(f)), "found50_formula": float(100 * area_share(d, STEP, .5))})
    out["by_diameter"] = rows; R = {r["diam"]: r for r in rows}
    b10, b20 = mean_band(hits[10.]), mean_band(hits[20.])
    out["main"] = {"d10": b10, "d20": b20, "ratio": boot_band(ratio, hits[20.], hits[10.]), "formula": [cover(10., STEP), cover(20., STEP)], "formula_ratio": cover(20., STEP) / cover(10., STEP),
                   "d10_formula_outside_by": cover(10., STEP) - b10[2], "always_hit_from_diam": float(STEP * np.sqrt(2))}
    # 1回（20か所）で当たる場所の数の振れ
    c10, c20 = hits[10.] / 5, hits[20.] / 5
    out["one_run"] = {k: {"mean": float(c.mean()), "q10": float(q_inv(c, .1)), "q90": float(q_inv(c, .9))} for k, c in (("d10_sites", c10), ("d20_sites", c20))}
    q = c20[c10 > 0] / c10[c10 > 0]
    out["one_run"]["ratio"] = {"q10": float(q_inv(q, .1)), "q50": float(q_inv(q, .5)), "q90": float(q_inv(q, .9)), "runs_without_d10_hit_pct": float(100 * (c10 == 0).mean())}
    # 径を2倍にしたとき、当たる割合は何倍か
    out["doubling"] = [{"from": a, "to": 2 * a, **flat("times", boot_band(ratio, hits[2 * a], hits[a])), "times_formula": cover(2 * a, STEP) / cover(a, STEP)} for a in (5., 10., 15., 20.)]
    # 間隔を変える（径と間隔の比）
    out["by_step"] = [{"step": s, "diam": d, "diam_over_step": d / s, **flat("hit", mean_band(pct(hit_count(xy, d, s) > 0))), "hit_formula": cover(d, s)}
                      for s, d in ((10., 5.), (20., 10.), (30., 15.), (10., 10.), (20., 20.), (30., 30.), (30., 10.), (30., 20.), (10., 20.))]
    # 場の作り直し
    out["remake"] = []
    for sd in REMAKE:
        z = make_field(sd)["xy"]; a, b = pct(hit_count(z, 10., STEP) > 0), pct(hit_count(z, 20., STEP) > 0)
        out["remake"].append({"seed": sd, **flat("d10", mean_band(a)), **flat("d20", mean_band(b)), **flat("ratio", boot_band(ratio, b, a))})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], out["main"][k][0]) for k in ("d10", "d20", "ratio")}
    diff = sum(int((slow_hits(xy[:5], d, STEP) != hit_count(xy[:5], d, STEP)).sum()) for d in (10., 20., 25., 40.)); out["other_way"] = {"sites": 5 * 20 * 4, "different": diff}
    (RES / "a3057_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_diameter.csv", rows); write_csv(RES / "by_step.csv", out["by_step"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "hit_sites_d10": int(round(a)), "hit_sites_d20": int(round(b))} for i, (a, b) in enumerate(zip(c10, c20))])

    # ---- 図1：主な値と式 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar([0, 1], [b10[0], b20[0]], width=.5, color=BLUE, label="数えた値"); bands(ax, [0, 1], [b10, b20])
    ax.plot([.36, 1.36], out["main"]["formula"], "D", color=GRAY, ms=8, label="式の値（面積÷400㎡）")
    for i, (b, f) in enumerate(zip((b10, b20), out["main"]["formula"])):
        ax.text(i, b[0] + 2, num(b[0], 3) + "%", ha="center"); ax.text(i + .36, f + 3.2, num(f, 3) + "%", ha="center", color="#6d6c67", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["径10m", "径20m"]); ax.set_xlim(-.5, 1.7); ax.set_ylim(0, 100); ax.set_ylabel("穴が当たる割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("20mおきなら、径が10mから20mになると約4倍")
    save(fig, "a3057_main.png", SRC + "5,000回×20か所。細い縦線は95%の幅")

    # ---- 図2：径を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.linspace(1, 42, 400)
    ax.plot(x, [100 * np.pi * d * d / 4 / 400 for d in x], color=GRAY, ls="--", lw=1.6, label="場所の面積÷400㎡をそのまま")
    ax.plot(x, [cover(d, STEP) for d in x], color=GRAY, lw=2.4, label="式の値（円の重なりを除く）")
    ax.plot([r["diam"] for r in rows], [r["hit"] for r in rows], "o", color=BLUE, ms=7, label="数えた値")
    ax.axhline(100, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 42); ax.set_ylim(0, 135)
    for v, t in ((20., "20m：穴の間隔"), (20 * np.sqrt(2), "28.28m：ここから必ず当たる")):
        ax.plot([v, v], [0, 100], color=INK, ls=":", lw=1)
        ax.text(v + .5, 6 if v < 25 else 18, t, fontsize=9.5)
    for d, dx, dy in ((10., -.6, 3), (20., -.7, 2), (25., .2, -9.5)):
        ax.text(d + dx, R[d]["hit"] + dy, num(R[d]["hit"], 1) + "%", ha="right" if dx < 0 else "left", fontsize=9.5, color=BLUE)
    ax.set_xlabel("場所の径（m）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("面積どおりに増えるのは、径が穴の間隔と同じになるまで")
    save(fig, "a3057_by_diameter.png", SRC + "穴は20mおき。95%の幅は点より小さい")

    # ---- 図3：当たる範囲の図 ----
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 4)); g = np.arange(-1, 5) * 20 + 10
    for ax, d, t in zip(axs, (10., 20., 20 * np.sqrt(2)), ("径10m：19.6%", "径20m：78.5%", "径28.28m：100%")):
        for a in g:
            for b in g:
                ax.add_patch(plt.Circle((a, b), d / 2, color=BLUE, alpha=.32, lw=0))
        ax.plot(*[v.ravel() for v in np.meshgrid(g, g)], "o", color=INK, ms=3.5); ax.add_patch(plt.Rectangle((20, 20), 20, 20, fill=False, ec=INK, ls=":", lw=1.4))
        ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_aspect("equal"); ax.set_xticks(range(0, 61, 20)); ax.set_yticks(range(0, 61, 20)); ax.set_title(t, fontsize=12); ax.set_xlabel("横（m）")
    axs[0].set_ylabel("縦（m）"); fig.suptitle("青い所に場所の真ん中が来ると、穴が当たる", fontsize=13, y=.96)
    save(fig, "a3057_zone.png", SRC + "黒い点が穴、点線が穴1つの受け持ち（20m四方）。青い円は場所と同じ径。%は式の値", y=-.01)
    print("all_equal", out["field_check"]["all_equal"], "other_way", diff)


if __name__ == "__main__":
    main()
