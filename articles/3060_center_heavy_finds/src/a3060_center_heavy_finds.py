"""3060 物の出る割合の平均が同じ50%でも、真ん中ほど出やすい場所は、どこでも同じに出る場所より見つかる割合が高いか低いか（試し掘りの間隔）

径30mの場所を20mおきに掘る。同じ穴・同じ0〜1の値で、出方だけを変えて比べる。当たった穴の数ごとに分けて、差がどこから来るかを数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, holes_near, found_by_hole, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, LAND, DATA, RES, RUNS, BLUE, LIGHT, GRAY, INK)

NO = 3060
SRC = "出典：作成者が置いた架空のデータ（記事3060）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種
# q は（真ん中からの距離÷半径）の2乗。どれも広さでならすと平均50%
WAYS = {"same": ("どこでも同じ50%", lambda q: .5 + 0 * q), "center": ("真ん中ほど出やすい（100%→0%）", lambda q: 1 - q), "gentle": ("ゆるく真ん中ほど（75%→25%）", lambda q: .75 - .5 * q),
        "inner": ("真ん中の半分の広さだけ100%", lambda q: 1. * (q < .5)), "edge": ("ふちほど出やすい（0%→100%）", lambda q: q)}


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


def near(xy, step, d):
    """近くの穴ごとの q と、当たったか"""
    dx, dy, _, _ = holes_near(xy, step, d / 2); q = (dx ** 2 + dy ** 2) / (d / 2) ** 2
    return q, q < 1


def found(q, h, u, way):
    return found_by_hole(h, u, WAYS[way][1](q)).any(-1)


def formula(step, d, way, cells=1000):
    """式：1ます（上下左右が対称なので4分の1だけ計算する）を細かく区切り、場所の真ん中がそこに来たとき、当たった穴のどれかから物が出る割合を平均する（%）"""
    g = (np.arange(cells // 2) + .5) / cells * step; t = 0.0
    for part in np.array_split(g, 10):
        q, h = near(np.stack(np.meshgrid(g, part), -1), step, d); t += (1 - np.where(h, 1 - WAYS[way][1](q), 1.).prod(-1)).sum()
    return float(100 * t / (cells // 2) ** 2)


def slow_found(xy, u, step, d, way):
    """別の作り：土地の穴を全部測り、当たった穴を下の列から左から右へ並べ、順に値を当てる"""
    g = (np.arange(int(LAND / step)) + .5) * step; out = np.zeros(xy.shape[:-1], bool)
    for r in range(xy.shape[0]):
        for k in range(xy.shape[1]):
            h = []
            for a in g:
                for b in g:
                    dx = (a - xy[r, k, 0] + LAND / 2) % LAND - LAND / 2; dy = (b - xy[r, k, 1] + LAND / 2) % LAND - LAND / 2; q = (dx * dx + dy * dy) / (d / 2) ** 2
                    if q < 1: h.append((round(dy, 6), dx, q))
            out[r, k] = any(u[r, k, i] < WAYS[way][1](q) for i, (_, _, q) in enumerate(sorted(h)))
    return out


def main():
    out = {"field_check": check_field()}; F = make_field(); xy, u = F["xy"], F["u"]
    # ---- 主な場（径30m・20mおき） ----
    q, h = near(xy, 20., 30.); n = h.sum(-1); g = {w: found(q, h, u, w) for w in WAYS}; v = {w: pct(f) for w, f in g.items()}; fm = {w: formula(20., 30., w) for w in WAYS}
    out["main"] = {"same": mean_band(v["same"]), "center": mean_band(v["center"]), "diff": mean_band(v["center"] - v["same"]), "formula": {"same": fm["same"], "center": fm["center"], "diff": fm["center"] - fm["same"]}}
    out["ways"] = [{"way": w, "name": WAYS[w][0], **flat("found", mean_band(v[w])), "found_formula": fm[w], **flat("diff", mean_band(v[w] - v["same"])), "diff_formula": fm[w] - fm["same"]} for w in WAYS]
    t = {w: v[w] / 5 for w in ("same", "center")}; out["one_run"] = {"center_more_pct": float(100 * (t["center"] > t["same"]).mean()), "equal_pct": float(100 * (t["center"] == t["same"]).mean()), "center_fewer_pct": float(100 * (t["center"] < t["same"]).mean())}
    # ---- 当たった穴の数ごと ----
    out["out_rate_per_hit_hole"] = {w: float(WAYS[w][1](q)[h].mean()) for w in WAYS}
    out["by_holes"] = []
    for k in range(1, int(n.max()) + 1):
        m = n == k; r = {"holes": k, "sites_pct": float(100 * m.mean())}
        for w in ("same", "center", "edge"):
            r["found_" + w] = float(100 * g[w][m].mean()); r["out_rate_" + w] = float(WAYS[w][1](q)[h & m[..., None]].mean())
            if w != "same": r.update(flat("points_" + w, mean_band(100. * ((g[w].astype(int) - g["same"]) * m).mean(-1))))       # 全体の差のうち、この場所から来た分（ポイント）
        out["by_holes"].append(r)
    # ---- 径と間隔を変える ----
    out["by_diameter"] = []
    for s, d in ((20., 10.), (20., 20.), (20., 24.), (20., 28.), (20., 30.), (20., 40.), (20., 60.), (10., 10.), (10., 15.), (10., 20.), (30., 30.), (30., 45.), (30., 60.)):
        a, b = near(xy, s, d); e = pct(found(a, b, u, "same")); fs = formula(s, d, "same"); r = {"step": s, "diam": d, **flat("same", mean_band(e)), "same_formula": fs}
        for w in ("center", "gentle", "inner", "edge"):
            r.update(flat("diff_" + w, mean_band(pct(found(a, b, u, w)) - e))); r["diff_" + w + "_formula"] = formula(s, d, w) - fs
        out["by_diameter"].append(r)
    # ---- 場の作り直し ----
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); a, b = near(G["xy"], 20., 30.); e = {w: pct(found(a, b, G["u"], w)) for w in WAYS}
        out["remake"].append({"seed": sd, **flat("same", mean_band(e["same"])), **flat("center", mean_band(e["center"])), **{x: y for w in ("center", "gentle", "inner", "edge") for x, y in flat("diff_" + w, mean_band(e[w] - e["same"])).items()}})
    M = {"same": out["main"]["same"][0], "center": out["main"]["center"][0], **{"diff_" + r["way"]: r["diff"] for r in out["ways"][1:]}}
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], m) for k, m in M.items()}
    out["other_way"] = {"sites": 300, "different": sum(int((slow_found(xy[:5], u, 20., 30., w) != g[w][:5]).sum()) for w in ("same", "center", "edge"))}
    (RES / "a3060_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for nm, k in (("by_way", "ways"), ("by_holes", "by_holes"), ("by_diameter", "by_diameter"), ("remake", "remake")): write_csv(RES / (nm + ".csv"), out[k])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, **{"found_" + w: int(round(v[w][i] / 5)) for w in WAYS}} for i in range(RUNS)])

    # ---- 図1：出方と主な値 ----
    lt = dict(color=LIGHT, ec=INK, hatch="//", lw=.8); fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=.28)); x = np.linspace(-1, 1, 401)
    ax = axs[0]; ax.plot(15 * x, 50 + 0 * x, color=BLUE, lw=2.4, label="どこでも同じ"); ax.fill_between(15 * x, 0, 100 * (1 - x * x), color=LIGHT, alpha=.45, lw=0); ax.plot(15 * x, 100 * (1 - x * x), color=INK, lw=1.2, label="真ん中ほど出やすい"); ax.plot(15 * x, 100 * x * x, color=INK, lw=1.2, ls="--", label="ふちほど出やすい")
    ax.set_xlabel("場所の真ん中からの距離（m）"); ax.set_ylabel("当たった穴から物が出る割合（%）"); ax.set_ylim(0, 138); ax.set_yticks(range(0, 101, 25)); ax.set_xticks((-15, -10, -5, 0, 5, 10, 15)); ax.set_xticklabels((15, 10, 5, 0, 5, 10, 15)); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2); ax.set_title("置いた出方（広さでならすとどれも50%）", fontsize=12)
    ax = axs[1]
    for i, (w, kw) in enumerate((("same", dict(color=BLUE)), ("center", lt), ("edge", dict(color="white", ec=INK)))):
        b = mean_band(v[w]); ax.bar(i, b[0], width=.56, **kw); bands(ax, [i], [b]); ax.plot(i + .38, fm[w], "D", color=GRAY, ms=6, label="式の値" if i == 0 else None); ax.text(i, b[0] + 2, num(b[0], 2) + "%", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["どこでも\n同じ", "真ん中ほど\n出やすい", "ふちほど\n出やすい"], fontsize=10); ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("径30m・20mおきの見つかる割合", fontsize=12)
    save(fig, "a3060_main.png", SRC + "細い縦線は95%の幅")

    # ---- 図2：当たった穴の数ごと ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4)); fig.subplots_adjust(wspace=.25); B = out["by_holes"]; x = np.arange(len(B)); lab = [f"{r['holes']}つ\n（{num(r['sites_pct'], 1)}%）" for r in B]
    axs[0].bar(x - .2, [r["found_same"] for r in B], width=.38, color=BLUE, label="どこでも同じ"); axs[0].bar(x + .2, [r["found_center"] for r in B], width=.38, label="真ん中ほど出やすい", **lt)
    for i, r in enumerate(B): axs[0].text(i - .2, r["found_same"] + 1.5, num(r["found_same"], 1), ha="center", fontsize=9.5); axs[0].text(i + .2, r["found_center"] + 1.5, num(r["found_center"], 1), ha="center", fontsize=9.5)
    axs[0].set_ylim(0, 122); axs[0].set_yticks(range(0, 101, 20)); axs[0].set_ylabel("見つかる割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center"); axs[0].set_title("当たった穴の数ごとの見つかる割合", fontsize=12)
    p = [r["points_center"] for r in B]; axs[1].bar(x, p, width=.5, **lt); axs[1].axhline(0, color=INK, ls=":", lw=1.2); bands(axs[1], x, [[r["points_center"], r["points_center_lo"], r["points_center_hi"]] for r in B])
    for i, w in enumerate(p): axs[1].text(i, max(w, 0) + .5, ("+" if w > 0 else "−") + num(abs(w), 2), ha="center", fontsize=10)
    axs[1].set_ylim(-3.5, 14); axs[1].set_ylabel("全体の差に占める分（ポイント）"); axs[1].set_title("全体の差は、穴が1つの場所から来る", fontsize=12)
    for ax in axs: ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=10); ax.set_xlabel("場所に当たった穴の数（かっこは場所の割合）")
    save(fig, "a3060_by_holes.png", SRC + "径30m、20mおき。右の4本を足すと全体の差になる", y=-.05)

    # ---- 図3：径を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); D = [r for r in out["by_diameter"] if r["step"] == 20]; x = [r["diam"] for r in D]
    for w, nm, kw in (("center", "真ん中ほど出やすい", dict(marker="o", mfc=LIGHT, ls="-")), ("edge", "ふちほど出やすい", dict(marker="s", mfc="white", ls="--"))):
        ax.plot(x, [r["diff_" + w] for r in D], color=INK, lw=1.3, ms=8, label=nm, zorder=3, **kw); bands(ax, x, [[r["diff_" + w + s] for s in ("", "_lo", "_hi")] for r in D])
        for r in D:
            if r["diam"] in (30, 40, 60): z = r["diff_" + w]; up = w == "center"; ax.text(r["diam"] + .8, z + (.7 if up else -1.3), ("+" if z > 0 else "−") + num(abs(z), 2), fontsize=9.5)
    ax.axhline(0, color=BLUE, lw=2, label="どこでも同じ（基準）", zorder=1); ax.set_xticks(x); ax.set_xticklabels([f"{int(d)}" for d in x]); ax.set_ylim(-9, 13); ax.set_xlim(8, 65); ax.set_xlabel("場所の径（m）"); ax.set_ylabel("どこでも同じ場所との差（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("差の向きと大きさは、出方と径で変わる")
    save(fig, "a3060_by_diameter.png", SRC + "20mおき。95%の幅は、どれも印より小さい")
    print("all_equal", out["field_check"]["all_equal"], out["other_way"], [r["points_center"] for r in B])


if __name__ == "__main__":
    main()
