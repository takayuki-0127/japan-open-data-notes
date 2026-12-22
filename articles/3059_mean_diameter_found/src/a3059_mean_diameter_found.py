"""3059 見つかった場所の径の平均は、本当の平均25mより何%大きく出るか（試し掘りの間隔）

径10・20・30・40mの場所を5か所ずつ置き、20mおきに掘る。平均の大きさは式で決まる。1回ごとの振れと、間隔・物の出る割合・径の置き方を変えたときの値を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hit_count, found_by_count, area_share, mean_band, boot_band, q_inv, round_half_up, field_check, rounded,
                    save, FIELD_EXPECTED, DIAMS, RUNS, LAND, DATA, RES, BLUE, GRAY, INK)

NO = 3059
SRC = "出典：作成者が置いた架空のデータ（記事3059）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種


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


def big(x, y, t):
    """平均の径が、本当の平均より何%大きいか"""
    return 100 * (x / y / t - 1)


def formula(step, p, w=(1, 1, 1, 1)):
    """式：径ごとの見つかる割合（%）と、見つかった場所の径の平均、本当の平均より何%大きいか。w は径ごとの場所の数の比"""
    r = np.array([area_share(d, step, p) for d in DIAMS]); w = np.array(w, float); d = np.array(DIAMS); m = (w * r * d).sum() / (w * r).sum(); t = (w * d).sum() / w.sum()
    return {"found": [float(100 * v) for v in r], "mean": float(m), "bigger": float(100 * (m / t - 1)), "share": [float(v) for v in 100 * w * r / (w * r).sum()]}


def formula_even(step, p):
    """式：10〜40mのどの径も同じ割合のとき（径を0.5mずつに区切って平均）"""
    d = 10.25 + .5 * np.arange(60); r = np.array([area_share(k, step, p, cells=400) for k in d]); m = (r * d).sum() / r.sum()
    return {"mean": float(m), "bigger": float(100 * (m / d.mean() - 1))}


def survey(xy, u, d, step, p):
    dd = np.broadcast_to(d, u.shape[:2]); f = found_by_count(hit_count(xy, dd, step), u, p); x, y, t = (f * dd).sum(1), f.sum(1), dd.mean(1)
    return f, {"mean": boot_band(lambda a, b: a / b, x, y), "bigger": boot_band(big, x, y, t), "found_sites": mean_band(y), "true_mean": float(t.mean())}


def slow_found(xy, u, d, step, p):
    """別の作り：土地の穴を下の列から左から右へ全部並べ、当たった順に値を当てて見つかったかを決める"""
    g = (np.arange(int(LAND / step)) + .5) * step; out = np.zeros(xy.shape[:-1], bool)
    for r in range(xy.shape[0]):
        for k in range(xy.shape[1]):
            h = []
            for a in g:
                for b in g:
                    dx = (a - xy[r, k, 0] + LAND / 2) % LAND - LAND / 2; dy = (b - xy[r, k, 1] + LAND / 2) % LAND - LAND / 2
                    if dx * dx + dy * dy < d[k] ** 2 / 4: h.append((dy, dx))
            out[r, k] = any(u[r, k, i] < p for i in range(len(h)))
    return out


def main():
    out = {"field_check": check_field()}; F = make_field(); xy, u, d = F["xy"], F["u"], F["d"]
    f, S = survey(xy, u, d, 20., .5); fm = formula(20., .5); y = f.sum(1); out["main"] = {**S, "formula": fm}
    out["by_diameter"] = [{"diam": k, "true_share": 25.0, **flat("found_pct", mean_band(pct(f[:, d == k]))), "found_pct_formula": fm["found"][i], **flat("share", boot_band(lambda a, b: 100 * a / b, f[:, d == k].sum(1), y)), "share_formula": fm["share"][i]} for i, k in enumerate(DIAMS)]
    e = (f * d).sum(1) / np.maximum(y, 1); ok = y > 0
    out["one_run"] = {"runs_without_find": int((~ok).sum()), "q10": float(q_inv(e[ok], .1)), "q50": float(q_inv(e[ok], .5)), "q90": float(q_inv(e[ok], .9)), "above25_pct": float(100 * (e > 25).mean()), "at_or_below25_runs": int((e[ok] <= 25).sum()),
                      "found_sites_q10": float(q_inv(y, .1)), "found_sites_q90": float(q_inv(y, .9))}
    # 間隔と物の出る割合
    out["cases"] = []
    for s in (30., 20., 10.):
        for p in (.2, .5, 1.):
            g, c = survey(xy, u, d, s, p); q = formula(s, p)
            out["cases"].append({"step": s, "out": p, **flat("mean", c["mean"]), **flat("bigger", c["bigger"]), "bigger_formula": q["bigger"], **flat("found_sites", c["found_sites"]), "found_pct_d10": float(100 * g[:, d == 10].mean()), "found_pct_d40": float(100 * g[:, d == 40].mean())})
    out["rare_limit"] = {"mean": float(sum(k ** 3 for k in DIAMS) / sum(k ** 2 for k in DIAMS))}; out["rare_limit"]["bigger"] = 100 * (out["rare_limit"]["mean"] / 25 - 1)      # 物がめったに出ないとき、見つかりやすさは場所の面積に比例する
    out["always_hit_step"] = float(DIAMS[0] / np.sqrt(2)); out["step6_always_out_formula"] = formula(6., 1.)
    # 径の置き方
    c = 10 + 30 * np.random.default_rng([NO, 4]).random(u.shape[:2]); a = survey(xy, u, c, 20., .5)[1]
    b = survey(xy, u, np.repeat(DIAMS, (8, 6, 4, 2)), 20., .5)[1]; z = survey(xy, u, np.repeat(DIAMS, (2, 4, 6, 8)), 20., .5)[1]
    out["other_sizes"] = [{"sizes": nm, "true_mean": v["true_mean"], **flat("mean", v["mean"]), **flat("bigger", v["bigger"]), "bigger_formula": q["bigger"]} for nm, v, q in
                          (("10〜40mのどれも同じ割合", a, formula_even(20., .5)), ("8・6・4・2か所（小さい方が多い）", b, formula(20., .5, (8, 6, 4, 2))), ("2・4・6・8か所（大きい方が多い）", z, formula(20., .5, (2, 4, 6, 8))))]
    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); g, v = survey(G["xy"], G["u"], d, 20., .5); w = (g * d).sum(1) / np.maximum(g.sum(1), 1)
        out["remake"].append({"seed": sd, **flat("mean", v["mean"]), **flat("bigger", v["bigger"]), "above25_pct": float(100 * (w > 25).mean())})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], m) for k, m in (("mean", S["mean"][0]), ("bigger", S["bigger"][0]), ("above25_pct", out["one_run"]["above25_pct"]))}
    out["other_way"] = {"sites": 200, "different": int((slow_found(xy[:10], u, d, 20., .5) != f[:10]).sum())}
    (RES / "a3059_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_diameter.csv", out["by_diameter"]); write_csv(RES / "by_case.csv", out["cases"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "found_sites": int(y[i]), "mean_diameter": float(e[i])} for i in range(RUNS)])

    # ---- 図1：径ごとの割合 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4)); B = out["by_diameter"]; x = range(4)
    for ax, k, yl, top, t in ((axs[0], "found_pct", "見つかる割合（%）", 104, "大きい場所ほど見つかる"), (axs[1], "share", "見つかった場所の中の割合（%）", 52, "見つかった中では大きい場所が多い")):
        ax.bar(x, [r[k] for r in B], width=.56, color=BLUE, label="数えた値"); bands(ax, x, [[r[k], r[k + "_lo"], r[k + "_hi"]] for r in B])
        ax.plot([i + .38 for i in x], [r[k + "_formula"] for r in B], "D", color=GRAY, ms=6, label="式の値")
        for i, r in enumerate(B): ax.text(i, r[k] + top * .02, num(r[k], 1) + "%", ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85), zorder=5)
        ax.set_xticks(x); ax.set_xticklabels([f"径{int(v)}m" for v in DIAMS]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(t, fontsize=12)
    axs[1].axhline(25, color=GRAY, ls="--", lw=1.6, label="本当の割合（25%ずつ）", zorder=0); [ax.legend(frameon=False, fontsize=9.5, loc="upper left") for ax in axs]
    save(fig, "a3059_by_diameter.png", SRC + "20mおき、当たった穴の50%で物が出る。細い縦線は95%の幅")

    # ---- 図2：1回ごとの平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.hist(e[ok], bins=np.arange(20, 40.5, .5), color=BLUE, ec="white", lw=.5, label="1回ごとの平均の径"); top = ax.get_ylim()[1] * 1.15
    ax.axvline(25, color=GRAY, ls="--", lw=2, label="本当の平均 25m"); ax.axvline(fm["mean"], color=GRAY, lw=2, label=f"式の値 {num(fm['mean'], 2)}m"); ax.set_ylim(0, top)
    ax.set_xlabel("見つかった場所の径の平均（m）"); ax.set_ylabel("回の数（5,000回のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("1回ごとに見ても、ほとんどの回で25mより大きく出る")
    save(fig, "a3059_by_run.png", SRC + "20mおき、当たった穴の50%で物が出る。0.5mごとに数えた。径が4通りなので、平均はとびとびの値になる")

    # ---- 図3：間隔と物の出る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for p, ls, mk in ((.2, ":", "^"), (.5, "-", "o"), (1., "--", "s")):
        r = [c for c in out["cases"] if c["out"] == p]; ax.plot(range(3), [c["bigger"] for c in r], color=BLUE, ls=ls, marker=mk, ms=7, lw=2, label=f"{int(100 * p)}%"); bands(ax, range(3), [[c["bigger"], c["bigger_lo"], c["bigger_hi"]] for c in r])
        for i, c in enumerate(r): ax.text(i + (.07 if i else -.07), c["bigger"] + ((.9 if p < 1 else .7 if i < 2 else -2.0) if i else (.7 if p == .2 else -.7)), num(c["bigger"], 1) + "%", fontsize=9.5, ha="left" if i else "right")
    ax.set_xticks(range(3)); ax.set_xticklabels(["30mおき", "20mおき", "10mおき"]); ax.set_xlim(-.4, 2.4); ax.set_ylim(0, 40); ax.set_ylabel("本当の平均25mより大きく出る分（%）"); ax.legend(frameon=False, fontsize=9.5, title="当たった穴から物が出る割合", loc="lower left"); ax.set_title("ゆがみは間隔を縮めると小さくなるが、物が出にくいと残る")
    save(fig, "a3059_by_step.png", SRC + "径10・20・30・40mを5か所ずつ。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["other_way"], out["one_run"])


if __name__ == "__main__":
    main()
