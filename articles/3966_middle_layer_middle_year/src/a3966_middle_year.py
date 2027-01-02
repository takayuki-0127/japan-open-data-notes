"""3966 厚さの真ん中の縞と、枚数の真ん中の縞を「真ん中の年」と読むと、ばらつき1.5mm・3mm・6mmのとき、それぞれ平均何年ずつ外れるのか？（地層の縞）

共通の場（場の種3957）の1か所ごとに、全部の厚さの半分の高さにある縞の年と、下から数えて真ん中の枚数にあたる縞の年を読み、500.5年との差を出す。
"""
import csv
import json
from math import pi, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (SITES, YEARS, MEAN, SPREADS, FIELD_EXPECTED, field_check, rounded, make_field, draw_z, changes, heights,
                    low_after, kept, by_year, year_at, q_inv, mean_ci, save, RES, DATA, BLUE, GREEN, ORANGE, LIGHT, GRAY, INK)

RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空のデータ（記事3966）。乱数の種 3957"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}


def read_middle(z, spread, cuts=1):
    """(厚さの真ん中の縞の年, 枚数の真ん中の縞の年, 真ん中の年)"""
    S = heights(changes(z, MEAN / cuts, spread / np.sqrt(cuts))); low = low_after(S); t = by_year(kept(S), cuts)
    by_thick = np.array([(year_at(low[i], low[i, 0] + (S[i, -1] - low[i, 0]) // 2) - 1) // cuts + 1 for i in range(len(S))])
    n = (t > 0).cumsum(1)
    by_count = np.argmax(n >= (n[:, -1:] + 1) // 2, axis=1) + 1
    return by_thick, by_count, (t.shape[1] + 1) / 2


def summary(z, spread, cuts=1, full=False):
    a, b, m = read_middle(z, spread, cuts); ea, eb = np.abs(a - m), np.abs(b - m)
    d = {"thick": list(mean_ci(ea)), "count": list(mean_ci(eb)), "gap": list(mean_ci(ea - eb)),
         "count_nearer_pct": float(100 * (eb < ea).mean()), "count_farther_pct": float(100 * (eb > ea).mean()), "same_pct": float(100 * (eb == ea).mean())}
    if full:
        near, far = eb < ea, eb > ea
        d.update({"gap_when_count_nearer": float((ea - eb)[near].mean()), "gap_when_count_farther": float((eb - ea)[far].mean()),
                  "thick_signed": list(mean_ci(a - m)), "count_signed": list(mean_ci(b - m)),
                  "same_side_pct": float(100 * ((a - m) * (b - m) > 0).mean()),
                  "thick_median": float(np.median(ea)), "count_median": float(np.median(eb)),
                  "thick_q90": float(q_inv(ea, .9)), "count_q90": float(q_inv(eb, .9)),
                  "thick_over100_pct": float(100 * (ea > 100).mean()), "count_over100_pct": float(100 * (eb > 100).mean()),
                  "thick_within10_pct": float(100 * (ea <= 10).mean()), "count_within10_pct": float(100 * (eb <= 10).mean())})
    return d


def naive_check(z, spread=3.0, sites=100):
    """縞を1枚ずつ積み、削れた分を上から取りのぞく別の作りで、2つの真ん中の縞の年を照らす"""
    a, b, _ = read_middle(z[:sites], spread); x = changes(z[:sites], MEAN, spread); bad_a = bad_b = 0
    for i in range(sites):
        st = []; top = 0
        for y, d in enumerate(x[i].tolist(), 1):
            new = top + d
            if d > 0:
                st.append([y, top, new])
            while st and st[-1][1] >= new:
                st.pop()
            if st and st[-1][2] > new:
                st[-1][2] = new
            top = new
        half = sum(h - l for _, l, h in st) // 2; acc = 0
        for y, l, h in st:
            acc += h - l
            if acc > half:
                break
        bad_a += y != a[i]; bad_b += st[(len(st) + 1) // 2 - 1][0] != b[i]
    return {"sites": sites, "mismatch_thick": int(bad_a), "mismatch_count": int(bad_b)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = make_field(); out["naive_check"] = naive_check(z)
    out["main"] = {f"{s:g}mm": {**summary(z, s, full=True), "formula_thick": s * sqrt(YEARS) / 2 * sqrt(2 / pi) / MEAN} for s in SPREADS}
    raw = {s: read_middle(z, s) for s in SPREADS}

    rem = {s: [] for s in SPREADS}
    for i in range(1, 6):
        q = draw_z(RNG([3966, i]))
        for s in SPREADS:
            rem[s].append(summary(q, s))
    rng = lambda v: [min(v), max(v)]
    out["remake"] = {f"{s:g}mm": {"thick": rng([r["thick"][0] for r in v]), "count": rng([r["count"][0] for r in v]), "gap": rng([r["gap"][0] for r in v]),
                                  "count_nearer_pct": rng([r["count_nearer_pct"] for r in v])} for s, v in rem.items()}
    more = {s: [[], [], []] for s in SPREADS}
    for i in range(101, 111):
        q = draw_z(RNG([3966, i]))
        for s in SPREADS:
            a, b, m = read_middle(q, s); more[s][0].append(np.abs(a - m)); more[s][1].append(np.abs(b - m)); more[s][2].append(a - m)
    out["sites_20000"] = {}
    for s, (a, b, d) in more.items():
        a, b, d = np.concatenate(a), np.concatenate(b), np.concatenate(d)
        out["sites_20000"][f"{s:g}mm"] = {"thick": list(mean_ci(a)), "count": list(mean_ci(b)), "gap": list(mean_ci(a - b)), "thick_signed": list(mean_ci(d)), "count_nearer_pct": float(100 * (b < a).mean()), "count_farther_pct": float(100 * (b > a).mean())}

    out["shapes"] = {}
    for j, (name, k) in enumerate((("とがった山", "sharp"), ("まれに大きく削れる", "rare"), ("前の年に似る", "follow"))):
        q = draw_z(RNG([3966, 10 + j]), kind=k)
        out["shapes"][name] = {f"{s:g}mm": summary(q, s) for s in SPREADS}
    out["years"] = {}
    for y, n in ((500, 2000), (2000, 2000), (4000, 500)):
        q = draw_z(RNG([3966, 30, y]), n, y)
        out["years"][str(y)] = {"sites": n, **{f"{s:g}mm": summary(q, s) for s in SPREADS}}
        del q
    out["split_year_1000_sites"] = {}
    for c in (2, 4):
        q = draw_z(RNG([3966, 20, c]), 1000, YEARS * c)
        out["split_year_1000_sites"][str(c)] = {f"{s:g}mm": summary(q, s, c) for s in SPREADS}
        del q
    (RES / "a3966_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 表 ----
    with open(RES / "by_setting.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["setting", "sites", "spread_mm", "thick_middle_off_years", "count_middle_off_years", "gap_years", "gap_low", "gap_high", "count_nearer_pct"])
        def put(name, n, block):
            for s in SPREADS:
                d = block[f"{s:g}mm"]; c.writerow([name, n, s] + [round(v, 4) for v in (d["thick"][0], d["count"][0], *d["gap"], d["count_nearer_pct"])])
        put("主な場", SITES, out["main"]); put("別の種で2万か所", 20000, out["sites_20000"])
        for name, b in out["shapes"].items(): put(name, SITES, b)
        for y, b in out["years"].items(): put(f"{y}年分", b["sites"], b)
        for q, b in out["split_year_1000_sites"].items(): put(f"増減を1年に{q}回に分ける", 1000, b)
    with open(DATA / "years_read_by_site.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["site"] + [f"{k}_year_{s:g}mm" for s in SPREADS for k in ("thick", "count")])
        for i in range(SITES):
            c.writerow([i + 1] + [int(raw[s][k][i]) for s in SPREADS for k in (0, 1)])

    # ---- 図1：外れの平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for i, s in enumerate(SPREADS):
        d = out["main"][f"{s:g}mm"]
        for dx, k, mfc in ((-.13, "thick", COLOR[s]), (.13, "count", "white")):
            v = d[k]; ax.errorbar(i + dx, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, lw=1.2, capsize=5, zorder=2)
            ax.plot(i + dx, v[0], "o", ms=7, mfc=mfc, mec=COLOR[s], mew=1.8, zorder=3)
            ax.text(i + dx * (2.1 if dx < 0 else 1.6), v[0], f"{v[0]:.1f}年", va="center", ha="right" if dx < 0 else "left", fontsize=10.5, color=INK)
        ax.hlines(d["formula_thick"], i - .13 - .1, i - .13 + .1, color=INK, ls=":", lw=1.6, zorder=4)
    ax.plot([], [], "o", ms=10, mfc=GRAY, mec=GRAY, label="厚さの真ん中の縞"); ax.plot([], [], "o", ms=10, mfc="white", mec=GRAY, mew=2, label="枚数の真ん中の縞")
    ax.plot([], [], ":", color=INK, label="厚さの真ん中の式の目安"); ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(range(3), [f"ばらつき{s:g}mm" for s in SPREADS]); ax.set_xlim(-.55, 2.55); ax.set_ylim(0, 92); ax.set_ylabel("真ん中の年（500.5年）からの外れの平均（年）")
    ax.set_title("真ん中の縞の年は、ばらつきが大きいほど真ん中の年から外れる")
    save(fig, "a3966_years_off.png", SRC + "。2,000か所。縦の線は平均の95%の幅")

    # ---- 図2：読んだ年の散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.6), sharex=True, sharey=True); bins = np.arange(200, 811, 15)
    for ax, s in zip(axes, SPREADS):
        a, b, _ = raw[s]; w = np.full(len(a), 100 / len(a))
        ax.hist(a, bins, weights=w, color=COLOR[s], alpha=.45, label="厚さの真ん中"); ax.hist(b, bins, weights=w, histtype="step", color=INK, lw=1.3, label="枚数の真ん中")
        ax.axvline(500.5, color=GRAY, lw=1.2); ax.set_title(f"ばらつき{s:g}mm", fontsize=11, loc="left"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_ylabel("場所の割合（%）")
    axes[-1].set_xlabel("真ん中の縞の年（灰色の線が500.5年。横の1区切りは15年）"); fig.suptitle("真ん中の縞から読んだ年の散らばり", y=1.0, fontsize=13); fig.tight_layout()
    cut = {s: int(((raw[s][0] < 200) | (raw[s][0] >= 800) | (raw[s][1] < 200) | (raw[s][1] >= 800)).sum()) for s in SPREADS}
    save(fig, "a3966_year_spread.png", SRC + f"。2,000か所。図の外に出た場所：1.5mm {cut[1.5]}・3mm {cut[3.0]}・6mm {cut[6.0]}か所")

    # ---- 図3：1か所ごとの差 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); a, b, m = raw[3.0]; g = np.abs(a - m) - np.abs(b - m); bins = np.arange(.5, 61, 5); w = np.full(len(g), 100 / len(g))
    ax.hist(g[g > 0], bins, weights=w[g > 0], color=BLUE, label=f"枚数の真ん中の方が近い {100 * (g > 0).mean():.2f}%")
    ax.hist(g[g < 0], -bins[::-1], weights=w[g < 0], color="white", edgecolor=BLUE, hatch="///", label=f"厚さの真ん中の方が近い {100 * (g < 0).mean():.2f}%")
    ax.axvline(0, color=INK, lw=1); ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_ylim(0, 17)
    ax.set_xlabel("厚さの真ん中の外れ − 枚数の真ん中の外れ（年）"); ax.set_ylabel("場所の割合（%）"); ax.set_title("1か所ずつでは、どちらが近いかは入れかわる（ばらつき3mm）")
    save(fig, "a3966_which_is_nearer.png", SRC + f"。2,000か所。同じ外れ {int((g == 0).sum())}か所は塗っていない。図の外 {int((np.abs(g) > 60).sum())}か所")


if __name__ == "__main__":
    main()
