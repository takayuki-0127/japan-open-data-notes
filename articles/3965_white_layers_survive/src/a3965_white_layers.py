"""3965 50年に1度ほどの割合で来る、厚さ3mm・10mmの白い縞は、1,000年後まで何%ずつ残り、ふつうの年の何倍、ふつうにつもった年の何倍残りやすいのか？（地層の縞）

共通の場（場の種3957）の増減のうち、毎年2%の割合で選んだ年を白い年にし、その年の増減を＋3mm か＋10mm に置きかえる。
主な値は、2,000か所を10組（2万か所）数えて出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SITES, YEARS, MEAN, SPREADS, FIELD_EXPECTED, field_check, rounded, make_field, draw_z, changes, heights,
                    low_after, kept, by_year, mean_ci, save, RES, DATA, BLUE, GREEN, ORANGE, BROWN, LIGHT, GRAY, INK)

RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空のデータ（記事3965）。乱数の種 3965"
WIDTHS = (3, 10)
SHARE = 0.02
KEYS = ("white", "plain", "rise", "same_thick", "times_plain", "times_rise", "rise_thick_mm", "white_share_of_kept", "seen_gap_years")


def white(W, z, spread, w, cuts=1):
    """W＝白い年の表（場所×年）。白い年は、増減を全部やめて年の始めに＋w mm"""
    n = len(z)
    x = changes(z, MEAN / cuts, spread / np.sqrt(cuts)).reshape(n, YEARS, cuts)
    x[W] = 0
    x[W, 0] = int(1000 * w)
    year = x.sum(2)
    left = by_year(kept(heights(x.reshape(n, -1))), cuts) > 0
    up = (year > 0) & ~W
    near = ~W & (np.abs(year - 1000 * w) < 500)
    pct = lambda a, b: float(100 * (left & a).sum() / b.sum())
    d = {"white": pct(W, W), "plain": pct(~W, ~W), "rise": pct(up, up), "same_thick": pct(near, near) if near.any() else None,
         "rise_thick_mm": float(year[up].mean() / 1000), "white_share_of_kept": float(100 * (left & W).sum() / left.sum()),
         "seen_gap_years": float(YEARS * n / (left & W).sum())}
    d["times_plain"], d["times_rise"] = d["white"] / d["plain"], d["white"] / d["rise"]
    return d


def pick(seed, n=SITES):
    return RNG(seed).random((n, YEARS)) < SHARE


def every50(seed, n=SITES):
    """ちょうど50年ごと。始めの白い年だけ、場所ごとに1〜50年からでたらめに選ぶ"""
    first = RNG(seed).integers(0, 50, n)
    return (np.arange(YEARS)[None, :] - first[:, None]) % 50 == 0


def pool(rows):
    """組ごとの値を合わせる：［平均・幅の下・幅の上］。何倍は平均どうしの比"""
    out = {k: list(mean_ci([r[k] for r in rows])) for k in KEYS if k not in ("times_plain", "times_rise") and rows[0][k] is not None}
    out["times_plain"] = out["white"][0] / out["plain"][0]
    out["times_rise"] = out["white"][0] / out["rise"][0]
    out["groups"] = len(rows)
    out["groups_white_lower_than_rise"] = int(sum(r["white"] < r["rise"] for r in rows))
    return out


def naive_check():
    """縞を1枚ずつ積み、削れた分を上から取りのぞく別の作りと、残った年を照らす"""
    z = make_field()[:40]; bad = n = 0
    for w in WIDTHS:
        W = pick([3965, w])[:40]
        x = changes(z, MEAN, 3.0); x[W] = 1000 * w
        t = kept(heights(x)) > 0
        for i in range(len(x)):
            st = []; top = 0
            for y, d in enumerate(x[i].tolist()):
                new = top + d
                if d > 0:
                    st.append((y, top))
                while st and st[-1][1] >= new:
                    st.pop()
                top = new
            a = np.zeros(YEARS, bool); a[[y for y, _ in st]] = True
            bad += int((a != t[i]).sum()); n += YEARS
    return {"years_compared": n, "mismatch": bad}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "naive_check": naive_check()}
    z = make_field()
    out["field_2000"] = {f"{s:g}mm": {f"white{w}mm": white(pick([3965, w]), z, s, w) for w in WIDTHS} for s in SPREADS}
    out["other_white_thickness"] = {f"white{w}mm": white(pick([3965, w]), z, 3.0, w) for w in (1, 5, 20)}
    del z

    remake = {f"{s:g}mm": {f"white{w}mm": [] for w in WIDTHS} for s in SPREADS}
    for i in range(1, 6):
        z = draw_z(RNG([3965, i]))
        for s in SPREADS:
            for w in WIDTHS:
                remake[f"{s:g}mm"][f"white{w}mm"].append(white(pick([3965, w, i]), z, s, w))
    out["remake_range"] = {s: {w: {k: [min(r[k] for r in v), max(r[k] for r in v)] for k in ("white", "plain", "rise", "times_plain", "times_rise")}
                               for w, v in q.items()} for s, q in remake.items()}

    grid = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
    big = {s: {w: [] for w in WIDTHS} for s in grid}; reg = {w: [] for w in WIDTHS}
    for i in range(101, 111):
        z = draw_z(RNG([3965, i]))
        for w in WIDTHS:
            W = pick([3965, w, i])
            for s in grid:
                big[s][w].append(white(W, z, s, w))
            reg[w].append(white(every50([3965, 50, w, i]), z, 3.0, w))
    out["sites_20000"] = {f"{s:g}mm": {f"white{w}mm": pool(v) for w, v in q.items()} for s, q in big.items()}
    out["every_50_years_20000"] = {f"white{w}mm": pool(v) for w, v in reg.items()}

    out["shapes"] = {}
    for j, (name, k) in enumerate((("とがった山", "sharp"), ("まれに大きく削れる", "rare"), ("前の年に似る", "follow"))):
        z = draw_z(RNG([3965, 10 + j]), kind=k)
        out["shapes"][name] = {f"white{w}mm": white(pick([3965, 10 + j, w]), z, 3.0, w) for w in WIDTHS}

    # 1年を分ける。始めの2行は1,000か所、続きは4回・12回を1万か所・5,000か所
    out["split_year_1000"] = {}
    for c in (2, 4):
        z = draw_z(RNG([3965, 21, c]), 1000, YEARS * c)
        out["split_year_1000"][str(c)] = {f"white{w}mm": white(pick([3965, 20, c, w], 1000), z, 3.0, w, c) for w in WIDTHS}
    out["split_year_more"] = {}
    for c, n in ((4, 1000), (12, 500)):
        rows = {w: [] for w in WIDTHS}
        for i in range(1, 11):
            z = draw_z(RNG([3965, 22, c, i]), n, YEARS * c)
            for w in WIDTHS:
                rows[w].append(white(pick([3965, 23, c, w, i], n), z, 3.0, w, c))
        out["split_year_more"][str(c)] = {"sites": n * 10, **{f"white{w}mm": pool(v) for w, v in rows.items()}}
    (RES / "a3965_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 表 ----
    with open(RES / "by_spread.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["spread_mm", "white_mm", "white_pct", "white_pct_low", "white_pct_high", "plain_year_pct", "rise_year_pct", "times_plain", "times_rise", "rise_year_thick_mm"])
        for s in grid:
            for w in WIDTHS:
                p = out["sites_20000"][f"{s:g}mm"][f"white{w}mm"]
                c.writerow([s, w] + [round(v, 4) for v in (*p["white"], p["plain"][0], p["rise"][0], p["times_plain"], p["times_rise"], p["rise_thick_mm"][0])])
    with open(DATA / "groups_20000.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["spread_mm", "white_mm", "group", "white_pct", "plain_year_pct", "rise_year_pct"])
        for s in grid:
            for w in WIDTHS:
                for g, r in enumerate(big[s][w], 1):
                    c.writerow([s, w, g] + [round(r[k], 4) for k in ("white", "plain", "rise")])

    # ---- 図1：残る割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, w in zip(axes, WIDTHS):
        for i, s in enumerate(SPREADS):
            p = out["sites_20000"][f"{s:g}mm"][f"white{w}mm"]
            v = [p["plain"][0], p["rise"][0], p["white"][0]]
            ax.bar(i - .27, v[0], .25, color="white", edgecolor=LIGHT, linewidth=1.8, label="ふつうの年（削れた年も入る）" if i == 0 else None)
            ax.bar(i, v[1], .25, color=LIGHT, label="ふつうにつもった年" if i == 0 else None)
            ax.bar(i + .27, v[2], .25, color=BROWN, label="白い縞の年" if i == 0 else None)
            for dx, q in zip((-.27, 0, .27), v):
                ax.text(i + dx, q + 1.2, f"{q:.2f}" if 99.95 <= q < 100 else f"{q:.1f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(3), [f"ばらつき\n{s:g}mm" for s in SPREADS]); ax.set_ylim(0, 112); ax.set_title(f"白い縞の厚さ {w}mm", fontsize=12)
    axes[0].set_ylabel("1,000年後まで残る割合（%）")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .94), fontsize=10)
    fig.suptitle("3mm の白い縞は、ばらつき6mm の場ではふつうにつもった年より残りにくい", y=1.0, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, "a3965_kept_share.png", SRC + "。2万か所")

    # ---- 図2：つもった年の何倍か ----
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for w, st, mk in ((3, "-", "o"), (10, "--", "s")):
        y = [out["sites_20000"][f"{s:g}mm"][f"white{w}mm"]["times_rise"] for s in grid]
        ax.plot(grid, y, st, color=BROWN, marker=mk, mfc=BROWN if w == 3 else "white", label=f"白い縞 {w}mm")
        for s, q in zip(grid, y):
            ax.text(s, q + (.05 if w == 10 or s == 3 else -.05), f"{q:.2f}", ha="center", va="bottom" if w == 10 or s == 3 else "top", fontsize=9.5, color=INK)
    ax.axhline(1, color=GRAY, lw=1); ax.text(6.28, 1.02, "1倍：つもった年と同じ", fontsize=9.5, color=INK, ha="right")
    ax.set_xlabel("1年の増減のばらつき（mm）"); ax.set_ylabel("残る割合は、ふつうにつもった年の何倍か")
    ax.set_ylim(0, 1.75); ax.set_xlim(1.2, 6.3); ax.set_title("つもった年と比べた残りやすさは、ばらつきで1倍をまたぐ"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a3965_times_by_spread.png", SRC + "。2万か所")

    # ---- 図3：1か所の中の白い年 ----
    z = make_field(); fig, axes = plt.subplots(3, 1, figsize=(9.5, 4.6), sharex=True); W = pick([3965, 3])
    share, marks = [], []
    for s in SPREADS:
        x = changes(z, MEAN, s); x[W] = 3000; marks.append(kept(heights(x)) > 0); share.append(100 * (marks[-1] & W).sum() / W.sum())
    n = W.sum(1); err = sum(np.abs(100 * (m & W).sum(1) / np.maximum(n, 1) - q) for m, q in zip(marks, share)) + 1000 * (n != 20)
    site = int(np.argmin(err)); yrs = np.flatnonzero(W[site]) + 1; rows = [["site_index", "year"] + [f"kept_{s:g}mm" for s in SPREADS]]
    for ax, s, m in zip(axes, SPREADS, marks):
        k = m[site][yrs - 1]
        ax.vlines(yrs[k], 0, 1, color=BROWN, lw=2.6); ax.vlines(yrs[~k], 0, 1, color=GRAY, lw=1.6, linestyles=(0, (2, 2)))
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, YEARS)
        ax.set_title(f"ばらつき{s:g}mm：20枚のうち{int(k.sum())}枚が残る", fontsize=11, loc="left")
    axes[0].vlines([], 0, 1, color=BROWN, lw=2.6, label="残った"); axes[0].vlines([], 0, 1, color=GRAY, lw=1.6, linestyles=(0, (2, 2)), label="消えた")
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=10)
    for i, y in enumerate(yrs):
        rows.append([site + 1, int(y)] + [int(m[site][y - 1]) for m in marks])
    axes[-1].set_xlabel("白い縞がついた年（1〜1,000年）")
    fig.suptitle("3mm の白い縞がついた年と、残った年（1か所）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3965_one_site.png", SRC + "。白い年が20回で、残った割合が2,000か所の値にいちばん近い場所を選んだ")
    with open(DATA / "one_site_white_years.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
