"""3967 底の生き物が、表から1mm・3mmの深さまでを年に1度かきまぜるのと、年に4度かきまぜるのとでは、残る縞の数は、かきまぜないときの何%ずつに減るのか？（地層の縞）

1年の増減を4回に分けた場（種3967。1回の平均0.25mm・ばらつき1.5mm、1年の合計は共通の場と同じ平均1mm・ばらつき3mm）を使う。
年の終わりに1度だけかきまぜる場合と、4回の増減のたびにかきまぜる場合を、同じ場で比べる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SITES, YEARS, MEAN, SPREADS, FIELD_EXPECTED, field_check, rounded, make_field, draw_z, changes, heights,
                    low_after, kept, by_year, mean_ci, save, RES, DATA, BLUE, GREEN, ORANGE, LIGHT, GRAY, INK)

RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空のデータ（記事3967）。乱数の種 3967"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
DEPTHS = (1.0, 3.0)


def left_after(S, low, cuts, times, depth):
    """1年に times 度、等しい間をあけて（最後は年の終わり）表から depth mm をかきまぜたあとに残る縞の厚さ（年ごと、µm）"""
    step = cuts // times
    floor = np.repeat(low_after(S[:, ::step])[:, 1:] - int(1000 * depth), step, axis=1)
    return by_year(np.maximum(np.minimum(low[:, 1:], floor) - S[:, :-1], 0), cuts)


def run(rng, spread, cuts, jobs, sites=SITES, block=500, kind="bell", z=None):
    """jobs＝[(年に何度, 深さmm)]。場所ごとの「かきまぜないときの何%」と、1,000年の何%・厚さの減り"""
    pct = {j: [] for j in jobs}; n0 = 0; n = {j: 0 for j in jobs}; h0 = 0; h = {j: 0 for j in jobs}
    for a in range(0, sites, block):
        q = z[a:a + block] if z is not None else draw_z(rng, block, YEARS * cuts, kind)
        S = heights(changes(q, MEAN / cuts, spread / np.sqrt(cuts))); low = low_after(S)
        t = by_year(kept(S), cuts); base = (t > 0).sum(1); n0 += int(base.sum()); h0 += int(t.sum(dtype=np.int64))
        for j in jobs:
            u = left_after(S, low, cuts, *j); k = (u > 0).sum(1)
            pct[j].append(100 * k / base); n[j] += int(k.sum()); h[j] += int(u.sum(dtype=np.int64))
    out = {"sites": sites, "unmixed_pct_of_years": 100 * n0 / (sites * YEARS)}
    for j in jobs:
        v = np.concatenate(pct[j])
        out[f"{j[1]:g}mm_x{j[0]}"] = {"pct": list(mean_ci(v)), "pooled_pct": 100 * n[j] / n0, "pct_of_years": 100 * n[j] / (sites * YEARS),
                                       "thick_lost_pct": 100 * (1 - h[j] / h0), "sites_with_none": int((v == 0).sum())}
    return out


def naive_check(sites=30, years=200, cuts=4):
    """縞を1枚ずつ積み、削れた分とかきまぜた分を上から取りのぞく別の作りと、年ごとの残った厚さを照らす"""
    z = draw_z(RNG([3967, 99]), sites, years * cuts); bad = n = 0
    for s in SPREADS:
        x = changes(z, MEAN / cuts, s / np.sqrt(cuts)); S = heights(x); low = low_after(S)
        for times in (1, 2, 4):
            for depth in DEPTHS:
                u = left_after(S, low, cuts, times, depth)
                for i in range(sites):
                    st = []; top = 0
                    for k, d in enumerate(x[i].tolist()):
                        new = top + d
                        if d > 0:
                            st.append([k // cuts, top, new])
                        cut = new - int(1000 * depth) if (k + 1) % (cuts // times) == 0 else new
                        while st and st[-1][1] >= cut:
                            st.pop()
                        if st and st[-1][2] > cut:
                            st[-1][2] = cut
                        top = new
                    a = np.zeros(years, dtype=np.int64)
                    for y, l, h in st:
                        a[y] += h - l
                    bad += int((a != u[i]).sum()); n += years
    return {"years_compared": n, "mismatch": bad}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "naive_check": naive_check()}
    name = lambda s: f"{s:g}mm"
    pair = [(t, d) for d in DEPTHS for t in (1, 4)]
    # 主な比べ（増減を1年に4回）。ばらつき3mm は、年に2度と、深さを変えた値も数える
    deep = [(t, d) for d in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0) for t in (1, 4)]
    out["main"] = {name(s): run(RNG(3967), s, 4, sorted(set((deep if s == 3 else pair) + [(2, d) for d in DEPTHS]), key=lambda j: (j[1], j[0]))) for s in SPREADS}
    rem = {s: [run(RNG([3967, 40, i]), s, 4, pair) for i in range(1, 6)] for s in SPREADS}
    out["remake_range"] = {name(s): {k: [min(r[k]["pct"][0] for r in v), max(r[k]["pct"][0] for r in v)] for k in ("1mm_x1", "1mm_x4", "3mm_x1", "3mm_x4")} for s, v in rem.items()}
    # ばらつき1.5mm は主な値の2つが作り直しの範囲の外に出たので、別の種で2万か所を数える
    ten = [run(RNG([3967, 60, i]), 1.5, 4, pair) for i in range(1, 11)]
    out["sites_20000_1.5mm"] = {}
    for k in ("1mm_x1", "1mm_x4", "3mm_x1", "3mm_x4"):
        v = np.array([r[k]["pct"][0] for r in ten]); e = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        out["sites_20000_1.5mm"][k] = [float(v.mean()), float(v.mean() - e), float(v.mean() + e)]
    # 増減を1年に何回に分けるか × 年に何度かきまぜるか
    z = make_field()
    out["by_split"] = {"1": {name(s): run(None, s, 1, [(1, d) for d in (0.5, 1.0, 2.0, 3.0, 6.0)], z=z) for s in SPREADS},
                       "12": {name(s): run(RNG([3967, 20, 12]), s, 12, [(t, d) for d in DEPTHS for t in (1, 2, 4, 12)], block=250) for s in SPREADS}}
    # 増減の形（1年に4回）
    out["shapes"] = {}
    for j, (nm, k) in enumerate((("とがった山", "sharp"), ("まれに大きく削れる", "rare"), ("前の回に似る", "follow"))):
        out["shapes"][nm] = {name(s): run(RNG([3967, 50 + j]), s, 4, pair, kind=k) for s in SPREADS}
    (RES / "a3967_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 表 ----
    with open(RES / "by_setting.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["setting", "splits_per_year", "spread_mm", "mix_times_per_year", "depth_mm", "kept_pct_of_unmixed", "ci_low", "ci_high", "kept_pct_of_years"])
        def put(nm, cuts, block):
            for s in SPREADS:
                for k, v in block[name(s)].items():
                    if isinstance(v, dict):
                        d, t = k.split("mm_x"); c.writerow([nm, cuts, s, t, d] + [round(q, 4) for q in (*v["pct"], v["pct_of_years"])])
        put("主な場", 4, out["main"]); put("共通の場", 1, out["by_split"]["1"]); put("1年に12回", 12, out["by_split"]["12"])
        for nm, b in out["shapes"].items(): put(nm, 4, b)

    # ---- 図1：主な比べ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, d in zip(axes, DEPTHS):
        for i, s in enumerate(SPREADS):
            for dx, t, h in ((-.2, 1, None), (.2, 4, "///")):
                v = out["main"][name(s)][f"{d:g}mm_x{t}"]["pct"][0]
                ax.bar(i + dx, v, .37, color=COLOR[s] if t == 1 else "white", edgecolor=COLOR[s], hatch=h, linewidth=1.3)
                ax.text(i + dx, v + 1.5, f"{v:.1f}" if v >= 1 else f"{v:.2f}", ha="center", fontsize=10, color=INK)
        ax.set_xticks(range(3), [f"ばらつき\n{s:g}mm" for s in SPREADS]); ax.set_ylim(0, 106); ax.set_title(f"表から{d:g}mm までかきまぜる", fontsize=12)
    axes[0].set_ylabel("残る縞の数（かきまぜないとき＝100%）")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=GRAY, ec=GRAY, label="年に1度"), Patch(fc="white", ec=GRAY, hatch="///", label="年に4度")], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, .945))
    fig.suptitle("残る縞の数は、かきまぜる深さ・回数・ばらつきのどれでも大きく動く", y=1.0, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .92))
    save(fig, "a3967_once_or_four_times.png", SRC + "。2,000か所、1年の増減は4回に分けた")

    # ---- 図2：深さ ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); ds = [0, .5, 1, 2, 3, 4, 6]; m = out["main"]["3mm"]; rows = [["depth_mm", "once_a_year_pct", "four_times_a_year_pct"]]
    ys = {t: [100.0] + [m[f"{d:g}mm_x{t}"]["pct"][0] for d in ds[1:]] for t in (1, 4)}
    for t, st, mfc in ((1, "-", BLUE), (4, "--", "white")):
        ax.plot(ds, ys[t], st, marker="o", color=BLUE, mfc=mfc, label=f"年に{t}度")
        for d, v in list(zip(ds, ys[t]))[1:]:
            ax.text(d + (.07 if t == 1 else -.07), v + (2.5 if t == 1 else -2.5), f"{v:.1f}" if v >= 1 else f"{v:.2f}", fontsize=9.5, ha="left" if t == 1 else "right", va="bottom" if t == 1 else "top", color=INK)
    rows += [[d, round(a, 4), round(b, 4)] for d, a, b in zip(ds, ys[1], ys[4])]
    ax.set_ylim(-7, 106); ax.set_xlim(-.3, 6.5); ax.axhline(0, color=GRAY, lw=.8); ax.set_xlabel("かきまぜる深さ（mm）"); ax.set_ylabel("残る縞の数（かきまぜないとき＝100%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("深くかきまぜるほど減り、年に4度の方が早く減る（ばらつき3mm）"); save(fig, "a3967_by_depth.png", SRC + "。2,000か所、1年の増減は4回に分けた")
    with open(DATA / "by_depth_3mm.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f, lineterminator="\n").writerows(rows)

    # ---- 図3：回数 ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); rows = [["depth_mm", "splits_per_year", "mix_times_per_year", "kept_pct_of_unmixed"]]; tk = (1, 2, 4, 12)
    for d, mk in ((1, "o"), (3, "s")):
        a = [out["by_split"]["12"]["3mm"][f"{d}mm_x{t}"]["pct"][0] for t in tk]; b = [m[f"{d}mm_x{t}"]["pct"][0] for t in (1, 2, 4)]
        ax.plot(range(4), a, "-", marker=mk, color=BLUE, label=f"深さ{d}mm・増減は1年に12回"); ax.plot(range(3), b, ":", marker=mk, mfc="white", color=BLUE, label=f"深さ{d}mm・増減は1年に4回")
        for i, v in enumerate(a): ax.text(i, v + 3, f"{v:.1f}" if v >= 1 else f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
        rows += [[d, 12, t, round(v, 4)] for t, v in zip(tk, a)] + [[d, 4, t, round(v, 4)] for t, v in zip((1, 2, 4), b)]
    ax.set_xticks(range(4), [f"年に{t}度" for t in tk]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("残る縞の数（かきまぜないとき＝100%）"); ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper right")
    ax.set_title("同じ深さでも、かきまぜる回数で残る縞は大きく減る（ばらつき3mm）"); save(fig, "a3967_by_times.png", SRC + "。2,000か所。数字は、増減を1年に12回に分けた場の値")
    with open(DATA / "by_times_3mm.csv", "w", newline="", encoding="utf-8") as f: csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
