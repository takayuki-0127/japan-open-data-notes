"""3012 近い音の組も「似ている」に入れると、偶然の組と、同じ元から分かれた言葉の組は何倍に増えるか（似た語の偶然）

共通の場（場の種3009）の20,000組・100語。同じ元から分かれた言葉は、分かれて5千年を主にする。
近い音は 音1と2、3と4、5と6、7と8、9と10、11と12。この場面で足す乱数はない（場の乱数だけを使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, related, same, chance_one, tail, line_of, mean_band, ratio_band, q_inv, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, KEEP, SHIFT, DATA, RES, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3012）。"
REMAKE = [300901, 300902, 300903]
Q1, Q2 = chance_one(), chance_one(near=True)        # つながりのない1組がそろう割合（同じ音だけ・近い音も）
L1, L2 = line_of(100, Q1), line_of(100, Q2)


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def avg(x):
    """平均・幅の下・幅の上"""
    return list(mean_band(x))


def pct(x):
    return avg(np.asarray(x) * 100.0)


def rat(x, y):
    """平均どうしの比・幅の下・幅の上"""
    return list(ratio_band(x, y))


def swing(x):
    """1つの組での振れ（5%点・95%点）"""
    return [float(q_inv(x, .05)), float(q_inv(x, .95))]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def whisker(ax, x, m, scale=1.0):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1] * scale, m[2] * scale], color=INK, lw=1)


def one_same(years, shift):
    """同じ元から分かれた1組が、同じ音だけでそろう割合（式）"""
    r, c = KEEP ** (2 * years), (1 + (1 - 2 * shift) ** (2 * years)) / 2
    return r * c * c + (1 - r) * Q1


def one_near(years):
    """近い音も入れてそろう割合（式）。残った語は近い音の中でしか変わらないので、必ずそろう"""
    r = KEEP ** (2 * years)
    return r + (1 - r) * Q2


def border(years, n=100):
    """見分ける割合が、同じ音だけと近い音もで等しくなる「音の変わりやすさ」（式。0〜10%の間を2つに割って探す）"""
    l1, l2 = line_of(n, Q1), line_of(n, Q2)
    goal = tail(n, one_near(years), l2)
    lo, hi = 0.0, 0.1
    if tail(n, one_same(years, lo), l1) < goal or tail(n, one_same(years, hi), l1) > goal:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if tail(n, one_same(years, mid), l1) > goal:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    a, b = f["a"][:, :100], f["b"][:, :100]
    x, y = same(a, b).sum(1), same(a, b, near=True).sum(1)
    out["lines"] = {"same": L1, "near": L2, "same_formula_pct": tail(100, Q1, L1) * 100, "near_formula_pct": tail(100, Q2, L2) * 100,
                    "same_counted_pct": pct(x >= L1), "near_counted_pct": pct(y >= L2), "near_on_old_line_pct": pct(y >= L1),
                    "near_on_old_line_formula_pct": tail(100, Q2, L1) * 100}
    out["chance"] = {"same_mean": avg(x), "near_mean": avg(y), "times": rat(y, x), "added": avg(y - x), "formula_same": 100 * Q1, "formula_near": 100 * Q2, "formula_times": Q2 / Q1,
                     "same_swing": swing(x), "near_swing": swing(y)}

    # ---- 分かれた年数 ----
    yr = []
    for T in (3, 5, 8, 9, 10, 12):
        ra, rb, both = related(f, T, words=100)
        u, v = same(ra, rb), same(ra, rb, near=True)
        us, vs = u.sum(1), v.sum(1)
        d1, d2 = us >= L1, vs >= L2
        yr.append({"years": T, "same_mean": avg(us), "near_mean": avg(vs), "times": rat(vs, us), "added": avg(vs - us),
                   "formula_same": 100 * one_same(T, SHIFT), "formula_near": 100 * one_near(T), "formula_times": one_near(T) / one_same(T, SHIFT),
                   "both_same_mean": avg((u & both).sum(1)), "both_near_mean": avg((v & both).sum(1)), "both_times": rat((v & both).sum(1), (u & both).sum(1)),
                   "chance_part_same_pct": [z * 100 for z in rat((u & ~both).sum(1), us)], "chance_part_near_pct": [z * 100 for z in rat((v & ~both).sum(1), vs)],
                   "detect_same": pct(d1), "detect_near": pct(d2), "detect_diff": pct(d2.astype(float) - d1),
                   "detect_same_formula": tail(100, one_same(T, SHIFT), L1) * 100, "detect_near_formula": tail(100, one_near(T), L2) * 100})
    out["by_years"] = yr
    out["main"] = yr[1]

    # ---- 音の変わりやすさ（1千年に0〜4%） ----
    sh_rows = []
    for T in (5, 8):
        for sh in (0.0, 0.01, 0.015, 0.02, 0.03, 0.04):
            ra, rb, _ = related(f, T, words=100, shift=sh)
            us, vs = same(ra, rb).sum(1), same(ra, rb, near=True).sum(1)
            d1, d2 = us >= L1, vs >= L2
            t, r1, r2, df = rat(vs, us), pct(d1), pct(d2), pct(d2.astype(float) - d1)
            sh_rows.append({"years": T, "shift_pct": sh * 100, "times": t[0], "times_lo": t[1], "times_hi": t[2], "same": r1[0], "same_lo": r1[1], "same_hi": r1[2],
                            "near": r2[0], "near_lo": r2[1], "near_hi": r2[2], "diff": df[0], "diff_lo": df[1], "diff_hi": df[2],
                            "same_formula": tail(100, one_same(T, sh), L1) * 100, "near_formula": tail(100, one_near(T), L2) * 100})
    out["by_shift"] = sh_rows
    write_csv(DATA / "by_shift.csv", sh_rows)

    # ---- 境目（式）：年数・語数・線の引き方で動くか ----
    out["border_formula_pct"] = [{"years": T, "words": n, "border_pct": None if border(T, n) is None else border(T, n) * 100} for n in (100, 200) for T in (6, 7, 8, 9, 10, 12)]
    out["other_lines_8"] = [{"line_same": i, "line_near": j, "chance_same_pct": tail(100, Q1, i) * 100, "chance_near_pct": tail(100, Q2, j) * 100,
                             "detect_same_1pct": tail(100, one_same(8, .01), i) * 100, "detect_same_2pct": tail(100, one_same(8, .02), i) * 100,
                             "detect_near": tail(100, one_near(8), j) * 100} for i, j in ((4, 10), (5, 11), (5, 12))]
    del f, a, b, ra, rb

    # ---- 場の作り直し ----
    re = []
    for s in REMAKE:
        g = make_field(s)
        a, b = g["a"][:, :100], g["b"][:, :100]
        r = {"seed": s, "chance_times": float(same(a, b, near=True).sum() / same(a, b).sum())}
        ra, rb, _ = related(g, 5, words=100)
        r["related_times"] = float(same(ra, rb, near=True).sum() / same(ra, rb).sum())
        for sh in (.01, .02):
            ra, rb, _ = related(g, 8, words=100, shift=sh)
            r[f"same_8_{int(sh * 100)}pct"] = float((same(ra, rb).sum(1) >= L1).mean() * 100)
        r["near_8"] = float((same(ra, rb, near=True).sum(1) >= L2).mean() * 100)
        re.append(r)
        del g, a, b, ra, rb
    out["remake"] = re
    (RES / "a3012_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = []
    for d in yr:
        rows.append({"years": d["years"], "same_mean": d["same_mean"][0], "near_mean": d["near_mean"][0], "times": d["times"][0], "times_lo": d["times"][1], "times_hi": d["times"][2],
                     "both_times": d["both_times"][0], "chance_part_same_pct": d["chance_part_same_pct"][0], "chance_part_near_pct": d["chance_part_near_pct"][0],
                     "detect_same": d["detect_same"][0], "detect_near": d["detect_near"][0]})
    write_csv(RES / "by_years.csv", rows)

    C, M = out["chance"], out["main"]
    # ---- 図1：組の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for x0, r, col, nm in [(0, C, ORANGE, "つながりのない2つの言葉"), (1, M, BLUE, "同じ元から分かれて5千年")]:
        for dx, key, ht in [(-0.2, "same_mean", None), (0.2, "near_mean", "//")]:
            ax.bar(x0 + dx, r[key][0], width=0.37, color=col, hatch=ht, edgecolor="white")
            whisker(ax, x0 + dx, r[key])
            ax.text(x0 + dx, r[key][0] + 0.6, f"{num(r[key][0], 2)}組", ha="center", fontsize=9.5)
        ax.text(x0, r["near_mean"][0] + 2.6, f"{num(r['times'][0], 2)}倍", ha="center", fontsize=12, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=ORANGE, label="つながりのない2つの言葉"), Patch(facecolor=BLUE, label="同じ元から分かれた2つの言葉"),
                       Patch(facecolor="white", edgecolor=INK, label="同じ音だけ"), Patch(facecolor="white", edgecolor=INK, hatch="//", label="近い音も入れる")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["つながりのない\n2つの言葉", "同じ元から分かれて\n5千年の2つの言葉"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 32); ax.set_ylabel("100語でそろう組の平均（組）")
    ax.set_title("近い音も入れると、偶然の組の方が大きな倍率で増える")
    save(fig, "a3012_pairs.png", SRC + "型は前の2つの子音。細い線は平均の幅。音の変わりやすさは1千年に1%")

    # ---- 図2：年数ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    T = [d["years"] for d in yr]
    ax.axhline(C["times"][0], color=ORANGE, lw=2, label="つながりのない2つの言葉")
    ax.plot(T, [d["times"][0] for d in yr], "-o", color=BLUE, lw=2, ms=6, label="同じ元から分かれた2つの言葉（全部の組）")
    ax.plot(T, [d["both_times"][0] for d in yr], "--s", color=BLUE, lw=1.5, ms=5, mfc="white", label="同、両方に元の語が残る意味だけ")
    for d in yr:
        ax.text(d["years"], d["times"][0] + 0.12, f"{num(d['times'][0], 2)}", ha="center", fontsize=9.5)
    ax.text(3, C["times"][0] + 0.08, f"{num(C['times'][0], 2)}", ha="center", fontsize=9.5)
    ax.set_xticks(range(3, 13)); ax.set_xlim(2.6, 12.4); ax.set_ylim(0, 5.4)
    ax.set_xlabel("分かれてからの年数（千年）"); ax.set_ylabel("近い音も入れたときの組の増え方（倍）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=1)
    ax.set_title("古く分かれたほど、同じ元の言葉の倍率も偶然の倍率に近づく")
    save(fig, "a3012_times_by_years.png", SRC + "20,000組・100語。音の変わりやすさは1千年に1%")

    # ---- 図3：音の変わりやすさと見分け（8千年） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    d8 = [d for d in sh_rows if d["years"] == 8]
    xs = [d["shift_pct"] for d in d8]
    g = np.linspace(0, 4, 81)
    ax.plot(g, [tail(100, one_same(8, s / 100), L1) * 100 for s in g], color=GRAY, lw=5, alpha=0.5, label="式の値")
    ax.plot(g, [tail(100, one_near(8), L2) * 100] * len(g), color=GRAY, lw=5, alpha=0.5)
    ax.plot(xs, [d["same"] for d in d8], "-o", color=BLUE, lw=1.6, ms=5, label="同じ音だけ（線5組）")
    ax.plot(xs, [d["near"] for d in d8], "--s", color=BLUE, lw=1.6, ms=5, mfc="white", label="近い音も入れる（線11組）")
    bd = border(8) * 100
    ax.axvline(bd, color=INK, ls=":", lw=1.2)
    ax.text(bd + 0.05, 8, f"この置き方での境目\n約{num(bd, 1)}%（式）", fontsize=9.5)
    ax.set_xlim(-0.1, 4.1); ax.set_ylim(0, 105)
    ax.set_xlabel("音の変わりやすさ（残った語の子音が1千年に近い音へ変わる割合、%）"); ax.set_ylabel("「つながりあり」と見る割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    ax.set_title("近い音を入れる方が見分けやすいかは、音の変わりやすさで逆になる")
    save(fig, "a3012_detect_by_shift.png", SRC + "同じ元から分かれて8千年の2つの言葉、20,000組・100語")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
