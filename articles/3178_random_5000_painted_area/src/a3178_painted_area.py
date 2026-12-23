"""記事3178：でたらめに散らばる点で塗られる面積と、面積から逆に見込む点の数"""
import csv, json, resource, time
from common import *

SRC = "作成者が置いた架空の図（乱数の種 3177）"
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def counts(xy, r=RADIUS, fine=1):
    """1枚打って、要る数だけ残す：少しでも見える点%・4分の1以上%・半分以上%・全部見える%・塗られた面積（細かくしない画素の数）"""
    t = paint(xy, r, fine); s, o = t["seen"], t["own"]
    return [100 * (s > 0).mean(), 100 * (4 * s >= o).mean(), 100 * (2 * s >= o).mean(), 100 * (s == o).mean(), t["area"] / fine ** 2]


def each(sheets, f):
    """1枚ずつ数え、数だけをためる［数の種類×図］"""
    return np.array([f(q) for q in sheets], float).T


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def picture(ax, m, colors):
    """画素のままの見本の図。m は画素ごとの番号（0 は下地）"""
    from matplotlib.colors import ListedColormap
    ax.imshow(m, cmap=ListedColormap(["#ffffff"] + colors), vmin=0, vmax=len(colors), interpolation="nearest", origin="lower", extent=(0, m.shape[1], 0, m.shape[0]))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)


def bars(ax, x, v, color, width=0.6, **k):
    """v は［値・下・上］の列。幅は細い線"""
    v = np.array(v); return ax.bar(x, v[:, 0], width, color=color, yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, **k)


DOT = np.pi * RADIUS ** 2                # 点1つの面積（画素）


def plain(a, r=RADIUS):
    """重なりを考えない見込み：塗られた面積÷点1つの面積"""
    return a / (np.pi * r * r)


def back(a, r=RADIUS):
    """重なりの式を逆に使う見込み：どこも同じ割合で散らばると見る"""
    return np.log1p(-a / SIZE ** 2) / np.log1p(-np.pi * r * r / SIZE ** 2)


def guess(a, n, r=RADIUS):
    p, b = plain(a, r), back(a, r)
    return {"points": n, "radius": r, "painted_of_total_pct": pack(mean_band(100 * p / n)), "plain_guess": pack(mean_band(p)), "back_guess": pack(mean_band(b)),
            "plain_error_pct": 100 * (p.mean() / n - 1), "back_error_pct": 100 * (b.mean() / n - 1), "back_sheet_10_90": [float(q_inv(b, .1)), float(q_inv(b, .9))]}


def main():
    t0 = time.time(); check(); e = make_even(); ns = (1000, 2500, 5000, 10000); G = {}; A = {}
    for n in ns:
        c = each(e, lambda q: counts(q[:n])); A[n] = c[4]; G[n] = {**guess(c[4], n), "formula_pct": 100 * even_area(n), "seen_pct": pack(mean_band(c[0]))}
    a = A[5000]; one = 100 * plain(a) / 5000
    OUT["main"] = {"formula_pct": 100 * even_area(5000), "counted_pct": pack(mean_band(one)), "of_figure_pct": pack(mean_band(100 * a / SIZE ** 2)), "painted_pixels": pack(mean_band(a)), "total_pixels": 5000 * DOT,
                   "sheet_min_pct": float(one.min()), "sheet_max_pct": float(one.max()), "seen_pct": G[5000]["seen_pct"], "plain_guess": G[5000]["plain_guess"], "plain_error_pct": G[5000]["plain_error_pct"],
                   "back_guess": G[5000]["back_guess"], "back_sheet_10_90": G[5000]["back_sheet_10_90"]}
    OUT["by_points"] = {str(n): G[n] for n in ns}
    OUT["by_radius"] = {str(r): {**guess(each(e, lambda q: [paint(q[:5000], r)["area"]])[0], 5000, r), "formula_pct": 100 * even_area(5000, r)} for r in (1, 2, 5)}
    print("でたらめ", round(time.time() - t0), flush=True)
    # ---- 均しくない散らばりに、同じ逆の式を当てる ----
    z = make_hill(); H = {}; S = {}
    grid = np.arange(4000, 6001, 20)
    for s in (40, 60, 90):
        S[s] = each(z, lambda q: [paint(one_hill(q, 5000, s))["area"]])[0]; f = np.array([hill_area(int(n), RADIUS, s) for n in grid])
        H["1つの山（広がり%d画素）" % s] = {**guess(S[s], 5000), "hill_formula_guess": pack(mean_band(np.interp(S[s], f, grid))), "formula_pct": 100 * hill_area(5000, RADIUS, s) / (5000 * DOT)}
    h = each(z, lambda q: [paint(two_hills(q, 2500, 2500))["area"]])[0]; H["2つの山（2,500個ずつ、広がり40画素）"] = guess(h, 5000)
    OUT["not_even"] = H; print("山", round(time.time() - t0), flush=True)
    re = []
    for s in range(317701, 317706):
        y = make_even(s); b = each(y, lambda q: [paint(q[:5000])["area"]])[0]; re.append({"seed": s, "counted_pct": float((100 * plain(b) / 5000).mean()), "plain_guess": float(plain(b).mean()), "back_guess": float(back(b).mean())})
    OUT["remake"] = {"runs": re, "range": {k: [min(x[k] for x in re), max(x[k] for x in re)] for k in list(re[0])[1:]}}
    rows = []
    for name, g in [("でたらめ", G[n]) for n in ns] + [("でたらめ", x) for x in OUT["by_radius"].values()] + list(H.items()):
        rows.append({"layout": name, "points": g["points"], "radius": g["radius"], "painted_of_total_pct": g["painted_of_total_pct"][0], "plain_guess": g["plain_guess"][0], "back_guess": g["back_guess"][0]})
    write_csv(RES / "guesses.csv", rows)
    write_csv(DATA / "painted_by_sheet.csv", [{"sheet": i + 1, **{"random_%d" % n: int(A[n][i]) for n in ns}, "hill60_5000": int(S[60][i])} for i in range(FIGS)])
    # ---- 図1：見本と、面積の合計のゆくえ ----
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]}); t = paint(e[0, :5000]); picture(ax[0], (t["owner"] >= 0).reshape(SIZE, SIZE).astype(int), [BLUE])
    ax[0].set_title("でたらめに散らばる5,000個（1枚目）"); ax[0].set_xlabel("500×500画素、半径3画素。青は塗られた画素")
    m = OUT["main"]; v = m["counted_pct"][0]; ax[1].bar([0], [v], .5, color=BLUE, label="塗られた・見える"); ax[1].bar([0], [100 - v], .5, bottom=[v], color=LIGHT, edgecolor=INK, linewidth=.6, hatch="///", label="重なって消えた・隠れた")
    ax[1].bar([1], [m["seen_pct"][0]], .5, color=BLUE); ax[1].bar([1], [100 - m["seen_pct"][0]], .5, bottom=[m["seen_pct"][0]], color=LIGHT, edgecolor=INK, linewidth=.6, hatch="///")
    ax[1].text(0, v / 2, "%.1f%%" % round_half_up(v, 1), ha="center", color="w", fontsize=13); ax[1].text(1, 48, "%.1f%%" % round_half_up(m["seen_pct"][0], 1), ha="center", color="w", fontsize=13)
    ax[1].set_xticks([0, 1], ["塗られた面積\n（点の面積の合計を100）", "少しでも見える点\n（打った点の数を100）"]); ax[1].set(ylim=(0, 122), ylabel="%", xlim=(-.55, 1.55)); ax[1].set_yticks(range(0, 101, 20)); ax[1].legend(frameon=False, loc="upper center", ncol=2, fontsize=9.5)
    ax[1].set_title("面積は減っても、点はほとんど見えている", fontsize=12); fig.tight_layout(); save(fig, "a3178_example.png", SRC + "。右は200枚の平均。500×500画素での値")
    # ---- 図2：点の数と割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(250, 10001, 250); ax.plot(x, [100 * even_area(int(n)) for n in x], color=GRAY, lw=2, label="塗られた面積（式）")
    ax.plot(ns, [G[n]["painted_of_total_pct"][0] for n in ns], "o", color=BLUE, ms=8, label="塗られた面積（数えた値）"); ax.plot(ns, [G[n]["seen_pct"][0] for n in ns], "s--", color=BLUE, mfc="w", label="少しでも見える点（数えた値）")
    for n in ns: ax.annotate("%.1f%%" % round_half_up(G[n]["painted_of_total_pct"][0], 1), (n, G[n]["painted_of_total_pct"][0]), xytext=(0, -17), textcoords="offset points", ha="center", fontsize=9.5)
    ax.annotate("%.1f%%" % round_half_up(G[10000]["seen_pct"][0], 1), (10000, G[10000]["seen_pct"][0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set(ylim=(0, 108), xlim=(0, 10600), xlabel="打った点の数（個）", ylabel="点の面積の合計・点の数に対する割合（%）"); ax.xaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v)); ax.legend(frameon=False, loc="lower left"); ax.set_title("でたらめに散らばる点の、塗られた面積の割合")
    save(fig, "a3178_by_points.png", SRC + "。200枚の平均。500×500画素、半径3画素")
    # ---- 図3：面積から件数を見込む ----
    fig, ax = plt.subplots(figsize=(9.5, 4.7)); cs = [("でたらめ", G[5000])] + [(k.replace("（", "\n（", 1).replace("、", "、\n", 1), v) for k, v in H.items()]; x = np.arange(len(cs))
    ax.bar(x - .2, [c["plain_guess"][0] for _, c in cs], .38, color=BLUE, label="面積÷点1つの面積"); ax.bar(x + .2, [c["back_guess"][0] for _, c in cs], .38, color="w", edgecolor=INK, hatch="...", label="均しい散らばりの式を逆に使う")
    for i, (_, c) in enumerate(cs):
        for o, k in ((-.2, "plain_guess"), (.2, "back_guess")): ax.text(i + o, c[k][0] + 70, "{:,.0f}".format(round_half_up(c[k][0], 0)), ha="center", fontsize=9)
    ax.axhline(5000, color=GRAY, lw=2, label="打った数 5,000個"); ax.set_xticks(x, [k for k, _ in cs], fontsize=9.5); ax.set(ylim=(0, 6900), ylabel="見込んだ点の数（個）"); ax.yaxis.set_major_formatter(lambda v, p: "{:,.0f}".format(v)); ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5)
    ax.set_title("塗られた面積から件数を逆に見込む（どれも本当は5,000個）"); save(fig, "a3178_guess_count.png", SRC + "。200枚の平均。500×500画素、半径3画素")
    finish("a3178_main.json", t0)


if __name__ == "__main__":
    main()
