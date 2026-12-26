"""3761 低い雲が3割、高い雲が4割ある空で、下から見える高い雲は空の何%で、低い雲のすき間だけで数えた値が本当の割合から10ポイント以上外れる日は何%あるのか？（雲の量の見方）

低い雲は共通の場と同じ形。高い雲は底6km・半径0.6〜2.4km・厚み0.3km・真上の見込み4割。2つは互いに関係なく置く。
乱数は [3761, 1] が低い雲、[3761, 2] が高い雲。作り直しは [376101〜376105, 1・2]。
同じ所に集まる雲の確かめは [3761, 11]（低い雲）と [3761, 12]・[3761, 13]（高い雲）から引く。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3761。架空の空、乱数の種 3761）"
FINE = dict(bands=40, turns=120)                               # 見る点 4,800


def seed_of(art, q):
    """作り直し q の種（0が主な値）"""
    return art if q == 0 else art * 100 + q


def pct(v):
    return mean_band(np.asarray(v, float) * 100)


def clean(x):
    """json に書ける形にする（小数は10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=2):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直しの、いちばん小さい値と大きい値"""
    v = [key(r) for r in rows]
    return min(v), max(v)


def two_layers(q=0, low=.3, high=.4, runs=RUNS):
    a = draw_clouds(np.random.default_rng([seed_of(3761, q), 1]), runs, low, half_x=13.0)
    b = draw_clouds(np.random.default_rng([seed_of(3761, q), 2]), runs, high, half_x=38.5, rmin=2 * RMIN, rmax=2 * RMAX)
    return a, b


def look_both(a, b, runs, points=None, shape="cylinder"):
    points = sky_points(**FINE) if points is None else points
    return look_up(a, runs, points, shape=shape), look_up(b, runs, points, base=6.0, thick=.3, shape=shape)


def count(A, B):
    """A が低い雲に当たる点、B が高い雲に当たる点（低い雲がないとして）。1日ずつの値"""
    true, visible, gap = seen_pct(B), seen_pct(B & ~A), 100 - seen_pct(A)
    ok = gap > 0
    est = np.where(ok, visible / np.maximum(gap, 1e-9) * 100, np.nan)
    return dict(true=true, visible=visible, gap=gap, est=est, ok=ok, either=seen_pct(A | B))


def summary(d):
    ok, true, visible, gap = d["ok"], d["true"], d["visible"], d["gap"]
    e = (d["est"] - true)[ok]; g = gap[ok]; far = np.abs(e) >= 10
    band = lambda m: {"days": int(m.sum()), "off10": pct(far[m])} if m.sum() > 1 else {"days": int(m.sum())}
    return {"visible": mean_band(visible), "true": mean_band(true), "low_seen": mean_band(100 - gap), "either_seen": mean_band(d["either"]),
            "days_without_gap": int((~ok).sum()), "off10": pct(far), "off10_over": pct(e >= 10), "off10_under": pct(e <= -10),
            "pooled": visible.sum() / gap.sum() * 100, "daily_mean": mean_band(d["est"][ok]), "diff": mean_band(e),
            "miss_rms": np.sqrt((e ** 2).mean()), "raw_off10": pct(np.abs(visible - true) >= 10),
            "by_gap": {"under30": band(g < 30), "30to60": band((g >= 30) & (g < 60)), "60up": band(g >= 60)}}


def by_height(A, B):
    """高さの帯ごとに、すき間だけで数えた値を全部の日で出し、帯を同じ重みで均す（かたよりの出どころの確かめ）"""
    gap = (~A).sum((0, 2)); vis = (B & ~A).sum((0, 2)); true = B.mean((0, 2)) * 100
    est = vis / gap * 100; tan, _ = sky_points(**FINE)
    return {"height_deg": np.degrees(np.arctan(tan)), "gap_pct": gap / A.shape[0] / A.shape[2] * 100, "true_pct": true, "est_pct": est,
            "mean_of_bands_est": est.mean(), "mean_of_bands_true": true.mean()}


# ---- 低い雲と高い雲が、同じ所に集まる場 ----
def cover_chance(d, spread_r, rmin, rmax):
    """集まりの真ん中から d km の点を、その集まりの雲1つがおおう割合（円どうしの重なりの広さから出す）"""
    out = np.zeros_like(d); rs = rmin + (np.arange(40) + .5) / 40 * (rmax - rmin); R = spread_r
    for r in rs:
        x = np.maximum(d, 1e-9)
        a = np.arccos(np.clip((x * x + r * r - R * R) / (2 * x * r), -1, 1)); b = np.arccos(np.clip((x * x + R * R - r * r) / (2 * x * R), -1, 1))
        area = r * r * (a - np.sin(2 * a) / 2) + R * R * (b - np.sin(2 * b) / 2)
        out += area / (np.pi * R * R) / len(rs)
    return out


def clump_cover(parents, each, spread_r, rmin, rmax):
    """集まりの密度 parents（1平方km あたり）、1つの集まりの雲の数の平均 each のときの、真上から見た割合の見込み"""
    step = (spread_r + rmax) / 4000; d = (np.arange(4000) + .5) * step
    return 1 - np.exp(-parents * (2 * np.pi * d * step * (1 - np.exp(-each * cover_chance(d, spread_r, rmin, rmax)))).sum())


def solve(f, goal, a, b):
    for _ in range(60):
        m = (a + b) / 2; a, b = (m, b) if f(m) < goal else (a, m)
    return (a + b) / 2


def around(rng, day, px, py, each, spread_r, rmin, rmax):
    k = rng.poisson(each, len(day)); i = np.repeat(np.arange(len(day)), k)
    t, s = rng.uniform(0, 2 * np.pi, len(i)), spread_r * np.sqrt(rng.random(len(i)))
    return {"day": day[i], "x": px[i] + s * np.cos(t), "y": py[i] + s * np.sin(t), "r": rng.uniform(rmin, rmax, len(i))}


def gathered(runs=2000):
    """低い雲は、半径2km の集まりに平均5個ずつ。高い雲は、①同じ集まりの真上、②見る人から同じ向き（4.1倍遠い所）に集まる。
    高い雲を別の日のものと入れかえると、同じ集まり方で、低い雲と関係のない空になる"""
    H = 42.0; lo = (RMIN, RMAX); hi = (2 * RMIN, 2 * RMAX); far = 6.15 / 1.5
    dens = solve(lambda p: clump_cover(p, 5, 2.0, *lo), .3, 0, 1)
    each1 = solve(lambda m: clump_cover(dens, m, 2.0, *hi), .4, 0, 50)
    each2 = solve(lambda m: clump_cover(dens / far ** 2, m, 2.0 * far, *hi), .4, 0, 500)
    r = np.random.default_rng([3761, 11]); n = r.poisson(dens * (2 * H) ** 2, runs); day = np.repeat(np.arange(runs), n)
    px, py = r.uniform(-H, H, (2, len(day)))
    low = around(r, day, px, py, 5, 2.0, *lo); o = {"clumps_per_km2": dens, "high_per_clump": [each1, each2]}
    near = np.maximum(np.abs(px), np.abs(py)) < 11.5              # 2つめは、4.1倍に広げて足りる分だけ
    A = look_up({k: v[np.maximum(np.abs(low["x"]), np.abs(low["y"])) < 13] for k, v in low.items()}, runs, sky_points(**FINE))
    for name, c in (("same_place", around(np.random.default_rng([3761, 12]), day, px, py, each1, 2.0, *hi)),
                    ("same_direction", around(np.random.default_rng([3761, 13]), day[near], px[near] * far, py[near] * far, each2, 2.0 * far, *hi))):
        B = look_up(c, runs, sky_points(**FINE), base=6.0, thick=.3)
        o[name] = summary(count(A, B)); o[name + "_map"] = [map_pct(low, runs, step=.5).mean(), map_pct(c, runs, step=.5).mean()]
        o[name + "_unrelated"] = summary(count(A, np.roll(B, 1, axis=0)))
    return o


def main():
    out = {"field_check": check_field()}
    A, B = look_both(*two_layers(), RUNS); d = count(A, B); m = out["main"] = summary(d)
    out["formula"] = {"low_seen": formula_sky(), "true": formula_sky(cover=.4, thick=.3, rmin=.6, rmax=2.4)}
    s = np.radians(np.degrees(np.arcsin(np.sin(np.radians(10)) + (np.arange(20000) + .5) / 20000 * (1 - np.sin(np.radians(10))))))
    pl, ph = formula_pct(np.degrees(s)) / 100, formula_pct(np.degrees(s), .4, .3, .6, 2.4) / 100
    out["formula"].update(visible=100 * ((1 - pl) * ph).mean(), pooled=100 * ((1 - pl) * ph).mean() / (1 - pl).mean())
    h = out["by_height"] = by_height(A, B)
    pick = int(np.flatnonzero(d["ok"] & (np.abs(d["visible"] - m["visible"][0]) < 2) & (np.abs(d["true"] - m["true"][0]) < 2) & (d["est"] < d["true"]))[0])
    sample = (A[pick].copy(), B[pick].copy()); del A, B
    remake = [summary(count(*look_both(*two_layers(q), RUNS))) for q in range(1, 6)]
    out["remake"] = {"visible": [r["visible"][0] for r in remake], "true": [r["true"][0] for r in remake], "off10": [r["off10"][0] for r in remake],
                     "pooled": [r["pooled"] for r in remake], "diff": [r["diff"][0] for r in remake]}
    out["remake_range"] = {k: [min(v), max(v)] for k, v in out["remake"].items()}
    out["points"] = {}
    for b, t in ((10, 30), (20, 60), (40, 120), (80, 240)):
        u = summary(count(*look_both(*two_layers(runs=2000), 2000, sky_points(bands=b, turns=t))))
        out["points"][b * t] = {k: u[k] for k in ("visible", "pooled", "off10")}
    rows = [("主な場（低い雲3割・高い雲4割）", m)]
    for name, kw, shape in (("低い雲1割", dict(low=.1), "cylinder"), ("低い雲5割", dict(low=.5), "cylinder"), ("高い雲2割", dict(high=.2), "cylinder"),
                            ("高い雲6割", dict(high=.6), "cylinder"), ("どちらもまるい雲", {}, "egg")):
        rows.append((name, summary(count(*look_both(*two_layers(**kw), RUNS, shape=shape)))))
    g = out["gathered"] = gathered()
    out["modes"] = {k: v for k, v in rows}
    dump("a3761_main.json", out)
    more = [("集まる雲：高い雲も同じ所の真上", g["same_place"]), ("（比べる相手）同じ集まり方で、関係なし", g["same_place_unrelated"]),
            ("集まる雲：高い雲が見る人から同じ向き", g["same_direction"]), ("（比べる相手）同じ集まり方で、関係なし・その2", g["same_direction_unrelated"])]
    wcsv(RES / "modes.csv", ["場", "見える高い雲_空の%", "本当の割合_%", "すき間だけで数えた値_全部の日_%", "外れの平均_ポイント", "10ポイント以上外れる日_%", "外れる日の幅の下", "外れる日の幅の上", "低い雲の見上げた割合_%", "すき間のない日_日"],
         [(k, v["visible"][0], v["true"][0], v["pooled"], v["diff"][0], *v["off10"], v["low_seen"][0], v["days_without_gap"]) for k, v in rows + more])
    wcsv(RES / "by_height.csv", ["高さ_度", "低い雲のすき間_%", "本当の割合_%", "すき間だけで数えた値_%"], zip(h["height_deg"], h["gap_pct"], h["true_pct"], h["est_pct"]))
    wcsv(DATA / "days.csv", ["日", "本当の割合_%", "見える高い雲_空の%", "低い雲のすき間_%", "すき間だけで数えた値_%"],
         [(i + 1, *(float(d[k][i]) for k in ("true", "visible", "gap", "est"))) for i in range(RUNS)])

    # ---- 図1：見上げた空の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.0), subplot_kw=dict(projection="polar"))
    tan, turn = sky_points(**FINE); se = np.sin(np.radians([10, 90])); edge = 90 - np.degrees(np.arcsin(np.linspace(*se, 41))); te = np.linspace(0, 2 * np.pi, 121)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    a, b = sample; cm = ListedColormap(["white", PURPLE, BLUE])
    for ax, z, t in ((axes[0], b * 1, "低い雲がないとしたときの高い雲\n空の%s%%（本当の割合）" % fix(d["true"][pick])),
                     (axes[1], np.where(a, 2, b * 1), "見上げた空：見える高い雲は空の%s%%\nすき間だけで数えると%s%%" % (fix(d["visible"][pick]), fix(d["est"][pick])))):
        ax.pcolormesh(te, edge, z, cmap=cm, vmin=0, vmax=2, shading="flat"); ax.set_rmax(80); ax.set_xticks([]); ax.grid(False)
        ax.set_yticks([30, 60, 80]); ax.set_yticklabels(["高さ60度", "30度", "10度"], fontsize=8, color=INK); ax.set_title(t, fontsize=11, linespacing=1.4)
        for r in (30, 60):
            ax.plot(np.linspace(0, 2 * np.pi, 200), [r] * 200, color=GRAY, lw=.6)
    fig.legend(handles=[Patch(fc=BLUE, label="低い雲"), Patch(fc=PURPLE, label="高い雲"), Patch(fc="white", ec=GRAY, label="雲なし")], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, .0))
    save(fig, "a3761_sky.png", SRC + "。円の真ん中が真上。見える高い雲と本当の割合が平均から2ポイント以内で、\nすき間だけで数えた値が本当より低い（平均と同じ向き）最初の空＝%d番目の空" % (pick + 1))

    # ---- 図2：1日ずつの外れと、すき間の広さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]; e = d["est"] - d["true"]; far = np.abs(e) >= 10
    ax.scatter(d["gap"][~far], e[~far], s=6, color=LIGHT, label="10ポイント未満の日"); ax.scatter(d["gap"][far], e[far], s=8, color=PURPLE, label="10ポイント以上外れた日")
    for y in (-10, 10):
        ax.axhline(y, color=INK, lw=.9, ls=":")
    ax.axhline(0, color=GRAY, lw=.7); ax.set_xlim(0, 100); ax.set_xlabel("低い雲のすき間（空の%）"); ax.set_ylabel("すき間だけで数えた値 − 本当の割合（ポイント）", fontsize=10)
    top = np.nanmax(np.abs(e)) * 1.05; ax.set_ylim(-top, top * 1.25); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("すき間が狭い日ほど、大きく外れる日がある", fontsize=12)
    ax = axes[1]; g3 = m["by_gap"]; v = [g3[k]["off10"] for k in ("under30", "30to60", "60up")]
    ax.bar(range(3), [x[0] for x in v], color=PURPLE, width=.6)
    ax.errorbar(range(3), [x[0] for x in v], yerr=[[x[0] - max(x[1], 0) for x in v], [x[2] - x[0] for x in v]], fmt="none", ecolor=INK, capsize=4, lw=1, label="平均の幅")
    for i, x in enumerate(v):
        ax.text(i, x[2] + .5, fix(x[0]) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["3割未満\n（%s日）" % format(g3["under30"]["days"], ","), "3割〜6割\n（%s日）" % format(g3["30to60"]["days"], ","), "6割以上\n（%s日）" % format(g3["60up"]["days"], ",")], fontsize=9)
    ax.set_xlabel("低い雲のすき間"); ax.set_ylabel("10ポイント以上外れる日（%）"); ax.set_ylim(0, v[0][2] * 1.2); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("すき間の広さごとの、外れる日", fontsize=12)
    fig.tight_layout(); save(fig, "a3761_miss.png", SRC + "。4,000の空")

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); lab = ["主な場", "低い雲1割", "低い雲5割", "高い雲2割", "高い雲6割", "どちらも\nまるい雲", "集まる雲\n同じ所の真上", "集まる雲\n同じ向き"]
    val = [r for _, r in rows] + [g["same_place"], g["same_direction"]]; y = np.arange(len(val))[::-1]; col = [PURPLE] + [GRAY] * 7
    for ax, key, xl in ((axes[0], "visible", "見える高い雲（空の%）"), (axes[1], "off10", "10ポイント以上外れる日（%）")):
        x = np.array([v[key] for v in val]); ax.barh(y, x[:, 0], color=col, height=.62)
        ax.errorbar(x[:, 0], y, xerr=[x[:, 0] - np.maximum(x[:, 1], 0), x[:, 2] - x[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1)
        for yy, r in zip(y, x):
            ax.text(r[2] + x[:, 2].max() * .02, yy, fix(r[0]), va="center", fontsize=9)
        ax.set_xlabel(xl); ax.set_xlim(0, x[:, 2].max() * 1.16)
    axes[0].set_yticks(y); axes[0].set_yticklabels(lab, fontsize=9.5)
    axes[1].legend(handles=[Patch(fc=PURPLE, label="主な場（4,000の空）"), Patch(fc=GRAY, label="決まりを変えた場（4,000の空、集まる雲は2,000）")], frameon=False, fontsize=9, loc="lower right" if val[-1]["off10"][0] < 15 else "upper right")
    fig.suptitle("低い雲の割合と、雲の集まり方で大きく動く", fontsize=13); fig.tight_layout(); save(fig, "a3761_modes.png", SRC + "。黒い線は平均の幅")


if __name__ == "__main__":
    main()
