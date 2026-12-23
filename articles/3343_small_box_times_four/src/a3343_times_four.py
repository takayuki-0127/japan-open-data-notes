"""3343 幅5倍の小さい容器で数えた個数を面積の比で4倍して、縦も横も2倍の容器に入る個数を見込むと、何%少なく見るのか、多く見るのか？（粒の詰まり方）

共通の場（場の種3333）を使う。5×20 と 10×40 の容器に、同じ粒の列を順に入れて数える。場面で足す乱数はない。
"""
import csv, json
from matplotlib.patches import Circle
from common import *

SRC = "出典：作成者が置いた架空の粒と平らな容器（乱数の種 3333）。立体の容器の値とは違う"
REMAKES = (333301, 333302, 333303, 333304, 333305)


def tidy(z):
    """結果のファイルに書く値：小数6桁（四捨五入）"""
    if isinstance(z, dict): return {k: tidy(v) for k, v in z.items()}
    if isinstance(z, (list, tuple)): return [tidy(v) for v in z]
    return round_half_up(z, 6) if isinstance(z, (float, np.floating)) else z.item() if isinstance(z, np.generic) else z


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows([tidy(r) for r in rows])


def read(path):
    with open(path, encoding="utf-8") as f: return list(csv.DictReader(f))


def column(path, name): return np.array([float(r[name]) for r in read(path)])


def dump(out, name): (RES / name).write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1), encoding="utf-8")


def checked():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def grains(n, seed=FIELD_SEED, kind="spread", spread=SPREAD, small=.5):
    """粒の直径と、横の場所用の乱数。そろった粒に、わずかなずれ（±0.1%）を入れるときは kind="spread", spread=.001"""
    u, v, x = draws(seed, REPS, n)
    return (spread_size(u, spread) if kind == "spread" else same_size(u) if kind == "same" else mixed_size(v, .25, small)), x


def t(v, nd=2): return f"{round_half_up(v, nd):.{nd}f}"


def draw_box(ax, X, Y, D, W, color, top, face=True):
    """詰めた粒の見本。壁と床は INK"""
    for x, y, d in zip(X, Y, D):
        ax.add_patch(Circle((x, y), d / 2, fc=color if face else "white", ec="white" if face else color, lw=.6))
    ax.plot([0, 0, W, W], [top, 0, 0, top], color=INK, lw=1.8, solid_capstyle="butt")
    ax.set_aspect("equal"); ax.set_xlim(-.3, W + .3); ax.set_ylim(-.3, top + .3); ax.axis("off")


def count(W, lid, seed=FIELD_SEED, mode=LOWEST, check=False, **k):
    """幅 W・高さ lid の容器に入る個数（回ごと）"""
    D, x = grains(min(int(W * lid * 1.3) + 15, GRAINS_MAX), seed, **k); X, Y = pack(D, x, W, mode); n = count_in(Y, D, lid)
    return (n, worst_overlap(X, Y, D, W)) if check else n


def guess(a, b, times):
    """小さい容器の個数 a を times 倍した見込みを、数えた個数 b と比べる"""
    gap = b - times * a
    return {"small": mean_band(a), "guess": times * a.mean(), "big": mean_band(b), "short_by": mean_band(gap), "under_pct": boot_band(lambda p, q: 100 * (1 - times * p.mean() / q.mean()), a, b),
            "runs_under_pct": share_band(gap > 0), "runs_over_pct": share_band(gap < 0), "runs_equal_pct": share_band(gap == 0)}


def compute():
    out = {"field_check": checked()}; (a, p), (b, q) = count(5, 20., check=True), count(10, 40., check=True); out["worst_overlap"] = {"small": p, "big": q}
    out["main"] = {**guess(a, b, 4), "short_by_10_50_90": [float(q_inv(b - 4 * a, z)) for z in (.1, .5, .9)], "short_by_min_max": [int((b - 4 * a).min()), int((b - 4 * a).max())]}
    write(DATA / "runs.csv", [{"run": i + 1, "small": a[i], "small_x4": 4 * a[i], "big": b[i]} for i in range(REPS)])
    out["wide_only"] = guess(a, count(10, 20.), 2); out["tall_only"] = guess(a, count(5, 40.), 2)
    out["box"] = {"5x10": guess(count(5, 10.), count(10, 20.), 4), "3.5x20": guess(count(3.5, 20.), count(7, 40.), 4)}
    out["above"] = guess(count(5, 20., mode=ABOVE), count(10, 40., mode=ABOVE), 4); out["roll"] = guess(count(5, 20., mode=ROLL), count(10, 40., mode=ROLL), 4)
    out["spread"] = {str(s): guess(count(5, 20., spread=s), count(10, 40., spread=s), 4) for s in (.1, .3)}
    out["same"] = {str(W): guess(count(W, 20., kind="same"), count(2 * W, 40., kind="same"), 4) for W in (5, 5.5)}
    out["same_uneven_0.1"] = {str(W): guess(count(W, 20., spread=.001), count(2 * W, 40., spread=.001), 4) for W in (5, 5.5)}   # そろった粒の直径に±0.1%のずれ
    out["remake"] = [{"seed": z, **guess(count(5, 20., z), count(10, 40., z), 4)} for z in REMAKES]
    rows = [("主な場", "5×20→10×40", out["main"]), ("広げ方", "横だけ2倍（10×20）", out["wide_only"]), ("広げ方", "縦だけ2倍（5×40）", out["tall_only"]), ("小さい容器", "5×10→10×20", out["box"]["5x10"]), ("小さい容器", "3.5×20→7×40", out["box"]["3.5x20"]),
            ("置き方", "上から届く所だけ", out["above"]), ("置き方", "落とした所の近くで止まる", out["roll"]), ("ばらつき", "±10%", out["spread"]["0.1"]), ("ばらつき", "±30%", out["spread"]["0.3"]), ("そろった粒", "5×20→10×40", out["same"]["5"]), ("そろった粒", "5.5×20→11×40", out["same"]["5.5"]),
            ("そろった粒・直径に±0.1%のずれ", "5×20→10×40", out["same_uneven_0.1"]["5"]), ("そろった粒・直径に±0.1%のずれ", "5.5×20→11×40", out["same_uneven_0.1"]["5.5"])]
    rows += [("作り直し", str(v["seed"]), v) for v in out["remake"]]
    write(RES / "sweeps.csv", [{"changed": p, "value": q, "small": v["small"][0], "guess": v["guess"], "big": v["big"][0], "under_pct": v["under_pct"][0], "band_low": v["under_pct"][1], "band_high": v["under_pct"][2], "runs_under_pct": v["runs_under_pct"][0], "runs_over_pct": v["runs_over_pct"][0]} for p, q, v in rows])
    dump(out, "a3343_main.json")


def figures():
    out = json.loads((RES / "a3343_main.json").read_text(encoding="utf-8")); m = out["main"]
    # 図1：2つの容器
    D, x = grains(535); fig, axs = plt.subplots(1, 2, figsize=(6.4, 8.6), gridspec_kw=dict(width_ratios=(5.6, 10.6)))
    for ax, W, lid in ((axs[0], 5, 20.), (axs[1], 10, 40.)):
        X, Y = pack(D[:1], x[:1], W); n = count_in(Y, D[:1], lid)[0]; draw_box(ax, X[0, :n], Y[0, :n], D[0, :n], W, BLUE, lid); ax.plot([0, W], [lid, lid], color=INK, ls=":", lw=1.2); ax.set_ylim(-.3, 40.3); ax.text(W / 2, lid + .6, f"幅{W}・高さ{lid:g}\n{n}個", ha="center", va="bottom", fontsize=11)
    fig.suptitle("1回目に入った粒（ふちをはみ出す手前まで）", fontsize=13, y=.965); save(fig, "a3343_sample.png", SRC + "。±20%ばらつく粒", y=.1)

    # 図2：4倍の見込みと数えた個数
    b = np.arange(338, 430, 4); fig, ax = plt.subplots(figsize=(8.8, 4.5)); f = DATA / "runs.csv"
    ax.hist(column(f, "small_x4"), b, color=GRAY, alpha=.75, label=f"小さい容器の個数の4倍（平均 {t(m['guess'], 1)}個）"); ax.hist(column(f, "big"), b, color=BLUE, alpha=.75, label=f"縦も横も2倍の容器に入った個数（平均 {t(m['big'][0], 1)}個）")
    for v in (m["guess"], m["big"][0]): ax.axvline(v, color=INK, lw=1.3)
    ax.set(xlabel="個数", ylabel="回数（1,000回のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2); ax.set_title(f"4倍の見込みは、平均では{t(m['under_pct'][0], 1)}%少ない")
    save(fig, "a3343_times_four.png", SRC + "。±20%ばらつく粒。5×20 と 10×40 の容器", y=-.1)

    # 図3：置き方を変える
    z = (("縦も横も2倍（主な場）", m, BLUE, 1), ("横だけ2倍（2倍の見込み）", out["wide_only"], BLUE, 1), ("縦だけ2倍（2倍の見込み）", out["tall_only"], BLUE, 1), ("小さい容器が5×10", out["box"]["5x10"], BLUE, 1), ("小さい容器が3.5×20", out["box"]["3.5x20"], BLUE, 1),
         ("上から届く所だけ", out["above"], BLUE, 0), ("落とした所の近くで止まる", out["roll"], PURPLE, 1), ("ばらつき±10%", out["spread"]["0.1"], BLUE, 1), ("ばらつき±30%", out["spread"]["0.3"], BLUE, 1), ("そろった粒（幅5→10）", out["same"]["5"], ORANGE, 1), ("そろった粒（幅5.5→11）", out["same"]["5.5"], ORANGE, 1),
         ("直径に±0.1%のずれ（幅5→10）", out["same_uneven_0.1"]["5"], ORANGE, 1), ("直径に±0.1%のずれ（幅5.5→11）", out["same_uneven_0.1"]["5.5"], ORANGE, 1))
    fig, ax = plt.subplots(figsize=(8.8, 5.9)); y = np.arange(len(z))
    for i, (_, v, c, full) in enumerate(z):
        u = v["under_pct"]; ax.barh(i, u[0], .62, color=c if full else "white", edgecolor=c, lw=1.5); ax.hlines(i, u[1], u[2], color=INK, lw=1.3); ax.text(u[2] + .12, i, t(u[0]) + "%", va="center", fontsize=10)
    ax.set_yticks(y, [q[0] for q in z]); ax.invert_yaxis(); ax.set_xlim(0, 10.5); ax.set_xlabel("見込みが、数えた個数より少ない割合（%）"); ax.set_title("数えた範囲では、どの置き方でも平均は少なく見る側に外れた")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=e, lw=1.5) for c, e in ((BLUE, BLUE), ("white", BLUE), (PURPLE, PURPLE), (ORANGE, ORANGE))], ["ばらつく粒", "ばらつく粒（上から届く所だけ）", "近くで止まる", "そろった粒"], frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(.4, -.12))
    save(fig, "a3343_by_setting.png", SRC + "。1,000回ずつ。細い線は95%の幅", y=-.08)


if __name__ == "__main__":
    compute(); figures()
