"""3344 ±20%ばらつく粒130個の面積の合計が容器の76%なら、いちばん高い粒まで容器に収まる回は、詰め直した1,000回の何%なのか？（粒の詰まり方）

共通の場（場の種3333）を使う。容器の高さは、回ごとに粒の面積の合計がちょうど76%になるように決める。場面で足す乱数はない。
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
    """粒の直径と、横の場所用の乱数"""
    u, v, x = draws(seed, REPS, n)
    return (spread_size(u, spread) if kind == "spread" else same_size(u) if kind == "same" else mixed_size(v, .25, small)), x


def t(v, nd=2): return f"{round_half_up(v, nd):.{nd}f}"


def draw_box(ax, X, Y, D, W, color, top, face=True):
    """詰めた粒の見本。壁と床は INK"""
    for x, y, d in zip(X, Y, D):
        ax.add_patch(Circle((x, y), d / 2, fc=color if face else "white", ec="white" if face else color, lw=.6))
    ax.plot([0, 0, W, W], [top, 0, 0, top], color=INK, lw=1.8, solid_capstyle="butt")
    ax.set_aspect("equal"); ax.set_xlim(-.3, W + .3); ax.set_ylim(-.3, top + .3); ax.axis("off")


AIM = 76.                                                       # 粒の面積の合計が容器の何%か
LEVELS = [73. + i / 4 for i in range(25)]                       # 73〜79%を0.25ごと


def fits(n, W=WIDTH, mode=LOWEST, check=False, **k):
    """いちばん高い粒のてっぺんが、面積の割合から決めた容器の高さ以下に収まる回の割合"""
    D, x = grains(n, **k); X, Y = pack(D, x, W, mode); A, top = (math.pi / 4 * D ** 2).sum(1), top_height(Y, D); q = 100 * A / (W * top)
    r = {"fit_pct": share_band(top <= 100 * A / (AIM * W)), "to_top": mean_band(q), "to_top_sway": q.std(ddof=1), "to_top_min_max": [q.min(), q.max()], "height_mean": (100 * A / (AIM * W)).mean(),
         "over_10_50_90": [float(q_inv(top - 100 * A / (AIM * W), z)) for z in (.1, .5, .9)], "by_level": {f"{v:g}": share_band(top <= 100 * A / (v * W)) for v in LEVELS}}
    if check: r["worst_overlap"] = worst_overlap(X, Y, D, W); r["same_as_to_top"] = bool(((top <= 100 * A / (AIM * W)) == (fill_share(Y, D, W, 1) >= AIM)).all())
    return r, q, A, top


def compute():
    out = {"field_check": checked()}; out["main"], q, A, top = fits(130, check=True); write(DATA / "runs.csv", [{"run": i + 1, "area": A[i], "box_height": 100 * A[i] / (AIM * WIDTH), "top": top[i], "to_top": q[i]} for i in range(REPS)])
    H = 100 * GRAINS * math.pi / 4 * (1 + SPREAD ** 2 / 3) / (AIM * WIDTH); out["one_height"] = {"height": H, "fit_pct": share_band(top <= H)}
    out["above"] = fits(130, mode=ABOVE)[0]; out["roll"] = fits(130, mode=ROLL)[0]
    out["count"] = {str(n): fits(n)[0] for n in (40, 80, 250)}; out["width"] = {"3.5": fits(91, 3.5)[0], "10": fits(260, 10.)[0]}
    out["spread"] = {str(s): fits(130, spread=s)[0] for s in (.1, .3)}; out["mixed_half"] = fits(297, kind="mixed")[0]
    out["remake"] = [{"seed": z, "main": fits(130, seed=z)[0], "count_250": fits(250, seed=z)[0]} for z in REMAKES]
    rows = [("主な場", "±20%・幅5・130個", out["main"]), ("置き方", "上から届く所だけ", out["above"]), ("置き方", "落とした所の近くで止まる", out["roll"])] + [("粒の数", k, v) for k, v in out["count"].items()]
    rows += [("容器の幅（粒の数も比例）", k, v) for k, v in out["width"].items()] + [("ばらつき", k, v) for k, v in out["spread"].items()] + [("粒の種類", "大小（半分）297個", out["mixed_half"])] + [("作り直し", str(v["seed"]), v["main"]) for v in out["remake"]]
    write(RES / "sweeps.csv", [{"changed": a, "value": b, "fit_pct": v["fit_pct"][0], "band_low": v["fit_pct"][1], "band_high": v["fit_pct"][2], "to_top": v["to_top"][0], "to_top_sway": v["to_top_sway"]} for a, b, v in rows])
    curves = {"40": out["count"]["40"], "80": out["count"]["80"], "130": out["main"], "250": out["count"]["250"]}
    write(DATA / "by_level.csv", [{"level": v, **{f"n{k}": c["by_level"][f"{v:g}"][0] for k, c in curves.items()}} for v in LEVELS]); dump(out, "a3344_main.json")


def figures():
    out = json.loads((RES / "a3344_main.json").read_text(encoding="utf-8")); m = out["main"]; q = column(DATA / "runs.csv", "to_top")
    # 図1：収まった回と収まらなかった回
    D, x = grains(130); yes, no = int(np.argmax(q >= AIM)), int(np.argmax(q < AIM)); fig, axs = plt.subplots(1, 2, figsize=(6.4, 7.2))
    for ax, i, ttl in ((axs[0], yes, "収まった回"), (axs[1], no, "収まらなかった回")):
        X, Y = pack(D[i:i + 1], x[i:i + 1]); H = float((math.pi / 4 * D[i] ** 2).sum() * 100 / (AIM * WIDTH)); draw_box(ax, X[0], Y[0], D[i], WIDTH, BLUE, 29); ax.plot([-.3, WIDTH + .3], [H, H], color=INK, ls=":", lw=1.6)
        ax.set_title(f"{ttl}（{i + 1}回目）\nふちの高さ {t(H)}\nいちばん高い粒 {t(top_height(Y, D[i:i + 1])[0])}", fontsize=10.5)
    fig.suptitle("面積の合計はどちらも容器のちょうど76%", fontsize=13, y=1.02); save(fig, "a3344_sample.png", SRC + "。\n±20%ばらつく粒130個。点線は容器のふち", y=.09)

    # 図2：てっぺんまでの割合の散らばりと、収まる回
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 6.8), sharex=True, gridspec_kw=dict(height_ratios=(1, 1.35), hspace=.14)); axs[0].hist(q, np.arange(73, 79.01, .1), color=BLUE); axs[0].set_ylabel("回数"); axs[0].set_title("てっぺんまでの割合は狭い範囲に集まるので、1ポイントの差で答えが大きく動く")
    axs[0].text(73.05, axs[0].get_ylim()[1] * .82, f"1,000回の「てっぺんまでの割合」\n平均 {t(m['to_top'][0])}%、振れ {t(m['to_top_sway'])}", fontsize=9.5, va="center"); ax = axs[1]
    ax.plot(LEVELS, [v[0] for v in m["by_level"].values()], "o-", color=BLUE, ms=4.5)
    for v, dx, ha in (("75", -.2, "right"), ("75.5", -.12, "right"), ("76", .12, "left"), ("77", .1, "left")): ax.text(float(v) + dx, m["by_level"][v][0] + (-6 if v == "75" else 3), f"{v}%なら {t(m['by_level'][v][0], 1)}%", ha=ha, fontsize=10)
    for a in axs: a.axvline(AIM, color=INK, ls=":", lw=1.3)
    ax.set(xlabel="粒の面積の合計が、容器の何%か（容器の高さを変える）", ylabel="収まった回の割合（%）", xlim=(73, 79), ylim=(0, 108)); save(fig, "a3344_by_level.png", SRC + "。\n±20%ばらつく粒130個、幅5、1,000回。点線は76%", y=.03)

    # 図3：76%のまま、ほかを変える
    z = (("主な場（幅5・130個）", m, BLUE, 1), ("40個", out["count"]["40"], BLUE, 1), ("80個", out["count"]["80"], BLUE, 1), ("250個", out["count"]["250"], BLUE, 1), ("幅3.5（91個）", out["width"]["3.5"], BLUE, 1), ("幅10（260個）", out["width"]["10"], BLUE, 1), ("ばらつき±10%", out["spread"]["0.1"], BLUE, 1), ("ばらつき±30%", out["spread"]["0.3"], BLUE, 1),
         ("大小の粒（297個）", out["mixed_half"], GREEN, 1), ("上から届く所だけ", out["above"], BLUE, 0), ("落とした所の近くで止まる", out["roll"], PURPLE, 1))
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for i, (_, v, c, full) in enumerate(z):
        u = v["fit_pct"]; ax.barh(i, u[0], .62, color=c if full else "white", edgecolor=c, lw=1.5); ax.hlines(i, u[1], u[2], color=INK, lw=1.3); ax.text(u[2] + 1.2, i, t(u[0], 1) + "%", va="center", fontsize=10)
    ax.set_yticks(range(len(z)), [a[0] for a in z]); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("収まった回の割合（%）"); ax.set_title("面積の合計が同じ76%でも、数や幅で0%から100%まで変わる")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=e, lw=1.5) for c, e in ((BLUE, BLUE), ("white", BLUE), (GREEN, GREEN), (PURPLE, PURPLE))], ["ばらつく粒", "ばらつく粒（上から届く所だけ）", "大小の粒", "近くで止まる"], frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(.4, -.12))
    save(fig, "a3344_by_setting.png", SRC + "。1,000回ずつ。細い線は95%の幅", y=-.08)


if __name__ == "__main__":
    compute(); figures()
