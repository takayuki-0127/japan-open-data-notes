"""3341 どの粒もいちばん低いくぼみまで動ける詰め方と、落とした所の近くで止まる詰め方とで、粒の占める割合は何ポイント違うのか？（粒の詰まり方）

共通の場（場の種3333）を使う。同じ粒・同じ順で、置き方だけを変える。場面で足す乱数はない。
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


MODES = (("low", LOWEST), ("above", ABOVE), ("roll", ROLL))


def compare(n, W=WIDTH, modes=MODES, check=False, **k):
    """同じ粒・同じ順を置き方ごとに詰め、占める割合（回ごと）を比べる"""
    D, x = grains(n, **k); r, out, worst = {}, {}, {}
    for nm, m in modes:
        X, Y = pack(D, x, W, m); r[nm] = fill_share(Y, D, W); out[nm] = mean_band(r[nm]); out[nm + "_sway"] = r[nm].std(ddof=1)
        out[nm + "_to_top"] = fill_share(Y, D, W, 1).mean(); out[nm + "_20_to_80"] = fill_share(Y, D, W, .8, .2).mean()
        if check: worst[nm] = worst_overlap(X, Y, D, W)
    out["low_minus_roll"] = mean_band(r["low"] - r["roll"]); out["roll_denser_pct"] = share_band(r["roll"] > r["low"])
    if "above" in r: out["low_minus_above"] = mean_band(r["low"] - r["above"]); out["above_minus_roll"] = mean_band(r["above"] - r["roll"]); out["above_denser_pct"] = share_band(r["above"] > r["low"])
    if check: out["worst_overlap"] = worst
    return out, r


def compute():
    out = {"field_check": checked()}; two = (MODES[0], MODES[2])
    out["main"], r = compare(130, check=True); write(DATA / "runs.csv", [{"run": i + 1, **{k: v[i] for k, v in r.items()}} for i in range(REPS)])
    out["mixed_half"] = compare(297, kind="mixed", check=True)[0]; out["mixed_third"] = compare(297, kind="mixed", small=1 / 3, check=True)[0]
    out["width"] = {str(W): compare(int(26 * W), W, two)[0] for W in (3.5, 7., 10.)}
    out["spread"] = {str(s): compare(130, spread=s)[0] for s in (.1, .3)}; out["count"] = {str(n): compare(n, modes=two)[0] for n in (40, 250)}
    out["remake"] = [{"seed": z, **compare(130, seed=z)[0]} for z in REMAKES]
    rows = [("主な場", "±20%・幅5・130個", out["main"]), ("粒の種類", "大小（半分）297個", out["mixed_half"]), ("粒の種類", "大小（3分の1）297個", out["mixed_third"])]
    rows += [("容器の幅", k, v) for k, v in out["width"].items()] + [("ばらつき", k, v) for k, v in out["spread"].items()] + [("粒の数", k, v) for k, v in out["count"].items()] + [("作り直し", str(v["seed"]), v) for v in out["remake"]]
    write(RES / "sweeps.csv", [{"changed": a, "value": b, "low": v["low"][0], "above": v["above"][0] if "above" in v else "", "roll": v["roll"][0], "low_minus_roll": v["low_minus_roll"][0], "band_low": v["low_minus_roll"][1], "band_high": v["low_minus_roll"][2], "roll_denser_pct": v["roll_denser_pct"][0]} for a, b, v in rows])
    dump(out, "a3341_main.json")


def figures():
    out = json.loads((RES / "a3341_main.json").read_text(encoding="utf-8"))
    # 図1：同じ粒の3つの置き方
    D, x = grains(130); fig, axs = plt.subplots(1, 3, figsize=(8.6, 6.6))
    for ax, (nm, m), c, face, ttl in zip(axs, MODES, (BLUE, BLUE, PURPLE), (True, False, True), ("いちばん低い所まで動ける", "上から届く所だけ", "落とした所の近くで止まる")):
        X, Y = pack(D[:1], x[:1], WIDTH, m); draw_box(ax, X[0], Y[0], D[0], WIDTH, c, 31, face); h = CUT * top_height(Y, D[:1])[0]
        ax.plot([-.2, WIDTH + .2], [h, h], color=INK, lw=1.1, ls=":"); ax.set_title(f"{ttl}\n占める割合 {t(fill_share(Y, D[:1])[0])}%", fontsize=10.5)
    fig.suptitle("同じ130個を同じ順に置いた、1回目の詰まり方", fontsize=13, y=1.0); save(fig, "a3341_sample.png", SRC + "。\n粒は±20%ばらつく。点線は割合を測る上の端（てっぺんの高さの8割）", y=.07)

    # 図2：回ごとの差
    q = column(DATA / "runs.csv", "low") - column(DATA / "runs.csv", "roll"); m = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.4)); b = np.arange(np.floor(q.min() * 4) / 4, q.max() + .25, .25)
    ax.hist(q, b, color="white", edgecolor=INK, linewidth=.9, label="詰め直した1,000回"); ax.axvline(0, color=INK, ls=":", lw=1.5, label="差0"); ax.axvline(m["low_minus_roll"][0], color=INK, lw=1.8, label=f"平均 {t(m['low_minus_roll'][0])}ポイント")
    ax.text(-.12, ax.get_ylim()[1] * .62, f"近くで止まる方が\n詰まった回\n{t(m['roll_denser_pct'][0], 1)}%", ha="right", fontsize=10); ax.set(xlabel="占める割合の差（ポイント）　低い所まで動ける − 近くで止まる", ylabel="回数", xlim=(-2.4, max(4.5, q.max() + .3))); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("平均では低い所まで動ける方が詰まるが、逆の回もある"); save(fig, "a3341_gap_by_run.png", SRC + "。\n±20%ばらつく粒130個、幅5。同じ粒・同じ順で比べた差", y=-.03)

    # 図3：粒の種類
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); names = ("±20%ばらつく粒\n（130個）", "大小の粒：小さい方が半分\n（297個）", "大小の粒：小さい方が3分の1\n（297個）")
    for y, (k, c) in enumerate((("main", BLUE), ("mixed_half", GREEN), ("mixed_third", GREEN))):
        v = out[k]; ax.plot([v["roll"][0], v["low"][0]], [y, y], color=INK, lw=.8, zorder=1)
        ax.scatter(v["roll"][0], y, s=95, color=PURPLE, zorder=3); ax.scatter(v["above"][0], y, s=150, fc="white", ec=c, lw=2, zorder=2); ax.scatter(v["low"][0], y, s=42, color=c, zorder=4)
        ax.text(v["roll"][0], y - .2, t(v["roll"][0]), ha="center", fontsize=9.5); ax.text((v["roll"][0] + v["above"][0]) / 2, y - .1, f"差 {t(v['low_minus_roll'][0])}", ha="center", fontsize=9.5)
        ax.text(v["low"][0], y - .2, t(v["low"][0]), ha="center", fontsize=9.5); ax.text(v["above"][0], y + .33, f"上から届く所だけ {t(v['above'][0])}", ha="center", fontsize=9)
    h = [ax.scatter([], [], s=42, color=INK), ax.scatter([], [], s=150, fc="white", ec=INK, lw=2), ax.scatter([], [], s=95, color=PURPLE)]
    ax.legend(h, ["いちばん低い所まで動ける（青・緑）", "上から届く所だけ（青・緑の縁）", "落とした所の近くで止まる"], frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=3)
    ax.set_yticks(range(3), names); ax.set_ylim(2.6, -.5); ax.set_xlim(74, 84); ax.set_xlabel("占める割合（%）　軸は74から"); ax.set_title("小さい粒がまざると、置き方の差はこの場では大きくなる"); save(fig, "a3341_by_grain.png", SRC + "。幅5、1,000回の平均", y=-.14)


if __name__ == "__main__":
    compute(); figures()
