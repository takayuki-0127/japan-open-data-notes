"""3342 壁から粒の直径1つ分までの所は、真ん中より粒の占める割合が何ポイント低く、幅が5倍の容器ではその所が全体のすき間の何割を持つのか？（粒の詰まり方）

共通の場（場の種3333）を使う。横0.01ごとの占める割合を、壁ぎわと真ん中に分けて平均する。場面で足す乱数はない。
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


STEP = .01


def split(c, W, zone=1.):
    """横の場所ごとの占める割合 c［回×横］を、両側の壁から zone までと、その内側に分ける"""
    g = (np.arange(c.shape[1]) + .5) * STEP; w = (g < zone) | (g > W - zone); a, b = 100 * c[:, w].mean(1), 100 * c[:, ~w].mean(1); p = w.mean()
    share = boot_band(lambda u, v: 100 * u.sum() / v.sum(), (1 - c[:, w]).sum(1), (1 - c).sum(1))
    return {"wall": mean_band(a), "middle": mean_band(b), "lower_by": mean_band(b - a), "gap_share_pct": share, "area_share_pct": 100 * p,
            "gap_share_by_sum": 100 * p * (100 - a.mean()) / (p * (100 - a.mean()) + (1 - p) * (100 - b.mean())), "wall_denser_pct": share_band(a > b)}, a, b


def cover(n, W=WIDTH, mode=LOWEST, check=False, **k):
    D, x = grains(n, **k); X, Y = pack(D, x, W, mode); return side_cover(X, Y, D, W, step=STEP), (worst_overlap(X, Y, D, W) if check else None)


def compute():
    out = {"field_check": checked()}; c, out["worst_overlap"] = cover(130, check=True); out["main"], a, b = split(c, WIDTH)
    write(DATA / "runs.csv", [{"run": i + 1, "wall": a[i], "middle": b[i]} for i in range(REPS)])
    near = 50 * (c + c[:, ::-1])[:, :250].reshape(REPS, 25, 10).mean(2); prof = [{"from": i / 10, "to": (i + 1) / 10, **dict(zip(("share", "low", "high"), mean_band(near[:, i])))} for i in range(25)]
    write(DATA / "by_distance.csv", prof); out["at_0.7_0.8"] = {"share": mean_band(near[:, 7]), "minus_middle": mean_band(near[:, 7] - b)}
    out["zone"] = {str(z): split(c, WIDTH, z)[0] for z in (.5, 1., 1.5)}; out["left_right"] = [mean_band(100 * c[:, :100].mean(1)), mean_band(100 * c[:, -100:].mean(1))]
    out["above"] = split(cover(130, mode=ABOVE)[0], WIDTH)[0]; out["roll"] = split(cover(130, mode=ROLL)[0], WIDTH)[0]
    out["mixed_half"] = split(cover(297, kind="mixed")[0], WIDTH)[0]; out["mixed_half_above"] = split(cover(297, kind="mixed", mode=ABOVE)[0], WIDTH)[0]
    out["width"] = {str(W): split(cover(int(26 * W), W)[0], W)[0] for W in (3.5, 7., 10.)}; out["spread"] = {str(s): split(cover(130, spread=s)[0], WIDTH)[0] for s in (.1, .3)}
    out["remake"] = [{"seed": z, **split(cover(130, seed=z)[0], WIDTH)[0]} for z in REMAKES]
    rows = [("主な場", "±20%・幅5・壁から1まで", out["main"]), ("壁ぎわの幅", "0.5", out["zone"]["0.5"]), ("壁ぎわの幅", "1.5", out["zone"]["1.5"]), ("置き方", "上から届く所だけ", out["above"]), ("置き方", "落とした所の近くで止まる", out["roll"]),
            ("粒の種類", "大小（半分）297個", out["mixed_half"]), ("粒の種類", "大小（半分）297個・上から届く所だけ", out["mixed_half_above"])]
    rows += [("容器の幅", k, v) for k, v in out["width"].items()] + [("ばらつき", k, v) for k, v in out["spread"].items()] + [("作り直し", str(v["seed"]), v) for v in out["remake"]]
    write(RES / "sweeps.csv", [{"changed": p, "value": q, "wall": v["wall"][0], "middle": v["middle"][0], "lower_by": v["lower_by"][0], "gap_share_pct": v["gap_share_pct"][0], "area_share_pct": v["area_share_pct"]} for p, q, v in rows])
    dump(out, "a3342_main.json")


def figures():
    out = json.loads((RES / "a3342_main.json").read_text(encoding="utf-8")); H = dict(fc=LIGHT, ec=INK, lw=.6, hatch="///"); mid = out["main"]["middle"][0]
    # 図1：壁ぎわの場所
    D, x = grains(130); X, Y = pack(D[:3], x[:3]); fig, axs = plt.subplots(1, 3, figsize=(8.8, 5))
    for i, ax in enumerate(axs):
        for a in (0, WIDTH - 1): ax.add_patch(plt.Rectangle((a, 0), 1, 9.7, zorder=0, **H))
        ax.add_patch(plt.Rectangle((1, 0), WIDTH - 2, 9.7, fc="#f1f0ec", ec="none", zorder=0)); draw_box(ax, X[i], Y[i], D[i], WIDTH, BLUE, 9.7); ax.set_ylim(-.3, 9.4); ax.set_title(f"{i + 1}回目", fontsize=11)
    fig.legend([plt.Rectangle((0, 0), 1, 1, **H), plt.Rectangle((0, 0), 1, 1, fc="#f1f0ec", ec=GRAY, lw=.6), plt.Line2D([], [], marker="o", ls="", ms=9, color=BLUE)], ["壁から1つ分までの所のすき間", "真ん中のすき間", "±20%ばらつく粒"], ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, .01))
    fig.suptitle("壁ぎわと真ん中のすき間（容器の下の方）", fontsize=13, y=.99); save(fig, "a3342_sample.png", SRC + "。\n幅5、130個のうち下の方（高さ9.4まで）", y=.0)

    # 図2：壁からの距離
    p = read(DATA / "by_distance.csv"); g = np.array([[float(r[k]) for k in ("from", "share")] for r in p]); fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.add_patch(plt.Rectangle((0, 0), 1, 100, fc=LIGHT, ec=INK, lw=.4, hatch="///", alpha=.35, zorder=0, label="壁ぎわ（壁から1つ分まで）")); ax.plot(g[:, 0] + .05, g[:, 1], "o-", color=BLUE, ms=5, label="0.1ごとの占める割合")
    ax.axhline(mid, color=INK, ls=":", lw=1.4, label=f"真ん中（壁から1より内側）の平均 {t(mid)}%")
    for i, dy, ha, dx in ((0, 0, "left", .07), (7, 3.5, "center", 0), (11, -7, "center", 0)): ax.text(g[i, 0] + .05 + dx, g[i, 1] + dy, t(g[i, 1]) + "%", ha=ha, fontsize=10, bbox=dict(fc="white", ec="none", pad=.6))
    ax.set(xlim=(0, 2.5), ylim=(0, 100), xlabel="近い方の壁からの距離（粒の直径の平均＝1）", ylabel="占める割合（%）"); ax.legend(frameon=True, edgecolor="none", fontsize=9.5, loc="lower right"); ax.set_title("壁から1つ分の中でも、0.7〜0.8では真ん中より高い")
    save(fig, "a3342_by_distance.png", SRC + "。\n±20%ばらつく粒130個、幅5、1,000回の平均。左右の壁をならした", y=-.03)

    # 図3：すき間の何割か
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True); w = {"3.5": out["width"]["3.5"], "5": out["main"], "7": out["width"]["7.0"], "10": out["width"]["10.0"]}
    for ax, v, xl, ttl in ((axs[0], w, "容器の幅（壁ぎわは壁から1まで）", "容器の幅を変える"), (axs[1], out["zone"], "壁ぎわと見る幅（容器の幅は5）", "壁ぎわの線の引き方を変える")):
        q = [z["gap_share_pct"][0] for z in v.values()]; s = [z["area_share_pct"] for z in v.values()]; i = np.arange(len(v)); ax.bar(i, q, .58, label="壁ぎわが持つすき間の割合", **H); ax.plot(i, s, "D", color=INK, ms=7, mec="white", label="壁ぎわの広さの割合")
        for a, b in zip(i, q): ax.text(a, b + 1.5, t(b, 1), ha="center", fontsize=10)
        ax.set_xticks(i, [k.removesuffix(".0") for k in v]); ax.set(xlabel=xl, ylim=(0, 88)); ax.set_title(ttl, fontsize=11.5)
    axs[0].set_ylabel("全体に占める割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.suptitle("壁ぎわが持つすき間の割合は、広さの割合よりいつも大きかった（数えた範囲）", fontsize=13, y=1.0)
    save(fig, "a3342_gap_share.png", SRC + "。±20%ばらつく粒、1,000回の平均", y=-.02)


if __name__ == "__main__":
    compute(); figures()
