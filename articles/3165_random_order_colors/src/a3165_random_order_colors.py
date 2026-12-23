"""3165 50区画の図をでたらめな順に、番号のいちばん小さい使える色で塗ると、使う色の数はどう分かれるか（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, colors_of, paint, can_paint, order_random, order_last, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, ORANGE, GREEN, INK)

NO = 3165
KINDS = (("空き地2割", "blank", dict(kind="blank")), ("形のそろった区画", "even", dict(kind="even")), ("短い境は隣としない", "short", dict(shortest=0.02)))
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
COL = {"random": ORANGE, "many": GREEN, "last": BLUE}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空の図（乱数の種 {FIELD_SEED}）。"
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}      # 図の例の中の色番号の淡い色


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """あてはまる図の割合（%）と幅。幅の端は0と100で止める"""
    m, a, b = mean_band(100.0 * np.asarray(v)); return [m, max(a, 0.0), min(b, 100.0)]


def shares(u):
    """使った色の数ごとの図の割合（%）と幅"""
    return {str(k): pct(u == k) for k in range(int(u.min()), int(u.max()) + 1)}


def used(F, o="random"):
    """1枚ごとの使った色の数"""
    return colors_of(F, o).max(1)


def neighbors_mean(F):
    return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))


def span(v):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def same_color_pairs(F, C):
    """塗った区画のうち、隣どうしが同じ色になった組の数（0になるはず）"""
    return int(sum(((c[e[:, 0]] == c[e[:, 1]]) & (c[e[:, 0]] > 0)).sum() for e, c in zip(F["E"], C)))


def cell(P, i):
    """区画 i の形：正方形を、ほかの点との真ん中の線で切っていった残り"""
    poly = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    for j in np.argsort(((P - P[i]) ** 2).sum(1))[1:]:
        v = P[j] - P[i]; t = v @ (P[i] + P[j]) / 2; out = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            da, db = t - v @ np.array(a), t - v @ np.array(b)
            if da >= 0: out.append(a)
            if (da > 0 > db) or (da < 0 < db):
                s = da / (da - db); out.append((a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])))
        poly = out
    return np.array(poly)


def draw_map(ax, P, c, size=8.5):
    """区画を淡い色で塗り、色の番号を書く。塗れずに残った区画（0）は白にハッチ"""
    for i, k in enumerate(c):
        q = cell(P, i); ax.add_patch(plt.Polygon(q, facecolor=PALE.get(int(k), "#ffffff"), edgecolor=INK, lw=.8, hatch=None if k else "////"))
        x, y = q[:, 0], q[:, 1]; x2, y2 = np.roll(x, -1), np.roll(y, -1); w = x * y2 - x2 * y; s = w.sum() * 3      # 重心
        if k: ax.text(((x + x2) * w).sum() / s, ((y + y2) * w).sum() / s, str(int(k)), ha="center", va="center", fontsize=size, color=INK)
    ax.set_xlim(-.003, 1.003); ax.set_ylim(-.003, 1.003); ax.set_aspect("equal"); ax.axis("off")


def color_legend(fig, top, left=False, y=.0):
    h = [Patch(facecolor=PALE[k], edgecolor=INK, label=f"{k}番の色") for k in range(1, top + 1)]
    if left: h.append(Patch(facecolor="#ffffff", edgecolor=INK, hatch="////", label="塗れずに残った区画"))
    fig.legend(handles=h, frameon=False, fontsize=10, loc="lower center", ncol=len(h), bbox_to_anchor=(.5, y))


def order_legend(ax, names, **kw):
    ax.legend(handles=[Patch(color=COL[o], label=JP[o]) for o in names], frameon=False, fontsize=10, **kw)


def summary(F, o="random"):
    u = used(F, o); return {"neighbors_mean": neighbors_mean(F), "maps": len(u), "mean": band(u), "share": shares(u)}, u


def main():
    out = {"field_check": check_field()}; F = make_field()
    C = colors_of(F); u = C.max(1); out["main"], _ = summary(F); out["same_color_pairs"] = same_color_pairs(F, C)
    out["maps_by_colors"] = {str(k): int((u == k).sum()) for k in range(4, 8)}
    out["first1000"] = {"maps_4_colors_possible": sum(can_paint(nb, 4) for nb in F["nb"][:1000]), "maps_3_colors_possible": sum(can_paint(nb, 3) for nb in F["nb"][:1000])}
    # 初めの500枚を20通りのでたらめな順（どの図にも同じ20通り）で塗り直す
    T = np.array([[max(paint(nb, order_random(nb, r))) for nb in F["nb"][:500]] for r in np.random.default_rng([3165, 9]).random((20, 50))])
    best = T.min(0); out["repaint20"] = {"best_within4": pct(best <= 4), "best_share": shares(best), "best_mean": band(best), "same_500_first_paint_within4": pct(u[:500] <= 4), "maps_colors_not_fixed": pct(T.min(0) < T.max(0))}
    out["orders"] = {o: summary(F, o)[0] for o in ("many", "last")}
    out["sizes"] = {str(n): summary(make_field(n))[0] for n in (20, 200)}
    out["kinds"] = {k: summary(make_field(**kw))[0] for _, k, kw in KINDS}
    out["remake"] = []
    for s in REMAKE:
        e = summary(make_field(seed=s))[0]; out["remake"].append({"seed": s, "mean": e["mean"][0], **{f"share_{k}": e["share"].get(str(k), [0.0])[0] for k in (4, 5, 6, 7)}})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("50区画・でたらめな順（主）", out["main"], ORANGE), ("隣の多い順", out["orders"]["many"], GREEN), ("後回しの順", out["orders"]["last"], BLUE), ("20区画", out["sizes"]["20"], ORANGE), ("200区画", out["sizes"]["200"], ORANGE)]
    cases += [(n, out["kinds"][k], ORANGE) for n, k, _ in KINDS]
    z = [0.0, 0.0, 0.0]
    write_csv(RES / "cases.csv", [{"case": n, "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **flat("mean", v["mean"]), **{a: b for k in range(3, 8) for a, b in flat(f"share_{k}", v["share"].get(str(k), z)).items()}} for n, v, _ in cases])
    many, last = used(F, "many"), used(F, "last")
    write_csv(DATA / "colors_by_map.csv", [{"map": i + 1, "pairs": len(F["E"][i]), "random": int(u[i]), "many_neighbors_first": int(many[i]), "fewest_neighbors_last": int(last[i])} for i in range(len(u))])

    # ---- 図1：同じ1枚を、2つの順で塗る ----
    i = int(np.nonzero((u == 6) & (last == 4))[0][0]); L = paint(F["nb"][i], order_last(F["nb"][i], F["rank"][i]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.1))
    draw_map(axes[0], F["P"][i], C[i]); axes[0].set_title("でたらめな順：6色"); draw_map(axes[1], F["P"][i], L); axes[1].set_title("同じ図を別の順（後回しの順）で：4色")
    fig.suptitle("同じ50区画の図でも、塗る順で使う色の数が違う例", y=.99, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.07, top=.88); color_legend(fig, 6)
    save(fig, f"a{NO}_map_example.png", SRC + f"数字は色の番号。{i + 1}枚目の図")

    # ---- 図2：使った色の数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); S = out["main"]["share"]
    for x, k in enumerate((4, 5, 6, 7)):
        b = S[str(k)]; ax.bar(x, b[0], width=.58, color=ORANGE); ax.plot([x, x], b[1:], color=INK, lw=1.5); ax.text(x, b[2] + 1.5, show(b[0], 3) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels(["4色", "5色", "6色", "7色"]); ax.set_ylim(0, 82); ax.set_xlabel("使った色の数"); ax.set_ylabel("図の割合（%）"); order_legend(ax, ["random"], loc="upper right")
    ax.set_title("50区画の図をでたらめな順に塗ったとき、使った色の数"); save(fig, f"a{NO}_colors_share.png", SRC + "4,000枚。細い縦線は95%の幅", y=-.03)

    # ---- 図3：条件を変えたとき ----
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.2), sharey=True); yy = np.arange(len(cases))[::-1]
    for ax, t, ks in zip(axes, ("4色以下", "5色", "6色", "7色"), ((3, 4), (5,), (6,), (7,))):
        for y, (n, v, c) in zip(yy, cases):
            b = sum(v["share"].get(str(k), z)[0] for k in ks); ax.barh(y, b, height=.62, color=c); ax.text(b + 2, y, show(b), va="center", fontsize=10)
        ax.set_xlim(0, 125); ax.set_xticks((0, 50, 100)); ax.set_title(t); ax.set_xlabel("図の割合（%）")
    axes[0].set_yticks(yy); axes[0].set_yticklabels([n for n, _, _ in cases]); order_legend(axes[3], ["random", "many", "last"], loc="lower right", bbox_to_anchor=(1.02, .28))
    fig.suptitle("塗る順・区画の数・図の置き方を変えると、分かれ方が動く", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_cases.png", SRC + "順の名前がない行は、でたらめな順。200区画は1,000枚、ほかは4,000枚。4色以下には、3色で済んだ図も入る")


if __name__ == "__main__":
    main()
