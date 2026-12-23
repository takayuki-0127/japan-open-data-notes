"""3174 碁盤の目をでたらめな順に塗るとき、角だけで触れるますも違う色にすると、使う色は平均何色増えるか（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import (paint, can_paint, neighbors, make_rank, ORDERS, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, ORANGE, GREEN, GRAY, INK)

NO = 3174
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた碁盤の目と、でたらめな塗る順（乱数の種 {NO}）。"
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}      # 図の例の中の色番号の淡い色


def show(v, nd=2):
    """図の数字（四捨五入）"""
    s = f"{round_half_up(v, nd):.{nd}f}"; return s.rstrip("0").rstrip(".") if nd == 3 else s


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """あてはまる割合（%）と幅。幅の端は0と100で止める"""
    m, a, b = mean_band(100.0 * np.asarray(v)); return [m, max(a, 0.0), min(b, 100.0)]


def span(v):
    """作り直した値の［いちばん小さい, いちばん大きい］"""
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


def whisker(ax, x, b, horizontal=False):
    """幅を細い線で書く"""
    ax.plot(*((b[1:], [x, x]) if horizontal else ([x, x], b[1:])), color=INK, lw=1.4)


# ---- 碁盤の目 ----
def board(w, h, corner):
    """横 w・縦 h のますの隣の一覧。corner なら角だけで触れるますも隣にする"""
    st = [(1, 0), (0, 1)] + ([(1, 1), (-1, 1)] if corner else [])
    return neighbors([(y * w + x, (y + b) * w + x + a) for y in range(h) for x in range(w) for a, b in st if 0 <= x + a < w and y + b < h], w * h)


def shares(u):
    """使った色の数ごとの割合（%）と幅"""
    return {str(k): pct(u == k) for k in range(int(u.min()), int(u.max()) + 1)}


def pack(U):
    """辺だけ・角も、の使った色の数のまとめ"""
    return {"orders": len(U[0]), "edge": band(U[0]), "corner": band(U[1]), "gap": band(U[1] - U[0]), "edge_share": shares(U[0]), "corner_share": shares(U[1])}


def random_orders(w, h, runs, seed=NO):
    return np.argsort(np.random.default_rng([seed, w, h]).random((runs, w * h)), axis=1).tolist()


def try_board(w, h, runs=4000, seed=NO):
    """でたらめな順で塗る。同じ順を、辺だけ・角もの両方に使う"""
    R = random_orders(w, h, runs, seed); return [np.array([max(paint(nb, o)) for o in R]) for nb in (board(w, h, 0), board(w, h, 1))]


def draw_board(ax, c, w, h):
    for i, k in enumerate(c):
        x, y = i % w, h - 1 - i // w; ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=PALE[k], edgecolor=INK, lw=.8)); ax.text(x + .5, y + .5, str(k), ha="center", va="center", fontsize=10, color=INK)
    ax.set_xlim(-.05, w + .05); ax.set_ylim(-.05, h + .05); ax.set_aspect("equal"); ax.axis("off")


def main():
    out = {"field_check": check_field()}; U = try_board(10, 10); out["main"] = pack(U); B = [board(10, 10, c) for c in (0, 1)]
    out["row_by_row"] = {"edge": max(paint(B[0], range(100))), "corner": max(paint(B[1], range(100)))}
    out["really_needed"] = {q: next(k for k in range(1, 10) if can_paint(nb, k)) for q, nb in zip(("edge", "corner"), B)}
    out["upper_limit"] = {q: 1 + max(len(x) for x in nb) for q, nb in zip(("edge", "corner"), B)}
    out["same_color_neighbors"] = sum(c[i] == c[j] for nb in B for o in random_orders(10, 10, 4000)[:200] for c in [paint(nb, o)] for i in range(100) for j in nb[i])
    R = make_rank(100, 1000, NO); out["orders"] = {o: pack([np.array([max(paint(nb, ORDERS[o](nb, q))) for q in R]) for nb in B]) for o in ("many", "last")}
    out["boards"] = {f"{w}x{h}": pack(U) if (w, h) == (10, 10) else pack(try_board(w, h, runs)) for w, h, runs in ((5, 5, 4000), (7, 7, 4000), (10, 10, 4000), (14, 14, 1000), (20, 20, 1000), (25, 4, 4000), (50, 2, 4000))}
    out["remake"] = []
    for s in REMAKE:
        e = pack(try_board(10, 10, seed=s)); out["remake"].append({"seed": s, **{q: e[q][0] for q in ("edge", "corner", "gap")}})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in ("edge", "corner", "gap")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [(f"横{k.split('x')[0]}×縦{k.split('x')[1]}・でたらめな順", v) for k, v in out["boards"].items()] + [("横10×縦10・" + JP[o], v) for o, v in out["orders"].items()]
    write_csv(RES / "cases.csv", [{"case": n, "orders": v["orders"], **{x: y for q in ("edge", "corner", "gap") for x, y in flat(q, v[q]).items()}} for n, v in cases])
    write_csv(DATA / "colors_by_order.csv", [{"order": i + 1, "edge_only": int(x), "corners_too": int(y)} for i, (x, y) in enumerate(zip(*U))])
    two = [Patch(facecolor=ORANGE, edgecolor=INK, label="辺だけを隣にする"), Patch(facecolor=ORANGE, edgecolor=INK, hatch="////", label="角だけで触れるますも隣にする")]
    bar = dict(color=ORANGE, edgecolor=INK, lw=.8)

    # ---- 図1：同じ順で塗った例 ----
    i = int(np.nonzero((U[0] == 4) & (U[1] == 7))[0][0]); o = random_orders(10, 10, 4000)[i]; fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    for ax, nb, t in zip(axes, B, ("辺だけを隣にする：4色", "角だけで触れるますも隣にする：7色")): draw_board(ax, paint(nb, o), 10, 10); ax.set_title(t)
    fig.suptitle("同じでたらめな順で塗った、10×10ますの例", y=.99, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.05, bottom=.07, top=.88)
    fig.legend(handles=[Patch(facecolor=PALE[k], edgecolor=INK, label=f"{k}番の色") for k in range(1, 8)], frameon=False, fontsize=10, loc="lower center", ncol=7, bbox_to_anchor=(.5, .01))
    save(fig, f"a{NO}_board_example.png", SRC + f"数字は色の番号。{i + 1}通り目の順", y=-.03)

    # ---- 図2：使った色の数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    for q, h in (("edge", None), ("corner", "////")):
        for k, v in out["main"][q + "_share"].items():
            ax.bar(int(k), v[0], width=.62, hatch=h, **bar); whisker(ax, int(k), v); ax.text(int(k), v[2] + 1.5, show(v[0], 3) + "%", ha="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for x, t in ((2, "辺だけで\n要る2色"), (4, "角もで\n要る4色")): ax.axvline(x, color=GRAY, lw=2, ls=(0, (4, 3)), zorder=0); ax.text(x - .08, 122, t, ha="right", va="top", fontsize=9.5, color=INK)
    ax.set_xlim(1, 9); ax.set_yticks(range(0, 101, 20)); ax.set_ylim(0, 124); ax.set_xticks(range(1, 10)); ax.set_xlabel("使った色の数"); ax.set_ylabel("塗る順の割合（%）")
    ax.legend(handles=two + [Line2D([], [], color=GRAY, lw=2, ls=(0, (4, 3)), label="本当に要る色の数")], frameon=False, fontsize=10, loc="upper right"); ax.set_title("10×10ますをでたらめな順に塗ったとき、使った色の数")
    save(fig, f"a{NO}_colors_share.png", SRC + "でたらめな順4,000通り。細い縦線は95%の幅", y=-.03)

    # ---- 図3：塗る順と、ますの数・形 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=(4, 7)), sharey=True)
    L = [("でたらめ", out["main"], ORANGE), ("隣の多い順", out["orders"]["many"], GREEN), ("後回し", out["orders"]["last"], BLUE), ("端から\n1段ずつ", {q: [float(v)] * 3 for q, v in out["row_by_row"].items()}, GRAY)]
    M = [(f"{k.split('x')[0]}×{k.split('x')[1]}", v, ORANGE) for k, v in out["boards"].items()]
    for ax, S, t in zip(axes, (L, M), ("塗る順を変える（10×10ます）", "ますの数・形を変える（でたらめな順）")):
        for x, (n, v, c) in enumerate(S):
            for d, q, h in ((-.2, "edge", None), (.2, "corner", "////")):
                ax.bar(x + d, v[q][0], width=.38, color=c, edgecolor=INK, lw=.8, hatch=h); whisker(ax, x + d, v[q]); ax.text(x + d, v[q][2] + .1, show(v[q][0]) if c != GRAY else str(int(v[q][0])), ha="center", fontsize=9.5)
        ax.set_xticks(range(len(S))); ax.set_xticklabels([n for n, _, _ in S]); ax.set_title(t); ax.set_ylim(0, 8.4)
    axes[0].set_ylabel("使った色の数の平均"); axes[1].set_xlabel("横×縦のますの数")
    fig.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="辺だけを隣にする"), Patch(facecolor="white", edgecolor=INK, hatch="////", label="角だけで触れるますも隣にする")] + [Patch(color=c, label=n) for n, c in (("でたらめな順", ORANGE), ("隣の多い順", GREEN), ("後回しの順", BLUE), ("端から1段ずつ", GRAY))], frameon=False, fontsize=10, loc="upper center", ncol=6, bbox_to_anchor=(.5, .02))
    fig.tight_layout(rect=(0, .02, 1, 1)); save(fig, f"a{NO}_other_settings.png", SRC + "左の3つの順は、でたらめが4,000通り、ほかは1,000通り。右の14×14・20×20は1,000通り、ほかは4,000通り。細い縦線は95%の幅", y=-.06)


if __name__ == "__main__":
    main()
