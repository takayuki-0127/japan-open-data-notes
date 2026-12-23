"""3119 同じ200個の点でも、いくつかのかたまりに集まっていると、でたらめに散らばるときより入る名前の割合は何ポイント低いか（地図の文字）

入れる順と決まりは同じまま、点の散らばり方だけを変える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, W, H, SIZE, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3119
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1枚ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def ratio_band(a, b):
    """平均どうしの比 a÷b と、図を束にした引き直しの幅"""
    return list(boot_band(lambda p, q: p / q, a, b))


def span(v):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3117）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED, **kw):
    """点の場所と入れる順。300個用意したうちの初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed, **kw)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def bad_boxes(x, y, pos, w=W, dirs=4):
    """置き終わった四角を全部の組で見直す：重なった組の数と、図の外へ出た名前の数（どちらも0になるはず）"""
    w = np.broadcast_to(np.asarray(w, float), x.shape); bx, by = boxes(x, y, pos, w, dirs); hit = 0
    for r in range(len(x)):
        i = np.nonzero(pos[r] >= 0)[0]; a, b, c = bx[r, i], by[r, i], w[r, i]
        h = (a[:, None] < a + c) & (a < (a + c)[:, None]) & (np.abs(b[:, None] - b) < H); hit += (int(h.sum()) - len(i)) // 2
    return {"overlapping_pairs": hit, "outside": int(((bx < 0) | (by < 0) | (bx + w > SIZE) | (by + H > SIZE)).sum())}


def draw_map(ax, x, y, pos, color, w=W, dirs=4):
    """1枚の図の例。入った名前は四角と黒い点、抜けた名前は灰色の点だけ"""
    w = np.broadcast_to(np.asarray(w, float), x.shape); bx, by = boxes(x[None], y[None], pos[None], w[None], dirs)
    for i in np.nonzero(pos >= 0)[0]:
        c = color[i] if isinstance(color, list) else color
        ax.add_patch(plt.Rectangle((bx[0, i], by[0, i]), w[i], H, facecolor=to_rgba(c, .35 if c != LIGHT else .9), edgecolor=INK if c == LIGHT else c, lw=.6 if c == LIGHT else .9))
    m = pos >= 0; ax.plot(x[m], y[m], "o", ms=2.2, color=INK); ax.plot(x[~m], y[~m], "o", ms=4, color=GRAY)
    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(INK)


def map_legend(fig, items, y=.0):
    """図の例の凡例（図の下に横1列）"""
    h = [Patch(facecolor=to_rgba(c, .35 if c != LIGHT else .9), edgecolor=INK if c == LIGHT else c, label=t) for c, t in items]
    h += [Line2D([], [], marker="o", ls="", ms=3, color=INK, label="名前の入った点"), Line2D([], [], marker="o", ls="", ms=5, color=GRAY, label="名前の抜けた点")]
    fig.legend(handles=h, frameon=False, fontsize=9.5, loc="lower center", ncol=len(h), bbox_to_anchor=(.5, y))


def compare(n=200, dirs=4, seed=FIELD_SEED, **kw):
    """でたらめな点と、かたまる点の入る割合。kw はかたまりの数と広さ"""
    a = share_in(place(*field("even", n, seed), dirs=dirs)); c = share_in(place(*field("cluster", n, seed, **kw), dirs=dirs))
    return {"even": band(a), "cluster": band(c), "lower_by": band(a - c), "even_swing": swing(a), "cluster_swing": swing(c), "lower_by_swing": swing(a - c), "maps_lower": int((c < a).sum())}, a, c


def grid(gx, gy, runs):
    """横 gx 個×縦 gy 個の等しい間隔に並べた200個"""
    i = np.arange(gx * gy); return np.tile((i % gx + .5) * SIZE / gx, (runs, 1)), np.tile((i // gx + .5) * SIZE / gy, (runs, 1))


def main():
    out = {"field_check": check_field()}
    out["main"], a, c = compare(); F, G = field("even", 200), field("cluster", 200)
    out["recheck"] = {"even": bad_boxes(*F[:2], place(*F)), "cluster": bad_boxes(*G[:2], place(*G))}
    out["points"] = {str(n): compare(n)[0] for n in (100, 300)}; out["places"] = {str(d): compare(dirs=d)[0] for d in (1, 8)}
    out["clusters"] = {str(q): compare(clusters=q)[0] for q in (4, 16, 50)}; out["spread"] = {str(int(q)): compare(spread=q)[0] for q in (4., 12., 20.)}
    k = F[2]; out["equal_spacing"] = {}
    for gx, gy in ((20, 10), (10, 20)):
        v = share_in(place(*grid(gx, gy, len(k)), k)); out["equal_spacing"][f"{gx}x{gy}"] = {"share": band(v), "minus_even": band(v - a)}
    out["remake"] = []
    for s in REMAKE:
        e = compare(seed=s)[0]; out["remake"].append({"seed": s, **{q: e[q][0] for q in ("even", "cluster", "lower_by")}})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in ("even", "cluster", "lower_by")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("8 clusters spread 7 (main)", out["main"])] + [(f"{q} points", v) for q, v in out["points"].items()] + [(f"{q} places", v) for q, v in out["places"].items()] + [(f"{q} clusters", v) for q, v in out["clusters"].items()] + [(f"spread {q}", v) for q, v in out["spread"].items()]
    write_csv(RES / "cases.csv", [{"case": n, **flat("even", v["even"]), **flat("cluster", v["cluster"]), **flat("lower_by", v["lower_by"]), "maps_lower": v["maps_lower"]} for n, v in cases])
    write_csv(DATA / "share_by_map.csv", [{"map": i + 1, "even": float(p), "cluster": float(q)} for i, (p, q) in enumerate(zip(a, c))])

    # ---- 図1：1枚目の図の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0))
    for ax, (x, y, r), col, t in zip(axes, (F, G), (BLUE, ORANGE), ("でたらめに散らばる", "8つのかたまりに集まる")):
        p = place(x, y, r)[0]; draw_map(ax, x[0], y[0], p, col); ax.set_title(f"{t}：{int((p >= 0).sum())}本入る")
    fig.suptitle("同じ200個の点でも、散らばり方で入る本数が変わる1枚", y=1.0, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.08, top=.9)
    map_legend(fig, [(BLUE, "入った名前（でたらめ）"), (ORANGE, "入った名前（かたまる）")]); save(fig, f"a{NO}_map_example.png", SRC + "四角は名前の入る場所（幅8・高さ2）")

    # ---- 図2：かたまりの数と広さ ----
    M = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, d, own, lab, t in ((axes[0], out["clusters"], "8", "かたまりの数（広さは7）", "かたまりの数を変える"), (axes[1], out["spread"], "7", "かたまりの広さ（数は8つ）", "かたまりの広さを変える")):
        z = sorted({**d, own: M}.items(), key=lambda e: int(e[0]))
        for i, (q, v) in enumerate(z):
            b = v["cluster"]; ax.bar(i, b[0], width=.56, color=ORANGE, label="かたまって散らばる点" if i == 0 else None); ax.plot([i, i], b[1:], color=INK, lw=1.6); ax.text(i, b[0] - 5, show(b[0], 1) + "%", ha="center", va="center", fontsize=10.5); ax.text(i, M["even"][0] + 3.5, f"−{show(v['lower_by'][0], 1)}", ha="center", fontsize=10.5)
        ax.axhline(M["even"][0], color=BLUE, lw=2, label=f"でたらめに散らばる点（{show(M['even'][0], 1)}%）"); ax.set_xticks(range(len(z))); ax.set_xticklabels([q + ("（主）" if q == own else "") for q, _ in z]); ax.set_xlabel(lab); ax.set_title(t); ax.set_ylim(0, 102); ax.set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("入る名前の割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2); fig.tight_layout()
    save(fig, f"a{NO}_clusters_and_spread.png", SRC + "線の上の数字は、でたらめに散らばる点との差（ポイント）。500枚の平均。細い縦線は95%の幅")

    # ---- 図3：1枚ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); bins = np.arange(33.75, 86, 1)
    ax.hist(c, bins=bins, color=ORANGE, label="かたまって散らばる点"); ax.hist(a, bins=bins, color=BLUE, label="でたらめに散らばる点")
    ax.set_xlabel("1枚ごとの、入る名前の割合（%）"); ax.set_ylabel("図の枚数（500枚のうち）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("点が200個の図を500枚ずつ引いたときの振れ"); save(fig, f"a{NO}_by_map.png", SRC + "棒の幅は1ポイント", y=-.03)


if __name__ == "__main__":
    main()
