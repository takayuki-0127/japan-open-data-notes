"""3123 図を縦横2倍に広げて文字の大きさを変えないと、抜けていた名前のうち何%が入るか（地図の文字）

点の場所だけを広げ、同じ順で初めから置き直して比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SIZE, W, H, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3123
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
WIDER = (1.25, 1.5, 2.0, 3.0, 4.0)          # 図を縦横何倍に広げるか
OTHER_SEED = 903117                         # 同じ混み方の50個を作る別の種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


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


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順。kind は even（でたらめに散らばる）か cluster（かたまる）。n 個の図は用意した300個の初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def draw_boxes(ax, bx, by, w, color, **kw):
    """名前の四角を、薄い塗りと濃い縁で描く"""
    for a, b, c in zip(bx, by, np.broadcast_to(w, bx.shape)):
        if not np.isnan(a):
            ax.add_patch(Rectangle((a, b), c, H, facecolor=color + "55", edgecolor=color, lw=.9, **kw))


def map_axes(ax, size=SIZE):
    """図の例の枠"""
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)


def count(m):
    """図ごとの本数"""
    return m.sum(1).astype(float)


def widen(x, y, k, m, **kw):
    """もとの図と、縦横 m 倍に広げた図（名前の大きさ・すき間はそのまま、同じ順で置き直す）"""
    a, c = place(x, y, k, **kw) < 0, place(m * x, m * y, k, size=m * SIZE, **kw) < 0
    return {"now_in_pct": list(boot_band(lambda p, q: 100 * p / q, count(a & ~c), count(a))), "missing_before": band(count(a)), "missing_after": band(count(c)), "now_in": band(count(a & ~c)), "still_missing": band(count(a & c)), "newly_missing": band(count(~a & c)),
            "share_before": band(100. * (~a).mean(1)), "share_after": band(100. * (~c).mean(1)), "maps_none_missing": int((count(c) == 0).sum())}


def main():
    out = {"field_check": check_field()}
    E, C = field("even", 200), field("cluster", 200)
    out["wider"] = {nm: {str(m): widen(*F, m) for m in WIDER} for nm, F in (("even", E), ("cluster", C))}
    out["main"] = out["wider"]["even"]["2.0"]
    out["points"] = {str(n): widen(*field("even", n), 2.) for n in (100, 300)}
    out["places"] = {str(d): widen(*E, 2., dirs=d) for d in (1, 8)}
    x, y = make_even(OTHER_SEED, RUNS, 50); out["same_density_50"] = band(share_in(place(x, y, make_rank(OTHER_SEED, RUNS, 50))))
    out["remake"] = [{"seed": s, **{kd: widen(*field(kd, 200, s), 2.)["now_in_pct"][0] for kd in ("even", "cluster")}} for s in REMAKE]
    out["remake_range"] = {t: span([e[t] for e in out["remake"]]) for t in ("even", "cluster")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [(f"{kd}200_4places", m, out["wider"][kd][str(m)]) for kd in ("even", "cluster") for m in WIDER] + [(f"even{n}_4places", 2., g) for n, g in out["points"].items()] + [(f"even200_{d}places", 2., g) for d, g in out["places"].items()]
    write_csv(RES / "cases.csv", [{"case": nm, "times": m, **flat("now_in_pct", g["now_in_pct"]), **{t: g[t][0] for t in ("missing_before", "missing_after", "now_in", "still_missing", "newly_missing", "share_before", "share_after")}} for nm, m, g in cases])
    x, y, k = E; p, q = place(x, y, k), place(2 * x, 2 * y, k, size=2 * SIZE); a, c = p < 0, q < 0
    write_csv(DATA / "maps_even_twice.csv", [{"map": i + 1, "missing_before": int(a[i].sum()), "now_in": int((a & ~c)[i].sum()), "still_missing": int((a & c)[i].sum()), "newly_missing": int((~a & c)[i].sum())} for i in range(RUNS)])

    # ---- 図1：広げ方と、入るようになる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 5))
    for kd, col, mk, nm, dy in (("even", BLUE, "o", "でたらめに散らばる200個", 2.6), ("cluster", ORANGE, "D", "かたまって散らばる200個", -5.2)):
        v = [out["wider"][kd][str(m)]["now_in_pct"] for m in WIDER]; ax.plot(WIDER, [b[0] for b in v], color=col, marker=mk, ms=7, lw=2, label=nm)
        for m, b in zip(WIDER, v):
            ax.plot([m, m], b[1:], color=INK, lw=1.4); ax.text(m + (.04 if kd == "cluster" else -.07 if m < 2 else 0), 101.8 if b[0] > 97 else b[0] + dy, show(b[0]), ha="right" if kd == "even" and m < 2 else "center", fontsize=10.5)
    ax.axhline(100, color=INK, ls=":", lw=1.2); ax.set_xticks(WIDER); ax.set_xticklabels([f"{m:g}倍" for m in WIDER]); ax.set_xlim(1.02, 4.14); ax.set_ylim(0, 110); ax.set_xlabel("図を縦横何倍に広げるか（文字の大きさはそのまま）"); ax.set_ylabel("抜けていた名前のうち、入るようになる割合（%）"); ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    ax.set_title("縦横2倍でも全部は入らず、かたまる図では残りが多い"); save(fig, f"a{NO}_by_width.png", SRC + "4か所、500枚。細い縦線は95%の幅", y=-.03)

    # ---- 図2：もとの図で抜けていた名前の行き先 ----
    rows = [("200個・4か所（主）", out["main"], BLUE), ("100個", out["points"]["100"], BLUE), ("300個", out["points"]["300"], BLUE), ("1か所", out["places"]["1"], BLUE), ("8か所", out["places"]["8"], BLUE), ("かたまる200個", out["wider"]["cluster"]["2.0"], ORANGE)]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    for i, (nm, g, col) in enumerate(rows):
        p1, p2 = g["now_in"][0], g["still_missing"][0]; ax.barh(i, p1, height=.6, color=col); ax.barh(i, p2, left=p1, height=.6, color=GRAY)
        ax.text(p1 + p2 + 1, i, f"{show(g['missing_before'][0])}本のうち{show(p1)}本（{show(g['now_in_pct'][0])}%）", va="center", fontsize=10.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([z[0] for z in rows]); ax.invert_yaxis(); ax.set_xlim(0, 150); ax.set_xlabel("もとの図で抜けていた名前（1枚あたりの本数）")
    ax.legend(handles=[Patch(color=BLUE, label="入るようになった（でたらめに散らばる点）"), Patch(color=ORANGE, label="入るようになった（かたまって散らばる点）"), Patch(color=GRAY, label="抜けたまま")], frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.45, -.36), ncol=3)
    ax.set_title("縦横2倍に広げたとき、もとの図で抜けていた名前の行き先"); save(fig, f"a{NO}_where_missing_go.png", SRC + "500枚の平均。上の5本はでたらめに散らばる点。書いていない所は200個・4か所", y=-.2)

    # ---- 図3：1枚目の図。もとの図と2倍の図を同じ文字の大きさで ----
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 7.8), gridspec_kw={"width_ratios": (1, 2)})
    for ax, m, pp in ((axs[0], 1., p), (axs[1], 2., q)):
        bx, by = boxes(m * x, m * y, pp); g = pp[0] >= 0; map_axes(ax, m * SIZE); draw_boxes(ax, bx[0], by[0], W, BLUE); ax.set_anchor("S")
        ax.plot(m * x[0][g], m * y[0][g], "o", ms=2.4, color=INK); ax.plot(m * x[0][~g], m * y[0][~g], "o", ms=3.2, color=GRAY); ax.set_title(("もとの図" if m == 1 else "縦横2倍の図") + f"\n200個のうち抜け{int((~g).sum())}本", fontsize=11.5)
    axs[0].legend(handles=[Patch(facecolor=BLUE + "55", edgecolor=BLUE, label="置いた名前"), Line2D([], [], marker="o", ls="", ms=4, color=INK, label="名前が入った点"), Line2D([], [], marker="o", ls="", ms=4, color=GRAY, label="名前が抜けた点")], frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.2))
    fig.subplots_adjust(wspace=.05); save(fig, f"a{NO}_map1.png", SRC + "500枚のうちの1枚目。名前の大きさは左右で同じ", y=.08)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
