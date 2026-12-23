"""3115 段落の最後の行も数に入れて集計すると、余りの大きい行の割合は何ポイント高く見えるか（行の折り返し）

同じ段落・同じ分け方のまま、最後の行を除く集計と入れる集計を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, loose, mean_band, ratio_band, gap_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SHORT, WIDTH, WIDTHS, DATA, RES, BLUE, ORANGE, INK, LIGHT)

NO = 3115
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
plt.rcParams["hatch.linewidth"] = .7


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pc(t):
    return [100 * z for z in t]


def table(L, fn=wrap_front, w=WIDTH):
    return lines_of(L, fn(L, w), w)


def with_last(T, w=WIDTH, share=.25):
    """ひどい行の割合：最後の行を除く・入れる・その差・最後の行だけ、と、差の式の値"""
    a, b = loose(T, w, share), loose(T, w, share, last=True); r = {"without": pc(ratio_band(*a)), "with": pc(ratio_band(*b)), "gap": pc(gap_band(*b, *a)), "last_only": pc(mean_band(b[0] - a[0])), "lines": float(b[1].mean())}
    r["gap_formula"] = (r["last_only"][0] - r["without"][0]) / r["lines"]; r["last_share_of_loose_pct"] = float(100 * (b[0] - a[0]).sum() / b[0].sum())
    return r


def between(A, B, w=WIDTH):
    """2つの決め方の差（全体で−前から）を、最後の行を除いたときと入れたときで"""
    return {"without": pc(gap_band(*loose(B, w), *loose(A, w))), "with": pc(gap_band(*loose(B, w, last=True), *loose(A, w, last=True)))}


def mean_room(T):
    """余りの平均（字）：除く・入れる・差・最後の行だけ"""
    b, c = body(T), T["k"] > 0; x, y = ((T["room"] * b).sum(1), b.sum(1)), ((T["room"] * c).sum(1), c.sum(1))
    return {"without": list(ratio_band(*x)), "with": list(ratio_band(*y)), "gap": list(gap_band(*y, *x)), "last_only": list(mean_band(y[0] - x[0]))}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def stack(ax, x, r, col, width=.5, first=False, name="最後の行を除いた割合"):
    """除いた割合の上に、入れて増えた分を積む"""
    a, b = r["without"], r["with"]
    ax.bar(x, a[0], width=width, color=col, label=name if first else None)
    ax.bar(x, b[0] - a[0], bottom=a[0], width=width, color=LIGHT, edgecolor=INK, lw=.8, hatch="///", label="最後の行も入れて増えた分" if first else None)
    ax.plot([x, x], b[1:], color=INK, lw=1.3); ax.text(x, b[2] + .5, f"{show(a[0])}→{show(b[0])}%\n（＋{show(r['gap'][0])}）", ha="center", va="bottom", fontsize=9.5)


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    L, _ = make_field(); A, B = table(L), table(L, wrap_whole)
    out["main"] = with_last(A); out["whole"] = with_last(B); out["between_ways"] = between(A, B); out["mean_room"] = {"front": mean_room(A), "whole": mean_room(B)}
    out["other_lines"] = {k: with_last(A, share=q) for k, q in (("one_tenth", .1), ("one_third", 1 / 3), ("half", .5))}
    W, V = {}, {}
    for w in WIDTHS:
        T, U = (A, B) if w == WIDTH else (table(L, w=w), table(L, wrap_whole, w)); W[w], V[w] = with_last(T, w), with_last(U, w)
    out["widths"] = {str(w): W[w] for w in WIDTHS}; out["widths_whole"] = {str(w): V[w] for w in WIDTHS}
    N = {n: out["main"] if n == 80 else with_last(table(make_field(words=n)[0])) for n in (20, 40, 80, 160)}
    out["words"] = {str(n): v for n, v in N.items()}; out["short_words"] = with_last(table(make_field(share=SHORT)[0]))
    out["remake"] = []
    for s in REMAKE:
        e = with_last(table(make_field(s)[0])); out["remake"].append({"seed": s, "without": e["without"][0], "with": e["with"][0], "gap": e["gap"][0]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in ("without", "with", "gap")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = lambda n, m: {n: m[0], n + "_lo": m[1], n + "_hi": m[2]}
    rows = [(f"front_width_{w}", W[w]) for w in WIDTHS] + [(f"whole_width_{w}", V[w]) for w in WIDTHS] + [(f"front_words_{n}", N[n]) for n in (20, 40, 160)] + [("front_short_words", out["short_words"])] + [(f"front_line_{k}", v) for k, v in out["other_lines"].items()]
    write_csv(RES / "cases.csv", [{"case": k, **flat("without_pct", v["without"]), **flat("with_pct", v["with"]), **flat("gap_points", v["gap"]), **flat("last_only_pct", v["last_only"]), "lines": v["lines"], "gap_formula": v["gap_formula"]} for k, v in rows])
    lr = np.take_along_axis(A["room"], A["m"][:, None] - 1, 1)[:, 0]; br = A["room"][body(A)]
    write_csv(DATA / "room_of_last_line.csv", [{"room": i, "other_lines_pct": float(100 * (br == i).mean()), "last_line_pct": float(100 * (lr == i).mean())} for i in range(WIDTH)])

    # ---- 図1：幅ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for i, w in enumerate(WIDTHS): stack(ax, i, W[w], ORANGE, first=i == 0, name="前から詰める：最後の行を除いた割合")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{w}字" for w in WIDTHS]); ax.set_xlabel("行の幅"); ax.set_ylabel("余りが幅の4分の1を超える行の割合（%）"); ax.set_ylim(0, 45); ax.set_xlim(-.6, 3.6)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("最後の行も数えると割合は高く見え、幅が広いほどずれが目立つ")
    save(fig, f"a{NO}_by_width.png", SRC + "1本80語。細い縦線は、入れた割合の95%の幅", y=-.03)

    # ---- 図2：1本の語の数 ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for i, n in enumerate(N): stack(ax, i, N[n], ORANGE, first=i == 0, name="前から詰める：最後の行を除いた割合")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}語" for n in N]); ax.set_xlabel("1本の段落の語の数"); ax.set_ylabel("余りが幅の4分の1を超える行の割合（%）"); ax.set_ylim(0, 36); ax.set_xlim(-.6, 3.6)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("段落が短いほど、最後の行を入れたずれは大きい")
    save(fig, f"a{NO}_by_words.png", SRC + "幅30字。細い縦線は、入れた割合の95%の幅", y=-.03)

    # ---- 図3：2つの決め方の差の見え方 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.8), gridspec_kw={"width_ratios": (3, 2)}); ax = axs[0]
    for i, (r, col, nm) in enumerate(((out["main"], ORANGE, "前から詰める：除いた割合"), (out["whole"], BLUE, "段落全体で決める：除いた割合"))):
        a, b = r["without"], r["with"]; ax.bar(i, a[0], width=.5, color=col, label=nm)
        ax.bar(i, b[0] - a[0], bottom=a[0], width=.5, color=LIGHT, edgecolor=INK, lw=.8, hatch="///", label="最後の行も入れて増えた分" if i else None)
        ax.plot([i, i], b[1:], color=INK, lw=1.3); ax.text(i, b[2] + .4, f"{show(a[0])}→{show(b[0])}%", ha="center", fontsize=10)
    ax.set_xticks((0, 1)); ax.set_xticklabels(("前から詰める", "段落全体で決める")); ax.set_ylim(0, 31); ax.set_xlim(-.6, 1.6); ax.set_ylabel("余りが幅の4分の1を超える行の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax = axs[1]
    for i, k in enumerate(("without", "with")):
        v = [-out["between_ways"][k][0], -out["between_ways"][k][2], -out["between_ways"][k][1]]
        ax.bar(i, v[0], width=.5, color="white", edgecolor=INK, lw=1.2, hatch="///" if i else None); ax.plot([i, i], v[1:], color=INK, lw=1.3); ax.text(i, v[2] + .1, show(v[0]), ha="center", fontsize=10)
    ax.set_xticks((0, 1)); ax.set_xticklabels(("最後の行を除く", "最後の行も入れる")); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 6.5); ax.set_ylabel("2つの決め方の差（ポイント）"); ax.set_title("全体で決めると少ない分", fontsize=11.5)
    fig.suptitle("最後の行も数えると、2つの決め方の差は少し縮んで見える", fontsize=13, y=1.0); fig.subplots_adjust(wspace=.25)
    save(fig, f"a{NO}_two_ways.png", SRC + "幅30字、1本80語。細い縦線は95%の幅", y=-.03)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
