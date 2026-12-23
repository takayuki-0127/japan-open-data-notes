"""記事3153：20枚の図を入れた文書で、説明と違うページに図が離れる割合。文を先に流す決まりと、図を入れるまで文を止める決まり"""
NO = 3153
import csv, json
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, FIELD_SEED, DOCS, FIGS_MAX, FIELD_EXPECTED, make_field, in_order, flow,
                    away, lag, blank_sum, mean_band, ratio_band, boot_band, round_half_up, field_check, rounded)

SEEDS = (315301, 315302, 315303, 315304, 315305)          # 場を作り直す種
SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。文章600行、1ページ40行、図の高さ8〜20行"


def r4(x): return round_half_up(round(float(x), 10), 4)              # 計算の端数で最後の桁がずれないよう、先に10桁でそろえる
def b4(b, k=1.0): return [r4(k * x) for x in b]                     # 値・幅の下・幅の上
def rate(F): return away(F).mean(1)                                  # 文書ごとの、離れる図の割合
def field(n=20, seed=FIELD_SEED, **kw): return in_order(*make_field(seed, **kw), n)
def both(s, h, **kw): return flow(s, h, **kw), flow(s, h, stop=True, **kw)
def span(v): return [min(v), max(v)]


def show(x, nd=1):
    """四捨五入して、桁をそろえた文字にする"""
    return f"{round_half_up(x, nd):.{nd}f}"


def variants():
    """置き方を変えた確かめ：名前・場の引数・流し方の引数"""
    return [("主な場", {}, {}), ("1ページ30行", {}, dict(page=30)), ("1ページ50行", {}, dict(page=50)),
            ("文章300行", dict(lines=300), dict(lines=300)), ("文章1200行", dict(lines=1200), dict(lines=1200)),
            ("高さ4〜12行", dict(low=4, high=12), {}), ("高さ14〜26行", dict(low=14, high=26), {}),
            ("高さは全部14行", dict(low=14, high=14), {}), ("ちょうどは入れない", {}, dict(exact=False))]


def even_field(n=20, seed=FIELD_SEED, lines=600):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]; _, h = make_field(seed)
    return 1 + np.floor((np.arange(n) + u) * lines / n).astype(np.int64), h[:, :n]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def waited(F):
    """説明の行を流したとき、1つ前の図がまだ置かれずに待っていた図か［文書×枚］"""
    w = np.zeros(F["fig_page"].shape, bool); w[:, 1:] = F["fig_page"][:, :-1] > F["say_page"][:, 1:]
    return w


def draw_pages(axs, s, h, F, color, pages):
    """1本の文書のページの見本。次のページへ送った図はページの頭、同じページの図は説明の行のすぐ後ろに描く"""
    d = lag(F)[0]; fp = F["fig_page"][0]; n_text = [40 - h[0][fp == p].sum() - F["blank"][0][p - 1] for p in range(1, F["pages"][0] + 1)]
    for ax, p in zip(axs, pages):
        t = int(sum(n_text[:p - 1])); last = t + n_text[p - 1]; y = 0
        def box(i, y):
            ax.add_patch(Rectangle((2, y + .25), 26, h[0][i] - .5, color=color, lw=0)); ax.text(15, y + h[0][i] / 2, f"図{i + 1}", color="white", ha="center", va="center", fontsize=10); return y + h[0][i]
        for i in np.flatnonzero((fp == p) & (d > 0)): y = box(i, y)
        for k in range(t + 1, last + 1):
            ax.plot([2, 28], [y + .5, y + .5], color=LIGHT, lw=1.6, solid_capstyle="butt"); y += 1
            for i in np.flatnonzero(s[0] == k):
                ax.plot([28.4], [y - .5], marker="<", color=INK, ms=5, clip_on=False); ax.text(31, y - .5, str(i + 1), fontsize=8.5, va="center", ha="left")
                if d[i] == 0: y = box(i, y)
        if y < 40: ax.add_patch(Rectangle((2, y + .2), 26, 39.6 - y, facecolor="white", edgecolor=INK, hatch="////", lw=0, alpha=.45))
        ax.add_patch(Rectangle((0, -.6), 30, 41.2, fill=False, ec=INK, lw=1)); ax.set_xlim(-1, 35); ax.set_ylim(41.5, -1.5); ax.axis("off"); ax.set_title(f"{p}ページ", fontsize=10.5)


def main():
    out = {"field_check": check_field()}
    s, h = field(); A, B = both(s, h); a, b = rate(A), rate(B); f = h.mean(1) / 40
    out["main"] = {"go_away_pct": b4(mean_band(a), 100), "stop_away_pct": b4(mean_band(b), 100), "go_minus_stop_pt": b4(mean_band(a - b), 100), "formula_pct": r4(100 * h.mean() / 40),
                   "go_minus_formula_pt": b4(mean_band(a - f), 100), "stop_minus_formula_pt": b4(mean_band(b - f), 100)}
    out["docs_stop_vs_go_pct"] = {"stop_fewer": r4(100 * (b < a).mean()), "same": r4(100 * (b == a).mean()), "stop_more": r4(100 * (b > a).mean())}
    for nm, F in (("go", A), ("stop", B)):
        w = waited(F); d = lag(F); x = away(F)
        out[nm] = {"away_waited_pct": b4(mean_band((w & x).mean(1)), 100), "away_not_waited_pct": b4(mean_band((x & ~w).mean(1)), 100), "waited_all_away": bool(x[w].all()),
                   "waited_same_line_as_previous_pct": r4(100 * (s[:, 1:] == s[:, :-1])[w[:, 1:]].mean()),
                   "lag_pct": {k: r4(100 * v.mean()) for k, v in (("0", d == 0), ("1", d == 1), ("2", d == 2), ("3plus", d >= 3))}, "lag_max": int(d.max())}
    rows = [{"nth": i + 1, "go_away_pct": r4(100 * away(A)[:, i].mean()), "stop_away_pct": r4(100 * away(B)[:, i].mean())} for i in range(20)]
    write_csv(DATA / "by_nth_figure.csv", rows)

    v = []
    for nm, fk, pk in variants() + [("1区間に1枚ずつ", None, {})]:
        s1, h1 = even_field() if fk is None else field(**fk); C, D = both(s1, h1, **pk); g = b4(mean_band(rate(C) - rate(D)), 100)
        v.append({"case": nm, "formula_pct": r4(100 * h1.mean() / pk.get("page", 40)), "go_away_pct": r4(100 * rate(C).mean()), "stop_away_pct": r4(100 * rate(D).mean()), "gap_pt": g[0], "gap_low": g[1], "gap_high": g[2]})
    write_csv(RES / "variants.csv", v); out["even"] = v[-1]
    out["remake"] = []
    for k in SEEDS:
        C, D = both(*field(seed=k)); out["remake"].append({"seed": k, "go": r4(100 * rate(C).mean()), "stop": r4(100 * rate(D).mean()), "gap": r4(100 * (rate(C) - rate(D)).mean())})
    out["remake_range"] = {k: span([x[k] for x in out["remake"]]) for k in ("go", "stop", "gap")}
    write_json(out)

    # 図1：見本のページ
    fig, axs = plt.subplots(2, 6, figsize=(10.2, 7.6)); pp = range(3, 9); draw_pages(axs[0], s, h, A, BLUE, pp); draw_pages(axs[1], s, h, B, ORANGE, pp)
    fig.subplots_adjust(hspace=.34, wspace=.12, top=.86, bottom=.09)
    fig.text(.12, .905, "文を先に流す", fontsize=12, color=BLUE, weight="bold"); fig.text(.12, .475, "図を入れるまで文を止める", fontsize=12, color=ORANGE, weight="bold")
    fig.suptitle("1本目の文書の3〜8ページ。入らない図は、どちらの決まりでも次のページの頭へ行く", y=.975)
    fig.legend(handles=[Line2D([], [], color=LIGHT, lw=3, label="文の行"), Patch(color=BLUE, label="図（先に流す）"), Patch(color=ORANGE, label="図（止める）"), Patch(facecolor="white", edgecolor=INK, hatch="////", lw=0, alpha=.45, label="ページの空き"),
                        Line2D([], [], color=INK, marker="<", ls="", label="説明の行（右の数字は図の番号）")], loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .02))
    save(fig, f"a{NO}_sample_pages.png", SRC, y=.01)

    # 図2：離れる割合と内わけ
    fig, ax = plt.subplots(figsize=(8.6, 5)); y = out["main"]["formula_pct"]
    for x, (nm, c) in enumerate((("go", BLUE), ("stop", ORANGE))):
        lo, hi = out[nm]["away_not_waited_pct"][0], out[nm]["away_waited_pct"][0]; m = out["main"][nm + "_away_pct"]
        ax.bar(x, lo, .56, color=c); ax.bar(x, hi, .56, bottom=lo, facecolor="white", edgecolor=c, hatch="///", lw=1.2)
        ax.vlines(x, m[1], m[2], color=INK, lw=2); ax.text(x, m[0] + 1, f"{show(m[0])}%", ha="center", va="bottom", fontsize=13); ax.text(x, 17, f"前の図は待っていない\n{show(lo)}%", ha="center", va="center", color="white", fontsize=10.5)
        ax.text(x + .31, y + .5, f"前の図がまだ\n待っていた {show(hi)}%", ha="left", va="bottom", fontsize=10.5)
    ax.axhline(y, color=GRAY, lw=2, zorder=0); ax.text(1.31, y - .5, f"式 {show(y)}%", color="#6f6e69", ha="left", va="top", fontsize=10.5)
    ax.set_xticks([0, 1], ["文を先に流す", "図を入れるまで文を止める"]); ax.set_xlim(-.45, 1.75); ax.set_ylim(0, 54); ax.set_ylabel("説明と違うページに離れる図の割合（%）"); ax.set_title("先に流すときの上乗せは、前の図の待ちから出る（主な場）")
    ax.legend(handles=[Patch(color=GRAY, label="式の値（平均の高さ÷40行）"), Patch(facecolor="white", edgecolor=INK, hatch="///", label="前の図がまだ待っていて離れた図"), Line2D([], [], color=INK, lw=2, label="95%の幅")], frameon=False, loc="upper right", fontsize=9.5)
    save(fig, f"a{NO}_away_share.png", SRC + "、図20枚")

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(8.6, 5.4)); y = np.arange(len(v))[::-1]
    ax.hlines(y, [x["stop_away_pct"] for x in v], [x["go_away_pct"] for x in v], color=LIGHT, lw=3, zorder=1)
    ax.plot([x["formula_pct"] for x in v], y, "|", color=GRAY, ms=17, mew=3, label="式の値（平均の高さ÷1ページの行）"); ax.plot([x["stop_away_pct"] for x in v], y, "s", color=ORANGE, ms=8, label="図を入れるまで文を止める"); ax.plot([x["go_away_pct"] for x in v], y, "o", color=BLUE, ms=9, label="文を先に流す")
    ax.set_yticks(y, [x["case"] for x in v]); ax.set_xlim(0, 70); ax.set_xlabel("説明と違うページに離れる図の割合（%）"); ax.set_title("図20枚で数えた10通りは、どれも先に流す方が多く離れる"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=3, fontsize=9.5)
    assert all(x["gap_low"] > 0 for x in v); save(fig, f"a{NO}_other_settings.png", SRC + "（変えた置き方は左の名前）、図20枚", y=-.09)
    print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"]); print(*v, sep="\n"); print(*rows, sep="\n")


if __name__ == "__main__":
    main()
