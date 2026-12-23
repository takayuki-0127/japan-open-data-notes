"""記事3156：図を10枚から30枚に増やすと、離れる図の割合は何ポイント増え、2つの決まりのどちらで大きく増えるか"""
NO = 3156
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


def grow(few=10, many=30, seed=FIELD_SEED, fk={}, even=False, **pk):
    """few 枚と many 枚で離れる割合（文書ごと）と、増えた分"""
    q = [[rate(F) for F in both(*(even_field(n, seed) if even else field(n, seed, **fk)), **pk)] for n in (few, many)]
    return q, q[1][0] - q[0][0], q[1][1] - q[0][1]


def main():
    out = {"field_check": check_field()}
    q, a, b = grow(); g = lambda v: b4(mean_band(v), 100)
    out["main"] = {"go_10": g(q[0][0]), "go_30": g(q[1][0]), "stop_10": g(q[0][1]), "stop_30": g(q[1][1]), "go_rise_pt": g(a), "stop_rise_pt": g(b), "rise_gap_pt": g(a - b)}
    out["docs_rise_pct"] = {"go_rise": r4(100 * (a > 0).mean()), "stop_rise": r4(100 * (b > 0).mean())}
    t = []
    for n in (1, 2, 5, 10, 15, 20, 25, 30):
        s, h = field(n); z = {"figures": n, "formula_pct": r4(100 * h.mean() / 40)}
        for nm, F in zip(("go", "stop"), both(s, h)):
            w = waited(F); m = g(rate(F)); z |= {nm + "_away_pct": m[0], nm + "_low": m[1], nm + "_high": m[2], nm + "_waited_pct": r4(100 * w.mean()), nm + "_not_waited_pct": r4(100 * (away(F) & ~w).mean())}
        t.append(z)
    write_csv(RES / "by_figures.csv", t)
    v = []
    for nm, fk, pk in variants() + [("1区間に1枚ずつ", None, {})]:
        q, c, d = grow(even=True) if fk is None else grow(fk=fk, **pk); x, y, z = g(c), g(d), g(c - d)
        v.append({"case": nm, "go_10": r4(100 * q[0][0].mean()), "go_30": r4(100 * q[1][0].mean()), "stop_10": r4(100 * q[0][1].mean()), "stop_30": r4(100 * q[1][1].mean()), "go_rise": x[0], "go_low": x[1], "go_high": x[2], "stop_rise": y[0], "stop_low": y[1], "stop_high": y[2], "rise_gap": z[0], "gap_low": z[1], "gap_high": z[2]})
    write_csv(RES / "variants.csv", v)
    # 文章100行あたりの図の枚数をそろえ、枚数と文章の長さを一緒に変える
    e = []
    for per, pairs in ((1.6667, ((5, 300), (10, 600), (20, 1200))), (2.5, ((15, 600), (30, 1200))), (3.3333, ((10, 300), (20, 600))), (5.0, ((15, 300), (30, 600)))):
        for n, L in pairs:
            A, B = both(*field(n, lines=L), lines=L); x, y = g(rate(A)), g(rate(B)); e.append({"figures_per_100_lines": per, "figures": n, "lines": L, "go_away_pct": x[0], "go_low": x[1], "go_high": x[2], "stop_away_pct": y[0], "stop_low": y[1], "stop_high": y[2]})
    write_csv(RES / "same_density.csv", e)
    out["remake"] = []
    for k in SEEDS:
        _, c, d = grow(seed=k); out["remake"].append({"seed": k, "go_rise": r4(100 * c.mean()), "stop_rise": r4(100 * d.mean()), "rise_gap": r4(100 * (c - d).mean())})
    out["remake_range"] = {k: span([x[k] for x in out["remake"]]) for k in ("go_rise", "stop_rise", "rise_gap")}
    # 1区間に1枚ずつ置くとき
    w = []
    for n in (5, 10, 15, 20, 25, 30):
        A, B = both(*even_field(n)); x, y, z = g(rate(A)), g(rate(B)), g(rate(A) - rate(B)); w.append({"figures": n, "go_away_pct": x[0], "go_low": x[1], "go_high": x[2], "stop_away_pct": y[0], "stop_low": y[1], "stop_high": y[2], "go_minus_stop": z[0], "gap_low": z[1], "gap_high": z[2]})
    write_csv(RES / "even_by_figures.csv", w); out["even_remake"] = []
    for k in SEEDS:
        _, c, d = grow(seed=k, even=True); out["even_remake"].append({"seed": k, "go_rise": r4(100 * c.mean()), "stop_rise": r4(100 * d.mean()), "rise_gap": r4(100 * (c - d).mean())})
    out["even_remake_range"] = {k: span([x[k] for x in out["even_remake"]]) for k in ("go_rise", "stop_rise", "rise_gap")}
    write_json(out); bins = [np.floor(10 * x + 1e-9).astype(int) * 10 for x in (a, b)]                 # 文書ごとの増えを10ポイントきざみで数える
    write_csv(DATA / "rise_per_document.csv", [{"rise_from_pt": int(k), "rise_to_pt": int(k) + 10, "go_documents": int((bins[0] == k).sum()), "stop_documents": int((bins[1] == k).sum())} for k in np.unique(bins)])

    # 図1：枚数と離れる割合
    fig, ax = plt.subplots(figsize=(8.4, 5)); x = [z["figures"] for z in t]
    ax.plot(x, [z["formula_pct"] for z in t], color=GRAY, lw=2, label="式の値（平均の高さ÷40行）")
    for nm, col, st, lab in (("go", BLUE, "-o", "文を先に流す"), ("stop", ORANGE, "--s", "図を入れるまで文を止める")):
        ax.plot(x, [z[nm + "_away_pct"] for z in t], st, color=col, ms=7, label=lab); ax.vlines(x, [z[nm + "_low"] for z in t], [z[nm + "_high"] for z in t], color=INK, lw=1.4, zorder=3)
        for z in t:
            if z["figures"] in (10, 20, 30): ax.annotate(f"{show(z[nm + '_away_pct'])}%", (z["figures"], z[nm + "_away_pct"]), xytext=(0, 9 if nm == "go" or z["figures"] > 10 else -19), textcoords="offset points", ha="center", fontsize=10.5)
    ax.plot([], [], color=INK, lw=1.4, label="95%の幅"); ax.set_ylim(0, 52); ax.set_xlim(0, 31.8); ax.set_xticks(x); ax.set_xlabel("図の枚数（文章は600行のまま）"); ax.set_ylabel("説明と違うページに離れる図の割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("図が増えるほど、先に流す方が式から大きく離れていく（主な場）")
    save(fig, f"a{NO}_by_figures.png", SRC)

    # 図2：内わけ
    fig, ax = plt.subplots(figsize=(8.4, 5)); T = {z["figures"]: z for z in t}
    for i, n in enumerate((10, 20, 30)):
        for nm, col, dx in (("go", BLUE, -.2), ("stop", ORANGE, .2)):
            lo, hi = T[n][nm + "_not_waited_pct"], T[n][nm + "_waited_pct"]; ax.bar(i + dx, lo, .36, color=col); ax.bar(i + dx, hi, .36, bottom=lo, facecolor="white", edgecolor=col, hatch="///", lw=1.2)
            ax.text(i + dx, lo / 2, f"{show(lo)}%", ha="center", color="white", fontsize=11); ax.text(i + dx, lo + hi + .7, f"待ち {show(hi)}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3), ["図10枚", "図20枚", "図30枚"]); ax.set_ylim(0, 60); ax.set_ylabel("離れる図の割合（%）"); ax.set_title("先に流す方の増えは、前の図の待ちで離れる図から出る（主な場）")
    ax.legend(handles=[Patch(color=BLUE, label="文を先に流す"), Patch(color=ORANGE, label="図を入れるまで文を止める"), Patch(facecolor="white", edgecolor=INK, hatch="///", label="斜線：前の図がまだ待っていて離れた図")], frameon=False, loc="upper left", fontsize=10, ncol=2); save(fig, f"a{NO}_breakdown.png", SRC)

    # 図3：置き方を変えた増え
    fig, ax = plt.subplots(figsize=(8.6, 6)); y = np.arange(len(v))[::-1]
    for nm, col, dy, lab in (("go", BLUE, .19, "文を先に流す"), ("stop", ORANGE, -.19, "図を入れるまで文を止める")):
        ax.barh(y + dy, [z[nm + "_rise"] for z in v], .36, color=col, label=lab); ax.hlines(y + dy, [z[nm + "_low"] for z in v], [z[nm + "_high"] for z in v], color=INK, lw=1.4)
        for i, z in zip(y, v): ax.text(max(z[nm + "_high"], 0) + .2, i + dy, show(z[nm + "_rise"]), va="center", fontsize=10)
    ax.plot([], [], color=INK, lw=1.4, label="95%の幅"); ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y, [z["case"] for z in v]); ax.set_xlabel("図を10枚から30枚にしたときの、離れる割合の増え（ポイント）"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .02))
    assert all(z["gap_low"] > 0 for z in v[:-1]) and v[-1]["gap_high"] < 0; ax.set_title("9通りは先に流す方が大きく増え、1区間に1枚ずつだと逆になる"); save(fig, f"a{NO}_other_settings.png", SRC + "（変えた置き方は左の名前）")
    print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"]); print(*t, *v, *e, sep="\n")


if __name__ == "__main__":
    main()
