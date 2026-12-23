"""記事3154：図を入れるまで文を止めると、文を先に流すより、文書は平均何ページ増えるか"""
NO = 3154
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


def main():
    out = {"field_check": check_field()}
    s, h = field(); A, B = both(s, h); p, q = A["pages"], B["pages"]; d = q - p
    out["main"] = {"go_pages": b4(mean_band(p)), "stop_pages": b4(mean_band(q)), "added_pages": b4(mean_band(d)), "added_pct": b4(ratio_band(d, p), 100)}
    out["added_docs_pct"] = {k: r4(100 * v.mean()) for k, v in (("fewer", d < 0), ("0", d == 0), ("1", d == 1), ("2", d == 2), ("3", d == 3), ("4plus", d >= 4))}; out["added_max"] = int(d.max())
    ea, eb = blank_sum(A)[0] / 40, blank_sum(B)[0] / 40
    out["blank_pages"] = {"go": b4(mean_band(ea)), "stop": b4(mean_band(eb)), "gap": b4(mean_band(eb - ea))}
    ta, tb = (np.maximum(F["blank"], 0).sum(1) for F in (A, B))                 # 最後のページも入れた空き
    out["identity"] = {"lines_add_up": bool((p * 40 == 600 + h.sum(1) + ta).all() and (q * 40 == 600 + h.sum(1) + tb).all()), "added_equals_blank_gap": bool((d * 40 == tb - ta).all())}
    low = -(-(600 + h.sum(1)) // 40); out["same_as_least_pct"] = {"go": r4(100 * (p == low).mean()), "stop": r4(100 * (q == low).mean())}

    t = []
    for n in (1, 5, 10, 20, 30):
        s1, h1 = field(n); C, D = both(s1, h1); g = b4(mean_band(D["pages"] - C["pages"])); t.append({"figures": n, "go_pages": r4(C["pages"].mean()), "stop_pages": r4(D["pages"].mean()), "added": g[0], "low": g[1], "high": g[2], "added_per_10_figures": r4(10 * (D["pages"] - C["pages"]).mean() / n)})
    write_csv(RES / "by_figures.csv", t)
    v = []
    for nm, fk, pk in variants() + [("1区間に1枚ずつ", None, {})]:
        s1, h1 = even_field() if fk is None else field(**fk); C, D = both(s1, h1, **pk); e = D["pages"] - C["pages"]; g = b4(mean_band(e)); w = b4(ratio_band(e, C["pages"]), 100)
        v.append({"case": nm, "go_pages": r4(C["pages"].mean()), "stop_pages": r4(D["pages"].mean()), "added": g[0], "low": g[1], "high": g[2], "added_pct": w[0], "pct_low": w[1], "pct_high": w[2]})
    write_csv(RES / "variants.csv", v)
    out["remake"] = [{"seed": k, "added": r4((lambda C, D: (D["pages"] - C["pages"]).mean())(*both(*field(seed=k))))} for k in SEEDS]; out["remake_range"] = span([x["added"] for x in out["remake"]])
    write_json(out); tab = [{"added_pages": k, "documents": int((d == k).sum())} for k in range(int(d.max()) + 1)]; write_csv(DATA / "added_pages.csv", tab)

    kw = dict(facecolor="white", edgecolor=INK, lw=1.5)
    # 図1：増えたページの数の分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.7)); y = [100 * x["documents"] / DOCS for x in tab]; ax.bar(range(len(y)), y, .62, label="文書の割合（止めるページの数−先に流すページの数）", **kw)
    for i, x in enumerate(y): ax.text(i, x + 1, f"{show(x, 1 if x >= 1 else 3)}%", ha="center", fontsize=11.5)
    m = out["main"]["added_pages"]; ax.axvline(m[0], color=INK, ls=":", lw=1.6, ymax=.9); ax.text(m[0] + .06, 61.5, f"平均{show(m[0], 2)}ページ", ha="left", fontsize=11); ax.set_ylim(0, 72)
    ax.set_xticks(range(len(y)), [f"+{i}ページ" if i else "同じ" for i in range(len(y))]); ax.set_ylabel("文書の割合（%）"); ax.set_title("止めて増えるのは1ページが多く、2ページ以上も3本に1本"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    save(fig, f"a{NO}_added_pages.png", SRC + "、図20枚、文書20,000本")

    # 図2：図の枚数とページの数
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.7)); x = [z["figures"] for z in t]
    a1.plot(x, [z["go_pages"] for z in t], "-o", color=BLUE, label="文を先に流す"); a1.plot(x, [z["stop_pages"] for z in t], "--s", color=ORANGE, label="図を入れるまで文を止める"); a1.set_ylim(0, 31); a1.set_ylabel("ページの数（平均）"); a1.legend(frameon=False, loc="lower right"); a1.set_title("ページの数", fontsize=12)
    a2.bar(range(len(t)), [z["added"] for z in t], .6, label="止める−先に流す", **kw)
    for i, z in enumerate(t): a2.text(i, z["added"] + .05, show(z["added"], 2) if z["added"] else "0", ha="center")
    a2.set_ylim(0, 2.4); a2.set_xticks(range(len(t)), x); a2.set_ylabel("増えるページの数（平均）"); a2.legend(frameon=False, loc="upper left"); a2.set_title("2つの決まりの差", fontsize=12)
    a1.set_xticks(x); [z.set_xlabel("図の枚数") for z in (a1, a2)]; fig.suptitle("図が多い文書ほど、止めて増えるページも多い（主な場）", y=1.0); fig.tight_layout(); save(fig, f"a{NO}_by_figures.png", SRC)

    # 図3：置き方を変える
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True); y = np.arange(len(v))[::-1]
    for ax, k, nd, lab, top in ((a1, "added", 2, "増えるページの数（平均）", 3.1), (a2, "added_pct", 1, "先に流すページの数に対する割合（%）", 14)):
        ax.barh(y, [z[k] for z in v], .62, label="止める−先に流す", **kw); ax.set_xlabel(lab); ax.set_xlim(0, top)
        for i, z in zip(y, v): ax.text(z[k] + top * .015, i, show(z[k], nd), va="center", fontsize=10.5)
    a1.set_yticks(y, [z["case"] for z in v]); a2.legend(frameon=False, loc="lower right"); fig.suptitle("文章の長さを変えると、増えるページはほぼ同じでも、割合は変わる", y=.99); fig.tight_layout()
    save(fig, f"a{NO}_other_settings.png", SRC + "（変えた置き方は左の名前）、図20枚")
    print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"]); print(*t, *v, *tab, sep="\n")


if __name__ == "__main__":
    main()
