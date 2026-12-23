"""3525 1人が同じ用語を平均3回使うとき、書き手が2人から5人に増えると、2つ以上の言い方が出る用語は何%から何%に増え、そのうち1か所直せばそろう用語は何%から何%になるのか？（用語のゆれ）

共通の場（場の種3525）の文書200通り。1人が4章ずつ書くので、2人の文書は8章、5人の文書は20章になる。
ゆれた用語の割合（平均は式で決まる）と、ゆれた用語のうち直す所が1か所だけの用語の割合を数える。
"""
import json
from common import *

NO = 3525
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。場の乱数の種 3525）"
REMAKE = range(352501, 352506)            # 場を作り直す種（5通り）
VARIANTS = [                              # 場の種は同じまま、1つだけ変える
    ("出やすさの偏りなし", dict(skew=0.0)), ("出やすさの偏りを弱く（順位の−0.7乗）", dict(skew=0.7)),
    ("好まれる割合を全部50%", dict(low=.5, high=.5)), ("好まれる割合を80〜95%", dict(low=.8, high=.95)),
    ("1章250回（1人1用語 平均1回）", dict(per=250)), ("1章2,500回（1人1用語 平均10回）", dict(per=2500)),
    ("書き手の癖（用語の3割）", dict(habit=.3))]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=1):
    """図の数字：四捨五入で小数 nd 桁、3桁ごとの区切り"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(t):
    return tuple(100 * x for x in t)


def span(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def start():
    got = rounded(field_check()); ok = got == FIELD_EXPECTED; print("共通の場の確かめ", ok, flush=True)
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}


def write(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def whisker(ax, x, t, **kw):
    """幅の線（縦）"""
    ax.plot([x, x], t[1:], color=INK, lw=1.4, **kw)


COLOR = {2: GREEN, 5: BLUE, 10: PURPLE}
GROUPS = [("1か所", 1, 1), ("2か所", 2, 2), ("3〜5か所", 3, 5), ("6〜10か所", 6, 10), ("11か所以上", 11, 10 ** 9)]


def count(f, w, per_kw):
    """書き手 w 人・1人4章の文書の、言い方ごとの回数。10人（40章）だけは出る回数を引き直す"""
    u = f["uses"][:, :, :4 * w] if 4 * w <= CHAPTERS else make_uses(chapters=4 * w, **per_kw)
    return count_forms(u, f["fav"][:, :, chapter_writer(w, 4 * w)])


def pair(f):
    a, b = count(f, 2, {}), count(f, 5, {}); d = {}
    for w, c in ((2, a), (5, b)):
        g = wavering(c); d[f"waver_{w}"] = mean_band(waver_pct(c)); d[f"one_{w}"] = pct(ratio_band((to_fix(c) == 1).sum(1), g.sum(1)))
    d["waver_diff"] = mean_band(waver_pct(b) - waver_pct(a)); d["one_diff"] = (d["one_5"][0] - d["one_2"][0],)
    return d


def naive(f, w, doc=0):
    """照らし合わせ用：1つの文書を1か所ずつ順に書いて数える"""
    wav = one = 0
    for t in range(TERMS):
        seen = {}
        for c in range(4 * w):
            for _ in range(int(f["uses"][doc, t, c])):
                k = int(f["fav"][doc, t, c % w]); seen[k] = seen.get(k, 0) + 1
        wav += len(seen) >= 2; one += len(seen) >= 2 and sum(seen.values()) - max(seen.values()) == 1
    return [wav, one]


def main():
    out = start(); f = make_field(); m = pair(f); C = {w: count(f, w, {}) for w in (2, 5, 10)}; out["main"] = m; out["by_writers"] = {}; dist = []
    for w, c in C.items():
        x, g, v = to_fix(c), wavering(c), waver_pct(c)
        out["by_writers"][str(w)] = {"chapters": 4 * w, "total_uses": float(c.sum((1, 2)).mean()), "waver": mean_band(v), "waver_formula": formula_waver(w, 4 * w), "one": pct(ratio_band((x == 1).sum(1), g.sum(1))),
            "waver_terms": float(g.sum(1).mean()), "one_terms": mean_band((x == 1).sum(1)), "fix_per_waver_term": ratio_band(x.sum(1), g.sum(1)), "fix_median_of_waver_terms": float(q_inv(x[g], .5)),
            "waver_q": [float(q_inv(v, a)) for a in (0, .1, .9, 1)], "waver_top200": float(100 * g[:, :200].mean()), "waver_rest800": float(100 * g[:, 200:].mean()),
            "one_top200": pct(ratio_band((x == 1)[:, :200].sum(1), g[:, :200].sum(1))), "one_rest800": pct(ratio_band((x == 1)[:, 200:].sum(1), g[:, 200:].sum(1)))}
        for n, lo, hi in GROUPS:
            r = pct(ratio_band((g & (x >= lo) & (x <= hi)).sum(1), g.sum(1))); dist.append({"writers": w, "to_fix": n, "share_pct": r[0], "low": r[1], "high": r[2]})
    out["to_fix_groups"] = dist; wcsv(DATA / "to_fix_groups.csv", dist)
    wcsv(DATA / "per_document.csv", [{"document": i + 1, **{f"waver_{w}": float(waver_pct(C[w])[i]) for w in (2, 5)}, **{f"one_terms_{w}": int((to_fix(C[w])[i] == 1).sum()) for w in (2, 5)}} for i in range(DOCS)])
    out["naive_document1"] = {str(w): {"naive": naive(f, w), "array": [int(wavering(C[w])[0].sum()), int((to_fix(C[w])[0] == 1).sum())]} for w in (2, 5)}; print(out["naive_document1"])
    out["remake"] = [{"seed": s, **pair(make_field(s))} for s in REMAKE]; out["remake_range"] = span([{k: v for k, v in r.items() if k != "seed"} for r in out["remake"]])
    rows = [("主な置き方", m)] + [(n, pair(make_field(**kw))) for n, kw in VARIANTS]; out["cases"] = {n: d for n, d in rows}
    wcsv(RES / "cases.csv", [{"case": n, **{f"{k}{e}": d[k][i] for k in ("waver_2", "waver_5", "waver_diff", "one_2", "one_5") for i, e in enumerate(("", "_low", "_high"))}} for n, d in rows]); write(out)

    # ---- 図1：書き手の人数ごと ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.9)); fig.subplots_adjust(wspace=.27, bottom=.2)
    for ax, k, t, y in ((axs[0], "waver", "2つ以上の言い方が出た用語", "用語1,000個のうちの割合（%）"), (axs[1], "one", "そのうち1か所直せばそろう用語", "ゆれた用語のうちの割合（%）")):
        for i, w in enumerate((2, 5, 10)):
            b = out["by_writers"][str(w)]; q = b[k]; ax.bar(i, q[0], .6, color=COLOR[w]); whisker(ax, i, q); ax.text(i, q[2] + 2.4, f"{lab(q[0])}%", ha="center")
            if k == "waver": ax.plot([i - .38, i + .38], [b["waver_formula"]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None)
            if w < 10: ax.scatter([i + .2] * 5, [r[f"{k}_{w}"][0] for r in out["remake"]], s=15, color=GRAY, ec="white", lw=.5, zorder=3, label="場を作り直した5通り" if i == 0 else None)
        ax.plot([], [], color=INK, lw=1.4, label="平均の幅"); ax.set_xticks(range(3)); ax.set_xticklabels(["2人\n（8章）", "5人\n（20章）", "10人\n（40章）"]); ax.set_ylim(0, 90); ax.set_ylabel(y); ax.set_title(t); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_by_writers.png", SRC + "。1人が4章ずつ書くので、人数が増えると文書も長くなる", y=.05)

    # ---- 図2：直す所の数の内わけ ----
    fig, ax = plt.subplots(figsize=(9.6, 4.7))
    for j, w in enumerate((2, 5)):
        for i, d in enumerate([d for d in dist if d["writers"] == w]):
            x = i + (j - .5) * .38; ax.bar(x, d["share_pct"], .36, color=COLOR[w], label=f"書き手{w}人（{4 * w}章）" if i == 0 else None); whisker(ax, x, (0, d["low"], d["high"])); ax.text(x, d["high"] + 1, f"{lab(d['share_pct'])}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([g[0] for g in GROUPS]); ax.set_xlabel("1つの用語の、直す所の数"); ax.set_ylabel("ゆれた用語のうちの割合（%）"); ax.set_ylim(0, 62); ax.legend(frameon=False)
    ax.set_title("書き手5人の文書では、1か所で済む用語の割合が小さい"); save(fig, f"a{NO}_to_fix_groups.png", SRC + "。縦の細い線は平均の幅")

    # ---- 図3：置き方を変える ----
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 5), sharey=True); fig.subplots_adjust(wspace=.06, bottom=.2)
    for ax, k, t in ((axs[0], "waver", "ゆれた用語（1,000個のうち、%）"), (axs[1], "one", "1か所で済む用語（ゆれた用語のうち、%）")):
        for i, (n, d) in enumerate(rows):
            a, b = d[f"{k}_2"][0], d[f"{k}_5"][0]; ax.annotate("", (b, i), (a, i), arrowprops=dict(arrowstyle="-|>", color=INK if i == 0 else GRAY, lw=1.8 if i == 0 else 1.3, shrinkA=5, shrinkB=5))
            for v, w in ((a, 2), (b, 5)): ax.scatter(v, i, s=52, color=COLOR[w], zorder=3, label=f"書き手{w}人" if i == 0 else None); ax.text(v, i - .24, lab(v), ha="center", va="bottom", fontsize=8.5)
        ax.set_xlim(0, 80); ax.set_xlabel(t); ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows], fontsize=9.5); ax.set_ylim(len(rows) - .5, -.75)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .97))
    save(fig, f"a{NO}_cases.png", SRC, y=.05)


if __name__ == "__main__":
    main()
