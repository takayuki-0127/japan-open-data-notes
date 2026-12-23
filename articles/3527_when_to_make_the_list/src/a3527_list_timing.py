"""3527 全体の4分の1を書いた所で用語の一覧を作るのと、半分の所で作るのとで、書き終えてから直す所の数は何倍違うのか？（用語のゆれ）

共通の場（場の種3525）の文書200通り。k 章まで書いた所で、それまでに出た用語を、その時点でいちばん多い言い方で一覧に載せる。
残りの章は、載った用語は一覧のとおり、載っていない用語は自分の好きな言い方で書く。書き終えてから直す所を数える。
"""
import json
from common import *

NO = 3527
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


ROUND = "1章ずつ順に"
BLOCK = "1人が続けて4章"


def listed(f, k, form):
    """k 章の所で一覧を作ったときの［直す所・前に書いた分・載らなかった用語の分・載った用語の数・ゆれた用語の割合］（文書ごと）"""
    u = f["uses"]; std = common_form(u[:, :, :k], form[:, :, :k]) if k else np.full(u.shape[:2], -1); on = std >= 0
    new = form.copy(); new[:, :, k:] = np.where(on[..., None], std[..., None], form[:, :, k:]); c = count_forms(u, new); tot = c.sum(-1)
    left = tot - np.take_along_axis(c, np.maximum(std, 0)[..., None], -1)[..., 0]; early = np.where(on, left, 0).sum(1); miss = np.where(on, 0, tot - c.max(-1)).sum(1)
    return early + miss, early, miss, on.sum(1), waver_pct(c)


def form_of(f, how=ROUND, writers=WRITERS):
    return written(f, writers) if how == ROUND else f["fav"][:, :, np.arange(CHAPTERS) // (CHAPTERS // writers)]


def two(f, form):
    a, b, z = listed(f, 5, form)[0], listed(f, 10, form)[0], listed(f, 0, form)[0]
    return {"quarter": mean_band(a), "half": mean_band(b), "none": mean_band(z), "times": ratio_band(b, a), "quarter_left_pct": pct(ratio_band(a, z)), "half_left_pct": pct(ratio_band(b, z))}


def by_chapter(f, form):
    """1〜19章のどこで作るか（平均）と、文書ごとの直す所［章×文書］"""
    r = [listed(f, k, form) for k in range(1, CHAPTERS)]
    return [{"chapter": k + 1, "to_fix": float(x[0].mean()), "already_written": float(x[1].mean()), "not_listed": float(x[2].mean()), "listed_terms": float(x[3].mean()), "waver_pct": float(x[4].mean())} for k, x in enumerate(r)], np.stack([x[0] for x in r])


def best(rows):
    x = min(rows, key=lambda r: r["to_fix"]); return {"chapter": x["chapter"], "to_fix": x["to_fix"]}


def naive(f, k, doc=0):
    """照らし合わせ用：1つの文書を1か所ずつ順に書き、k 章の終わりで一覧を作り、最後に直す所を数える"""
    n = 0
    for t in range(TERMS):
        seen, order, std = {}, [], None
        for c in range(CHAPTERS):
            if c == k and seen: std = max(order, key=lambda x: (seen[x], -order.index(x)))
            for _ in range(int(f["uses"][doc, t, c])):
                x = int(f["fav"][doc, t, c % WRITERS]) if std is None else std
                if x not in seen: order.append(x)
                seen[x] = seen.get(x, 0) + 1
        n += sum(seen.values()) - (seen[std] if std is not None else max(seen.values(), default=0))
    return n


def main():
    out = start(); f = make_field(); form = form_of(f); m = two(f, form); rows, per = by_chapter(f, form); a, b = per[4], per[9]; out["main"] = m
    out["by_chapter"] = rows; out["best"] = best(rows); pick = per.argmin(0) + 1
    out["documents"] = {"half_more_than_quarter": int((b > a).sum()), "best_chapter_counts": {str(k): int((pick == k).sum()) for k in np.unique(pick)}, "times_q0_q10_q90_q100": [float(q_inv(b / a, q)) for q in (0, .1, .9, 1)], "waver_none": float(waver_pct(count_forms(f["uses"], form)).mean())}
    out["two_vs_quarter"] = mean_band(per[4] - per[1])
    fb = form_of(f, BLOCK); rb, _ = by_chapter(f, fb); out["block"] = {**two(f, fb), "by_chapter": rb, "best": best(rb)}
    out["naive_document1"] = {str(k): {"naive": naive(f, k), "array": int(listed(f, k, form)[0][0])} for k in (1, 2, 5, 10)}; print(out["naive_document1"], flush=True)
    wcsv(DATA / "by_chapter.csv", [{"order": n, **r} for n, x in ((ROUND, rows), (BLOCK, rb)) for r in x]); wcsv(DATA / "per_document.csv", [{"document": i + 1, "quarter": int(a[i]), "half": int(b[i]), "best_chapter": int(pick[i])} for i in range(DOCS)])
    out["remake"] = []
    for s in REMAKE:
        g = make_field(s); d = two(g, form_of(g)); d["block_times"] = two(g, form_of(g, BLOCK))["times"]; out["remake"].append({"seed": s, **d, "best": best(by_chapter(g, form_of(g))[0])}); print(s, flush=True)
    out["remake_range"] = span([{k: v for k, v in r.items() if k not in ("seed", "best")} for r in out["remake"]])
    cases = [("主な置き方（1章ずつ順に・5人）", m, best(rows))]
    for n, kw in VARIANTS:
        g = make_field(**kw); cases.append((n, two(g, form_of(g)), best(by_chapter(g, form_of(g))[0]))); print(n, flush=True)
    for w in (2, 10):
        g = form_of(f, ROUND, w); cases.append((f"書き手{w}人（1章ずつ順に）", two(f, g), best(by_chapter(f, g)[0])))
    cases.append(("1人が続けて4章書く順", {k: v for k, v in out["block"].items() if k not in ("by_chapter", "best")}, out["block"]["best"]))
    out["cases"] = {n: {**d, "best": z} for n, d, z in cases}
    wcsv(RES / "cases.csv", [{"case": n, "quarter": d["quarter"][0], "half": d["half"][0], "none": d["none"][0], "times": d["times"][0], "times_low": d["times"][1], "times_high": d["times"][2], "best_chapter": z["chapter"], "best_to_fix": z["to_fix"]} for n, d, z in cases]); write(out)

    # ---- 図1・図2：一覧を作る章ごとの直す所 ----
    def stack(ax, rr, none):
        x = [r["chapter"] for r in rr]; e = np.array([r["already_written"] for r in rr]); q = np.array([r["not_listed"] for r in rr])
        ax.bar(x, e, .72, color=ORANGE, ec=ORANGE, label="一覧より前に書いた分"); ax.bar(x, q, .72, bottom=e, color="white", ec=ORANGE, hatch="////", label="一覧に載らなかった用語の分")
        ax.axhline(none, color=BLUE, lw=1.6, label=f"一覧なし {lab(none)}か所"); ax.set_xticks([1, 2, 3, 4, 5, 10, 15, 19]); ax.set_ylim(0, 4300); ax.set_xlabel("一覧を作った所（章の終わり）"); return e + q
    fig, ax = plt.subplots(figsize=(9.8, 5)); y = stack(ax, rows, m["none"][0])
    for k, t in ((2, f"2章\n{lab(y[1])}\n（最少）"), (5, f"4分の1\n{lab(y[4])}"), (10, f"半分\n{lab(y[9])}")): ax.annotate(t, (k, y[k - 1]), (k - (k == 10) * .5, y[k - 1] + 260), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkA=0, shrinkB=0))
    ax.set_ylabel("書き終えてから直す所（1文書の平均、か所）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .84), fontsize=9.5); ax.set_title(f"半分の所は4分の1の所の{lab(m['times'][0], 2)}倍。ただし最少は{best(rows)['chapter']}章の所"); save(fig, f"a{NO}_by_chapter.png", SRC + "。書き手5人が1章ずつ順に書く")
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True); fig.subplots_adjust(wspace=.06, bottom=.24)
    for ax, rr, z, t in ((axs[0], rows, m, "5人が1章ずつ順に書く"), (axs[1], rb, out["block"], "1人が続けて4章書く")):
        y = stack(ax, rr, z["none"][0]); ax.lines[-1].set_label("一覧なし"); ax.set_title(f"{t}：半分は4分の1の{lab(z['times'][0], 2)}倍", fontsize=12)
        for k, dx, dy in ((best(rr)["chapter"], -.6, 750), (5, .2, 850), (10, -.7, 450)): ax.annotate(f"{k}章 {lab(y[k - 1])}", (k, y[k - 1]), (k + dx, y[k - 1] + dy), ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkA=0, shrinkB=0))
    axs[0].set_ylabel("書き終えてから直す所（1文書の平均、か所）"); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .05), fontsize=9.5); save(fig, f"a{NO}_order.png", SRC, y=.04)

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    for i, (n, d, z) in enumerate(cases):
        v = d["times"]; ax.barh(i, v[0], .6, color=ORANGE if i == 0 else BROWN if i == len(cases) - 1 else GRAY); ax.plot(v[1:], [i, i], color=INK, lw=1.4); ax.text(v[2] + .05, i, f"{lab(v[0], 2)}倍（最少は{z['chapter']}章）", va="center", fontsize=9.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=a, label=b) for a, b in ((ORANGE, "主な置き方"), (GRAY, "置き方を変えた確かめ"), (BROWN, "受け持つ順を変えた例"))], frameon=False, loc="center right", fontsize=9.5)
    ax.set_yticks(range(len(cases))); ax.set_yticklabels([n for n, *_ in cases], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 4.6); ax.set_xlabel("半分の所で作ったときの直す所 ÷ 4分の1の所で作ったときの直す所（倍）"); ax.set_title("倍率も、直す所が最少になる章も、置き方で動く"); save(fig, f"a{NO}_cases.png", SRC + "。黒い線は平均の幅")


if __name__ == "__main__":
    main()
