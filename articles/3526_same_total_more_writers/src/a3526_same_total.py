"""3526 用語の出る回数の合計を同じにして書き手を2人から10人に増やすと、いちばん多い言い方でない所の割合は何ポイント増えるのか？（用語のゆれ）

共通の場（場の種3525）の文書200通り。同じ20章・同じ出る回数の文書を、2人（10章ずつ）・5人（4章ずつ）・10人（2章ずつ）で書き分け、
いちばん多い言い方でない所の割合を比べる。
"""
import json
from common import *

NO = 3526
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


def gather(seed, near=.8):
    """用語ごとに中心の章をでたらめに1つ決め、出る回数の8割をその章に集める（合計の平均は変えない）"""
    home = np.random.default_rng([seed, 0]).integers(0, CHAPTERS, (DOCS, TERMS)); lam = PER_CHAPTER * CHAPTERS * term_weight()[None, :, None]
    part = np.where(np.arange(CHAPTERS) == home[..., None], near + (1 - near) / CHAPTERS, (1 - near) / CHAPTERS)
    return np.random.default_rng([seed, 1]).poisson(lam * part).astype(np.int32)


def three(f, uses=None):
    u = f["uses"] if uses is None else uses; c = {w: count_forms(u, written(f, w)) for w in (2, 5, 10)}; p = {w: fix_pct(c[w]) for w in c}; v = {w: waver_pct(c[w]) for w in c}
    d = {f"fix_{w}": mean_band(p[w]) for w in c}; d |= {f"waver_{w}": mean_band(v[w]) for w in c}
    d |= {"fix_10_minus_2": mean_band(p[10] - p[2]), "fix_5_minus_2": mean_band(p[5] - p[2]), "fix_10_minus_5": mean_band(p[10] - p[5]), "waver_10_minus_2": mean_band(v[10] - v[2])}
    return d, p, c


def naive(f, w, doc=0):
    """照らし合わせ用：1つの文書を1か所ずつ順に書いて、直す所を数える"""
    n = 0
    for t in range(TERMS):
        seen = {}
        for c in range(CHAPTERS):
            for _ in range(int(f["uses"][doc, t, c])):
                k = int(f["fav"][doc, t, c % w]); seen[k] = seen.get(k, 0) + 1
        n += sum(seen.values()) - max(seen.values(), default=0)
    return n


def main():
    out = start(); f = make_field(); m, p, c = three(f); q = p[10] - p[2]; out["main"] = m
    out["documents"] = {"not_more_with_10": int((q <= 0).sum()), "diff_q0_q10_q50_q90_q100": [float(q_inv(q, a)) for a in (0, .1, .5, .9, 1)], "not_more_5_to_10": int((p[10] <= p[5]).sum())}
    out["off_liked_form_formula_pct"] = 100 * (1 - (TOP_LOW + TOP_HIGH) / 2); out["total_uses"] = float(f["uses"].sum((1, 2)).mean())
    out["by_term_group"] = {n: {str(w): float(100 * to_fix(c[w])[:, a:b].sum() / c[w][:, a:b].sum()) for w in c} for n, a, b in (("1〜200番目", 0, 200), ("201〜1,000番目", 200, 1000))}
    out["naive_document1"] = {str(w): {"naive": naive(f, w), "array": int(to_fix(c[w])[0].sum())} for w in c}; print(out["naive_document1"])
    wcsv(DATA / "per_document.csv", [{"document": i + 1, **{f"fix_pct_{w}": float(p[w][i]) for w in p}, "diff_10_minus_2": float(q[i])} for i in range(DOCS)])
    out["remake"] = [{"seed": s, **three(make_field(s))[0]} for s in REMAKE]; out["remake_range"] = span([{k: v for k, v in r.items() if k != "seed"} for r in out["remake"]])
    rows = [("主な置き方", m)] + [(n, three(make_field(**kw))[0]) for n, kw in VARIANTS] + [("用語ごとに1つの章へ8割を集める", three(f, gather(NO))[0])]; out["cases"] = {n: d for n, d in rows}
    wcsv(RES / "cases.csv", [{"case": n, "fix_2": d["fix_2"][0], "fix_5": d["fix_5"][0], "fix_10": d["fix_10"][0], **{f"{k}{e}": d[k][i] for k in ("fix_10_minus_2", "fix_5_minus_2", "fix_10_minus_5", "waver_10_minus_2") for i, e in enumerate(("", "_low", "_high"))}} for n, d in rows]); write(out)

    # ---- 図1：書き手の人数ごと ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.9)); fig.subplots_adjust(wspace=.27, bottom=.17)
    for ax, k, t, y, top in ((axs[0], "fix", "いちばん多い言い方でない所", "用語の延べ回数のうちの割合（%）", 36), (axs[1], "waver", "2つ以上の言い方が出た用語", "用語1,000個のうちの割合（%）", 78)):
        for i, w in enumerate((2, 5, 10)):
            v = m[f"{k}_{w}"]; ax.bar(i, v[0], .6, color=COLOR[w]); whisker(ax, i, v, label="平均の幅" if i == 0 else None); ax.text(i, v[0] / 2, f"{lab(v[0])}%", ha="center", va="center", color="white", fontsize=12.5)
            ax.scatter([i + .2] * 5, [r[f"{k}_{w}"][0] for r in out["remake"]], s=15, color=GRAY, ec="white", lw=.5, zorder=3, label="場を作り直した5通り" if i == 0 else None)
        if k == "fix": ax.axhline(out["off_liked_form_formula_pct"], color=INK, ls=":", lw=1.3, label=f"みんなの好みから外れる割合の平均（式）{lab(out['off_liked_form_formula_pct'])}%")
        ax.set_xticks(range(3)); ax.set_xticklabels(["2人\n（10章ずつ）", "5人\n（4章ずつ）", "10人\n（2章ずつ）"]); ax.set_ylim(0, top); ax.set_ylabel(y); ax.set_title(t); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_by_writers.png", SRC + "。どれも同じ20章・同じ出る回数。左右で割る数が違う", y=.02)

    # ---- 図2：文書1つずつの差 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.7)); s = np.sort(q); neg = s <= 0; x = np.arange(1, DOCS + 1)
    ax.bar(x[~neg], s[~neg], .85, color=LIGHT, label=f"10人のほうが多い文書（{int((~neg).sum())}通り）"); ax.bar(x[neg], s[neg], .85, color=BROWN, label=f"10人のほうが少ないか同じ文書（{int(neg.sum())}通り）")
    ax.axhline(m["fix_10_minus_2"][0], color=INK, lw=1.2, label=f"200通りの平均 {lab(m['fix_10_minus_2'][0])}ポイント"); ax.axhline(0, color=INK, lw=.8); ax.set_xlabel("文書200通り（差の小さい順）"); ax.set_ylabel("10人の割合 − 2人の割合（ポイント）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("平均では増えるが、増え方は文書ごとに大きく違う"); save(fig, f"a{NO}_per_document.png", SRC)

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.6, 5))
    low = {"好まれる割合を80〜95%", "用語ごとに1つの章へ8割を集める"}
    for i, (n, d) in enumerate(rows):
        v = d["fix_10_minus_2"]; ax.barh(i, v[0], .6, color=PURPLE if i == 0 else BROWN if n in low else GRAY); ax.plot(v[1:], [i, i], color=INK, lw=1.4); ax.text(v[2] + .25, i, f"{lab(v[0], 2)}", va="center", fontsize=10)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=a, label=b) for a, b in ((PURPLE, "主な置き方"), (GRAY, "置き方を変えた確かめ"), (BROWN, "増えが小さい例"))], frameon=False, loc="center right", bbox_to_anchor=(1, .39), fontsize=9.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 18.5); ax.set_xlabel("2人から10人にしたときの、いちばん多い言い方でない所の割合の増え（ポイント）"); ax.set_title("増え方は、みんなの好みのそろい方で大きく変わる"); save(fig, f"a{NO}_cases.png", SRC + "。黒い線は平均の幅")


if __name__ == "__main__":
    main()
