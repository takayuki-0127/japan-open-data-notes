"""3528 よく出る200語だけの一覧を先に配ると、ゆれる用語の数は何割減り、いちばん多い言い方でない所は何割減るのか？（用語のゆれ）

共通の場（場の種3525）の文書200通り。載せた用語は、いちばん好まれる言い方で全員が必ず書く。
ゆれた用語の数の減り（平均は式で決まる）と、いちばん多い言い方でない所の減りを、載せる語の数と選び方を変えて比べる。
"""
import json
from common import *

NO = 3528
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


LISTED = 200


def cut(a, b):
    """b に対して a が何%減ったか（平均どうしの割り算）と幅"""
    r = ratio_band(a, b); return 100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])


def with_list(f, on, c0=None):
    """on［文書×用語］の用語を、いちばん好まれる言い方（0番）で全員が書く"""
    u, form = f["uses"], written(f); c0 = count_forms(u, form) if c0 is None else c0; c = count_forms(u, np.where(on[..., None], 0, form).astype(np.int8))
    return {"waver_cut": cut(wavering(c).sum(1), wavering(c0).sum(1)), "fix_cut": cut(to_fix(c).sum(1), to_fix(c0).sum(1)), "waver_terms": mean_band(wavering(c).sum(1)), "to_fix": mean_band(to_fix(c).sum(1)),
            "cover": pct(ratio_band(np.where(on, u.sum(-1), 0).sum(1), u.sum((1, 2))))}, c


def top(n=LISTED):
    return np.broadcast_to(np.arange(TERMS) < n, (DOCS, TERMS))


def formula_by_term():
    """用語ごとの、ゆれる割合の式の値（既定の書き方）。formula_waver と同じ式を、用語で平均する前で止めたもの"""
    lam = PER_CHAPTER * term_weight()[:, None]; q = TOP_LOW + (TOP_HIGH - TOP_LOW) * (np.arange(2000) + .5) / 2000; none = np.exp(-lam * CHAPTERS); r = 1 - none; a = 1 - np.exp(-lam * CHAPTERS / WRITERS)
    for p in [q] + [(1 - q) * k for k in REST]:
        r = r - ((1 - a + a * p) ** WRITERS - none)
    return r.mean(1)


def naive(f, n, doc=0):
    """照らし合わせ用：1つの文書を1か所ずつ順に書いて、ゆれた用語と直す所を数える"""
    wav = fix = 0
    for t in range(TERMS):
        seen = {}
        for c in range(CHAPTERS):
            for _ in range(int(f["uses"][doc, t, c])):
                k = 0 if t < n else int(f["fav"][doc, t, c % WRITERS]); seen[k] = seen.get(k, 0) + 1
        wav += len(seen) >= 2; fix += sum(seen.values()) - max(seen.values(), default=0)
    return [wav, fix]


def main():
    out = start(); f = make_field(); c0 = count_forms(f["uses"], written(f)); m, c = with_list(f, top(), c0); e = formula_by_term(); x0 = to_fix(c0); g0 = wavering(c0)
    out["main"] = m; out["none"] = {"waver_terms": mean_band(g0.sum(1)), "to_fix": mean_band(x0.sum(1))}; out["waver_cut_formula"] = float(100 * e[:LISTED].sum() / e.sum()); out["cover_formula"] = float(100 * term_weight()[:LISTED].sum())
    out["groups"] = {n: {"waver_pct": float(100 * g0[:, a:b].mean()), "waver_terms": float(g0[:, a:b].sum(1).mean()), "to_fix": float(x0[:, a:b].sum(1).mean())} for n, a, b in (("1〜200番目", 0, 200), ("201〜1,000番目", 200, 1000))}
    q = 100 * (1 - to_fix(c).sum(1) / x0.sum(1)); out["documents_fix_cut_q0_q10_q90_q100"] = [float(q_inv(q, a)) for a in (0, .1, .9, 1)]
    out["naive_document1"] = {"naive": naive(f, LISTED), "array": [int(wavering(c)[0].sum()), int(to_fix(c)[0].sum())]}; print(out["naive_document1"], flush=True)
    sizes = [{"listed": n, **with_list(f, top(n), c0)[0]} for n in (50, 100, 200, 400, 600)]; out["by_size"] = sizes
    rank = lambda v: v.argsort(1).argsort(1) < LISTED
    how = [("よく出る200個", m)] + [(n, with_list(f, on, c0)[0]) for n, on in (("好みがいちばん割れる200個", rank(f["share"][..., 0])), ("でたらめに選んだ200個", rank(np.random.default_rng([NO, 0]).random((DOCS, TERMS)))), ("出にくい200個（801〜1,000番目）", np.broadcast_to(np.arange(TERMS) >= TERMS - LISTED, (DOCS, TERMS))))]; out["by_choice"] = dict(how)
    out["remake"] = [{"seed": s, **with_list(make_field(s), top())[0]} for s in REMAKE]; out["remake_range"] = span([{k: v for k, v in r.items() if k != "seed"} for r in out["remake"]])
    cases = [("主な置き方", m)] + [(n, with_list(make_field(**kw), top())[0]) for n, kw in VARIANTS]; out["cases"] = dict(cases)
    flat = lambda d: {f"{k}{t}": d[k][i] for k in ("waver_cut", "fix_cut") for i, t in enumerate(("", "_low", "_high"))} | {"waver_terms": d["waver_terms"][0], "to_fix": d["to_fix"][0], "cover": d["cover"][0]}
    wcsv(RES / "cases.csv", [{"case": n, **flat(d)} for n, d in cases]); wcsv(DATA / "by_size.csv", [{"listed": d["listed"], **flat(d)} for d in sizes]); wcsv(DATA / "by_choice.csv", [{"choice": n, **flat(d)} for n, d in how])
    wcsv(DATA / "per_document.csv", [{"document": i + 1, "waver_none": int(g0[i].sum()), "waver_list": int(wavering(c)[i].sum()), "to_fix_none": int(x0[i].sum()), "to_fix_list": int(to_fix(c)[i].sum())} for i in range(DOCS)]); write(out)

    # ---- 図1：配る前と配ったあと ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8)); fig.subplots_adjust(wspace=.3, bottom=.14)
    for ax, k, cu, t, y, hi in ((axs[0], "waver_terms", "waver_cut", "2つ以上の言い方が出た用語", "用語の数（1文書の平均、個）", 640), (axs[1], "to_fix", "fix_cut", "いちばん多い言い方でない所", "所の数（1文書の平均、か所）", 4700)):
        for i, (d, col) in enumerate(((out["none"], BLUE), (m, ORANGE))):
            v = d[k]; ax.bar(i, v[0], .58, color=col, label=("一覧なし", "200個の一覧あり")[i]); whisker(ax, i, v); ax.text(i, v[2] + hi * .015, lab(v[0]), ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["一覧なし", "よく出る200個の\n一覧を先に配る"]); ax.set_ylim(0, hi); ax.set_ylabel(y); ax.set_title(f"{t}：{lab(m[cu][0])}%減", fontsize=12); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    save(fig, f"a{NO}_before_after.png", SRC + "。黒い線は平均の幅", y=-.01)

    # ---- 図2：載せる語の数 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True); fig.subplots_adjust(wspace=.08, bottom=.15)
    for ax, k, t in ((axs[0], "waver_cut", "ゆれた用語の数の減り"), (axs[1], "fix_cut", "いちばん多い言い方でない所の減り")):
        for i, d in enumerate(sizes):
            v = d[k]; ax.bar(i, v[0], .62, color=ORANGE, label="一覧なしからの減り" if i == 0 else None); whisker(ax, i, v, label="平均の幅" if i == 0 else None); ax.text(i, v[2] + 1.3, f"{lab(v[0])}%", ha="center", fontsize=10)
        ax.set_xticks(range(5)); ax.set_xticklabels([str(d["listed"]) for d in sizes]); ax.set_xlabel("一覧に載せる語の数（よく出る順）"); ax.set_ylim(0, 112); ax.set_title(t, fontsize=12)
    axs[0].legend(frameon=False, loc="upper left"); axs[0].set_ylabel("減った割合（%）"); save(fig, f"a{NO}_by_size.png", SRC, y=-.01)

    # ---- 図3：どの200個を載せるか ----
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True); fig.subplots_adjust(wspace=.06, bottom=.2); z = how + [("よく出る200個\n（出やすさに偏りのない場）", dict(cases)["出やすさの偏りなし"])]
    for ax, k, t in ((axs[0], "waver_cut", "ゆれた用語の数の減り（%）"), (axs[1], "fix_cut", "いちばん多い言い方でない所の減り（%）")):
        for i, (n, d) in enumerate(z):
            v = d[k]; ax.barh(i, v[0], .6, color=(ORANGE, GRAY, BROWN, BROWN, BROWN)[i]); ax.plot(v[1:], [i, i], color=INK, lw=1.4); ax.text(v[2] + 1.5, i, f"{lab(v[0])}%", va="center")
        ax.set_xlim(0, 100); ax.set_xlabel(t); ax.set_yticks(range(len(z))); ax.set_yticklabels([n for n, _ in z], fontsize=9.5); ax.set_ylim(len(z) - .5, -.5)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=a, label=b) for a, b in ((ORANGE, "主な置き方"), (GRAY, "選び方を変えた確かめ"), (BROWN, "ほとんど違わない例・逆の例"))], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), fontsize=9.5); save(fig, f"a{NO}_by_choice.png", SRC + "。黒い線は平均の幅", y=.05)


if __name__ == "__main__":
    main()
