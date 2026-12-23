"""3530 直前の章の言い方にだけ合わせて書くと、ゆれる用語の割合と、いちばん多い言い方でない所の割合は、それぞれ何割減るのか？（用語のゆれ）

共通の場（場の種3525）の200通りの文書を使う。1つ前の章にその用語が出ていれば、その章の言い方で書く。
出ていなければ自分の好きな言い方で書く。2つ前より前の章は見ない。何も見ない書き方からの減り方を数える。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, written, count_forms, wavering, to_fix, waver_pct, fix_pct, common_form, mean_band, ratio_band,
                    round_half_up, field_check, rounded, FIELD_EXPECTED, DOCS, TERMS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SCENE = 3530
SRC = "出典：作成者が置いた架空の用語と文書（乱数の種 3525）"


def pct(b):
    """割合の三つ組（値・幅の下・幅の上）を % にする"""
    return tuple(100 * i for i in b)


def cut(a, b):
    """b に対して a が何%減ったか（平均どうしの割り算。値・幅の下・幅の上）"""
    r = ratio_band(a, b)
    return 100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])


def spread(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def table(d):
    """条件ごとの三つ組を、csv の行にする"""
    out = []
    for name, v in d.items():
        r = {"condition": name}
        for k, b in v.items():
            r[k], r[k + "_low"], r[k + "_high"] = (float(i) for i in b)
        out.append(r)
    return out


def naive(uses, form_of):
    """1つの文書を、1か所ずつ順に書いて数える素朴な作り。form_of(用語, 章, 何回目) が言い方を返す"""
    wav = fix = 0
    for t in range(uses.shape[0]):
        seen = {}
        for c in range(uses.shape[1]):
            for j in range(int(uses[t, c])):
                k = int(form_of(t, c, j)); seen[k] = seen.get(k, 0) + 1
        wav += len(seen) >= 2; fix += sum(seen.values()) - max(seen.values(), default=0)
    return [int(wav), int(fix)]


def bars(ax, x, vals, colors, fmt, unit):
    """棒と幅の線と数字。vals は三つ組か1つの値"""
    v = [b[0] if isinstance(b, (tuple, list)) else b for b in vals]; top = max(v) or 1
    ax.bar(x, v, color=colors, width=0.6)
    for xi, b, vv in zip(x, vals, v):
        hi = vv
        if isinstance(b, (tuple, list)):
            ax.plot([xi, xi], [b[1], b[2]], color=INK, lw=1.2); hi = b[2]
        ax.text(xi, hi + top * 0.025, fmt.format(round_half_up(vv, 1) if ".1f" in fmt else round_half_up(vv, 2)) + unit, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x); ax.set_ylim(0, top * 1.18)


REMAKE = [352501, 352502, 352503, 352504, 352505]
VARIANTS = {   # 置き方を1つだけ変えた7通り
    "出やすさの偏りなし": dict(skew=0.0), "出やすさの偏りを弱く（−0.7乗）": dict(skew=0.7),
    "好まれる割合を全部50%": dict(low=.5, high=.5), "好まれる割合を80〜95%": dict(low=.8, high=.95),
    "1人が同じ用語を平均1回": dict(per=250), "1人が同じ用語を平均10回": dict(per=2500), "書き手の癖が3割の用語にある": dict(habit=.3)}


def follow(uses, own, back=1, rate=1.0, seed=SCENE):
    """back 章前までに出た用語は、いちばん近い章の言い方に合わせる（rate は、章ごとに合わせる用語の割合）"""
    form = own.copy(); rng = np.random.default_rng([seed, 0])
    for c in range(1, uses.shape[2]):
        done = np.zeros(uses.shape[:2], bool); go = rng.random(uses.shape[:2]) < rate
        for b in range(1, min(back, c) + 1):
            m = (uses[:, :, c - b] > 0) & ~done & go
            form[:, :, c] = np.where(m, form[:, :, c - b], form[:, :, c]); done |= m
    return form


def compare(c, c0):
    return {"waver_cut": cut(wavering(c).sum(1), wavering(c0).sum(1)), "fix_cut": cut(to_fix(c).sum(1), to_fix(c0).sum(1)),
            "base_waver": mean_band(waver_pct(c0)), "waver": mean_band(waver_pct(c)), "base_fix": mean_band(fix_pct(c0)), "fix": mean_band(fix_pct(c))}


def run(field, writers=5, own=None, **k):
    u = field["uses"]; own = written(field, writers) if own is None else own
    return compare(count_forms(u, follow(u, own, **k)), count_forms(u, own))


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f = make_field(); u, own = f["uses"], written(f); form = follow(u, own); c0, c = count_forms(u, own), count_forms(u, form)
    g0, g = wavering(c0), wavering(c); x0, x = to_fix(c0), to_fix(c); m = compare(c, c0)
    k0, k = common_form(u, own), common_form(u, form); used = u.sum(-1) > 0
    odd = lambda q, w: float(100 * (~w & used & (q[..., 0] == 0)).sum() / (~w & used).sum())
    m.update({"base_waver_terms": float(g0.sum(1).mean()), "waver_terms": float(g.sum(1).mean()),
              "base_fix_n": float(x0.sum(1).mean()), "fix_n": float(x.sum(1).mean()),
              "top200_share_of_base_fix_pct": float(100 * x0[:, :200].sum() / x0.sum()), "rest800_share_of_base_waver_pct": float(100 * g0[:, 200:].sum() / g0.sum()),
              "common_is_not_liked_pct": [float(100 * (k0 > 0).mean()), float(100 * (k > 0).mean())],
              "common_is_not_liked_diff": mean_band(100 * ((k > 0).mean(1) - (k0 > 0).mean(1))),
              "united_on_not_liked_pct": [odd(c0, g0), odd(c, g)],
              "docs_waver_not_down": int((g.sum(1) >= g0.sum(1)).sum()), "docs_fix_not_down": int((x.sum(1) >= x0.sum(1)).sum()),
              "docs_fix_cut_smaller_than_waver_cut": int((x.sum(1) / x0.sum(1) >= g.sum(1) / g0.sum(1)).sum()),
              "newly_wavering_terms": float((g & ~g0).sum(1).mean()), "no_longer_wavering_terms": float((g0 & ~g).sum(1).mean())})
    out["main"] = m
    # 用語の出やすさで分ける
    part = {}
    for a, b in ((0, 200), (200, 1000), (0, 50), (50, 200), (200, 400), (400, 600), (600, 800), (800, 1000)):
        s = slice(a, b); hit = (u[:, s, :-1] > 0) & (u[:, s, 1:] > 0)
        part[f"{a + 1}〜{b}番目"] = {
            "base_waver": mean_band(100 * g0[:, s].mean(1)), "waver": mean_band(100 * g[:, s].mean(1)), "waver_cut": cut(g[:, s].sum(1), g0[:, s].sum(1)),
            "base_fix": pct(ratio_band(x0[:, s].sum(1), c0[:, s].sum((1, 2)))), "fix": pct(ratio_band(x[:, s].sum(1), c[:, s].sum((1, 2)))),
            "fix_cut": cut(x[:, s].sum(1), x0[:, s].sum(1)),
            "seen_in_previous_chapter": pct(ratio_band(hit.sum((1, 2)), (u[:, s, 1:] > 0).sum((1, 2))))}
    out["by_rank"] = part
    # さかのぼる章・合わせる割合・人数・受け持ち方
    blk = f["fav"][:, :, np.arange(20) // 4]
    out["conditions"] = {"直前の1章（主）": run(f), "直前の2章": run(f, back=2), "直前の3章": run(f, back=3), "直前の5章": run(f, back=5), "前の章を全部": run(f, back=19),
                         "用語の半分でだけ合わせる": run(f, rate=.5), "書き手2人": run(f, 2), "書き手10人": run(f, 10), "1人が4章続けて書く": run(f, own=blk)}
    rows = [run(make_field(s)) for s in REMAKE]
    out["remake"] = {"rows": rows, "range": spread(rows)}
    out["variants"] = {n: run(make_field(**kw)) for n, kw in VARIANTS.items()}
    # 1つ目の文書を1か所ずつ書いて数える（前の章に出た言い方を覚えて書く）
    last = {}
    def write(t, ch, j):
        if j == 0: last[t] = (ch, last[t][1] if t in last and last[t][0] == ch - 1 else int(f["fav"][0, t, ch % 5]))
        return last[t][1]
    out["naive_doc1"] = {"naive": naive(u[0], write), "main": [int(g[0].sum()), int(x[0].sum())]}
    with open(RES / "a3530_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "by_rank.csv", table(part))
    wcsv(RES / "settings.csv", table({**out["conditions"], **{f"作り直し{i + 1}": r for i, r in enumerate(rows)}, **out["variants"]}))
    wcsv(DATA / "by_document.csv", [{"document": i + 1, "waver_terms_own": int(g0[i].sum()), "waver_terms_follow": int(g[i].sum()),
                                     "to_fix_own": int(x0[i].sum()), "to_fix_follow": int(x[i].sum()), "uses": int(u[i].sum())} for i in range(DOCS)])

    hs = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([], [], color=INK, lw=1.2)]
    names = ["前の章を見ない", "直前の章に合わせる", "95%の幅"]
    y1, y2 = "ゆれた用語の割合（用語の数のうち %）", "いちばん多い言い方でない所の割合\n（用語の延べ回数のうち %）"
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3))
    bars(ax[0], [0, 1], [m["base_waver"], m["waver"]], [BLUE, ORANGE], "{:.2f}", "%"); bars(ax[1], [0, 1], [m["base_fix"], m["fix"]], [BLUE, ORANGE], "{:.2f}", "%")
    for a, y, t in ((ax[0], y1, f"ゆれた用語は {round_half_up(m['waver_cut'][0], 1)}% 減"), (ax[1], y2, f"直す所は {round_half_up(m['fix_cut'][0], 1)}% 減")):
        a.set_xticklabels(["前の章を\n見ない", "直前の章に\n合わせる"]); a.set_ylabel(y, linespacing=1.6); a.set_title(t)
    ax[1].legend(hs, names, frameon=False, fontsize=9, loc="upper right"); fig.tight_layout()
    save(fig, "a3530_waver_and_fix.png", SRC + "。5人・20章、文書200通りの平均")

    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3)); top, rest = part["1〜200番目"], part["201〜1000番目"]
    for a, w, y, t in ((ax[0], "waver", y1, "ゆれた用語"), (ax[1], "fix", y2, "いちばん多い言い方でない所")):
        bars(a, [0, 1, 2.6, 3.6], [top["base_" + w], top[w], rest["base_" + w], rest[w]], [BLUE, ORANGE] * 2, "{:.2f}", "%")
        a.set_xticks([.5, 3.1]); a.set_xticklabels(["よく出る200個", "残りの800個"]); a.set_ylabel(y, linespacing=1.6); a.set_title(t); a.set_ylim(0, a.get_ylim()[1] * 1.13)
    ax[1].legend(hs, names, frameon=False, fontsize=9, loc="upper right"); fig.suptitle("よく出る用語ほど、直す所が大きく減る", y=1.0); fig.tight_layout()
    save(fig, "a3530_by_rank.png", SRC + "。文書200通りの平均")

    fig, ax = plt.subplots(figsize=(6.6, 4.3)); a, b = m["common_is_not_liked_pct"], m["united_on_not_liked_pct"]
    bars(ax, [0, 1, 2.6, 3.6], a + b, [BLUE, ORANGE] * 2, "{:.2f}", "%"); ax.set_xticks([.5, 3.1]); ax.set_ylim(0, 32)
    ax.set_xticklabels(["いちばん多い言い方が\nみんなの好みでない\n（用語1,000個のうち）", "みんなの好みでない\n言い方でそろった\n（ゆれずに出た用語のうち）"], fontsize=9.5)
    ax.set_ylabel("用語の割合（%）"); ax.legend(hs[:2], names[:2], frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("増えるもの：みんなの好みでない言い方が広がる用語")
    save(fig, "a3530_not_liked_form.png", SRC + "。文書200通りをまとめた割合", y=-0.05)

    order = [("直前の1章（主）", ORANGE)] + [(n, ORANGE) for n in ("直前の2章", "直前の3章", "直前の5章")] + [("用語の半分でだけ合わせる", BROWN), ("1人が4章続けて書く", BROWN), ("書き手2人", GRAY), ("書き手10人", GRAY)] + [(n, GRAY) for n in VARIANTS]
    allv = {**out["conditions"], **out["variants"]}; fig, ax = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True); yy = np.arange(len(order))[::-1]
    for a, w, t in ((ax[0], "waver_cut", "ゆれた用語が減る割合（%）"), (ax[1], "fix_cut", "いちばん多い言い方でない所が減る割合（%）")):
        for y, (n, col) in zip(yy, order):
            v = allv[n][w]; a.plot([v[1], v[2]], [y, y], color=INK, lw=1.2); a.plot(v[0], y, "o", color=col, ms=8)
            a.text(v[2] + 2, y, f"{round_half_up(v[0], 1)}%", va="center", fontsize=9)
        a.set_xlim(0, 110); a.set_xlabel(t); a.grid(axis="x", color="#e8e8e4", lw=.8); a.set_axisbelow(True)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([n for n, _ in order], fontsize=9.5)
    hs = [plt.Line2D([], [], marker="o", ls="", color=q, ms=8) for q in (ORANGE, BROWN, GRAY)] + [plt.Line2D([], [], color=INK, lw=1.2)]
    fig.legend(hs, ["直前の章に合わせる", "ゆれた用語の減りが小さい例", "人数・置き方を変えた確かめ", "95%の幅"], frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.55, 1.04))
    fig.tight_layout(); save(fig, "a3530_settings.png", SRC + "。文書200通りの平均どうしの割り算")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
