"""3004 2本を見比べて写した写しが1本まざると、枝分かれを全部正しく見込める割合は何ポイント下がるか（写しの系統）

残った8本のうち写し4〜20 から、でたらめに1本を選ぶ。その写しは、2本目の手本からも語を取る（主な場は語ごとに半々）。
正しい枝分かれは1本目の手本の木。2本目の手本の木に合っても正しいと数えた値も出す。
「どれが間違いか見分けられる」と置いた値と、見分けられず8本の多数決の文と比べた値を、必ず組で出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_copies, kept, vote, wrong, first_branch, true_groups, guess_groups, all_right, field_check, rounded, mean_band,
                    boot_band, round_half_up, FIELD_EXPECTED, FIELD_SEED, FIRST, WORDS, P_ERR, KEEP, MIN_SAME, RES, DATA, save, RED, PURPLE, GRAY, INK)

REMAKE = (299701, 299702, 299703, 299704, 299705)      # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空の写しの系統（乱数の種 2997・3004）"


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "low": lo, "high": hi}


def bband(fn, *c):
    m, lo, hi = boot_band(fn, *c)
    return {"mean": m, "low": lo, "high": hi}


def write_csv(path, rows):
    """入れ子（mean・low・high）は 列名・列名_low・列名_high に開いて書く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, dict):
                o[k], o[k + "_low"], o[k + "_high"] = v["mean"], v["low"], v["high"]
            else:
                o[k] = v
        flat.append({k: round_half_up(v, 6) if isinstance(v, float) else v for k, v in o.items()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(flat[0]), lineterminator="\n"); w.writeheader(); w.writerows(flat)


def bars(ax, x, vals, color, width, label=None, hatch=None, nd=1, unit="%", fs=9, clip=100):
    """棒と幅（細い線）と値"""
    m = np.array([v["mean"] for v in vals]); lo = np.array([max(v["low"], 0) for v in vals])
    hi = np.array([v["high"] if clip is None else min(v["high"], clip) for v in vals])
    ax.bar(x, m, width, color=color, label=label, hatch=hatch, edgecolor="white" if hatch else color, linewidth=0.6)
    ax.errorbar(x, m, yerr=[np.maximum(m - lo, 0), np.maximum(hi - m, 0)], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for a, b, h in zip(np.atleast_1d(x), m, hi):
        ax.annotate(f"{round_half_up(b, nd):.{nd}f}{unit}", (a, max(b, h)), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=fs)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, no):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def mixed(seed=FIELD_SEED, share=.5, last=False, **kw):
    """共通の場と、残った写しの1本を「2本の手本を見比べて写した写し」に替えた場。乱数は [3004, 4, 場の種]"""
    F = make_field(seed, **kw); g = np.random.default_rng([3004, 4, seed]); R = len(F["par"]); r = np.arange(R); W = F["order"][:, :KEEP]
    pick = np.where(W >= max(FIRST, kw.get("first", FIRST)), g.random(W.shape), -1.0)      # もとの文から直に写したものは選ばない
    if last:
        pick = W.astype(float)
    c = W[r, pick.argmax(1)]; a = F["par"][r, c]
    s = np.minimum((g.random(R) * (c - 1)).astype(np.int64), c - 2); s = s + (s >= a)       # 1本目の手本でない、前の写し
    G = dict(F); G["text"] = write_copies(F["par"], seed, kw.get("p", P_ERR), mix=(c, s, g.random((R, WORDS)) < share)); G["c"], G["s"] = c, s
    return F, G


def right(F, truth, words=WORDS, need=MIN_SAME, known=True):
    X = kept(F); ref = None if known else vote(X, F["tie"])[:, :words]
    return 100 * all_right(truth, guess_groups(X[:, :, :words], F["alt"], need, ref))


def trees(F, G):
    """1本目の手本の木と、2本目の手本の木の、本当の枝分かれ"""
    W = F["order"][:, :KEEP]; P = F["par"].copy(); P[np.arange(len(P)), G["c"]] = G["s"]
    return true_groups(F["par"], W), true_groups(P, W)


def runs_of(F, G, words=WORDS, need=MIN_SAME, known=True):
    T, T2 = trees(F, G); a = right(F, T, words, need, known); c = right(G, T, words, need, known)
    return a, c, np.maximum(c, right(G, T2, words, need, known))


def row(F, G, words=WORDS, need=MIN_SAME, q=slice(None)):
    o = {}
    for nm, known in (("", True), ("unknown_", False)):
        a, c, e = (v[q] for v in runs_of(F, G, words, need, known))
        o.update({nm + "none": band(a), nm + "mixed": band(c), nm + "change": band(c - a), nm + "either": band(e), nm + "either_change": band(e - a)})
    return o


def main():
    out = {"field_check": checked()}
    F, G = mixed(); T, T2 = trees(F, G); out["main"] = row(F, G)
    H, H0 = guess_groups(kept(G)), guess_groups(kept(F)); cnt = lambda a, b: band([len(x - y) for x, y in zip(a, b)])
    out["groups"] = {"none_missed": cnt(T, H0), "none_extra": cnt(H0, T), "mixed_missed": cnt(T, H), "mixed_extra": cnt(H, T)}
    v, w = wrong(vote(kept(F), F["tie"])), wrong(vote(kept(G), G["tie"]))
    out["vote_wrong"] = {"none": band(v), "mixed": band(w), "change": band(w - v)}
    b = first_branch(F["par"]); r = np.arange(len(b)); same = b[r, F["par"][r, G["c"]]] == b[r, G["s"]]
    br = [{"name": n, "runs": int(q.sum()), **row(F, G, q=q)} for n, q in (("同じ枝", same), ("別の枝", ~same))]; out["by_branch"] = br
    a, c, e = runs_of(F, G); ua, uc, ue = runs_of(F, G, known=False)
    with open(DATA / "right_per_run.csv", "w", encoding="utf-8") as f:
        f.write("run,mixed_copy,first_model,second_model,same_branch,right_none,right_mixed,right_either,unknown_none,unknown_mixed,unknown_either\n")
        for i in r:
            f.write(",".join(str(int(z)) for z in (i + 1, G["c"][i] + 1, F["par"][i, G["c"][i]] + 1, G["s"][i] + 1, same[i], *(k[i] > 0 for k in (a, c, e, ua, uc, ue)))) + "\n")
    A, B, C = (F0[r, k] for F0, k in ((G["text"], F["par"][r, G["c"]]), (G["text"], G["s"]), (G["text"], G["c"]))); q = A != B
    out["model_fit"] = {"words": int(q.sum()), "first_pct": float(100 * (C == A)[q].mean()), "second_pct": float(100 * (C == B)[q].mean())}     # 2本の手本の語がちがう所で、どちらに合うか
    sh = [{"share": s, **row(*mixed(share=s))} for s in (.1, .2, .3)] + [{"share": .5, **out["main"]}]; out["by_share"] = sh
    ln = [{"words": n, **row(F, G, n)} for n in (200, 400)] + [{"words": 1000, **out["main"]}]; out["by_words"] = ln
    for z in ln:                                                    # まざらないときの当たりのうち、何%が残るか
        a1, c1, _ = runs_of(F, G, z["words"]); z["remains"] = bband(lambda x, y: 100 * x / y, c1, a1)
    var = [{"name": "主な場", **out["main"]}] + [{"name": f"要る同じ間違い{n}語", **row(F, G, need=n)} for n in (1, 3, 5)]
    var.append({"name": "番号のいちばん大きい写しを替える", **row(*mixed(last=True))})
    for nm, k in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写したもの5本", {"first": 5}), ("直前の3本からだけ写す木", {"recent": 3})):
        var.append({"name": nm, **row(*mixed(**k))})
    out["variants"] = var
    rem = [{"seed": sd, **row(*mixed(sd))} for sd in REMAKE]; out["remade_fields"] = rem
    dump(out, 3004)
    for n, x in (("by_branch", br), ("by_share", sh), ("by_words", ln), ("variants", var), ("remade_fields", rem)):
        write_csv(RES / f"{n}.csv", x)
    M = out["main"]

    # 図1：見分けられる・見分けられない
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True)
    for ax, p, t in ((axes[0], "", "どれが間違いか見分けられると置く"), (axes[1], "unknown_", "見分けられず、8本の多数決の文と比べる")):
        bars(ax, [0], [M[p + "none"]], RED, .6); bars(ax, [1], [M[p + "mixed"]], PURPLE, .6, hatch="//"); bars(ax, [2], [M[p + "either"]], PURPLE, .6, hatch="..")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["まざらない", "1本まざる\n（1本目の手本の\n木だけを正しいとする）", "1本まざる\n（どちらの手本の\n木でもよいとする）"], fontsize=9); ax.set_title(t, fontsize=11.5)
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("枝分かれを全部正しく見込めた割合（%）")
    fig.suptitle("2本を見比べて写した写しが1本まざったときの、枝分かれの当たり（1,000語）", y=1.0)
    save(fig, "a3004_mixed_one.png", SRC + "。1,000回。細い線は平均の幅", y=-0.05)

    # 図2：2本目の手本から取る割合
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); x = [10, 20, 30, 50]
    ax.errorbar([0], [M["none"]["mean"]], yerr=[[M["none"]["mean"] - M["none"]["low"]], [M["none"]["high"] - M["none"]["mean"]]], fmt="s", ms=8, color=RED, ecolor=INK, capsize=3, label="まざらない")
    for k, ls, mk, lb in (("mixed", "-", "o", "1本まざる（1本目の手本の木だけを正しいとする）"), ("either", "--", "^", "1本まざる（どちらの手本の木でもよいとする）")):
        m = np.array([s[k]["mean"] for s in sh]); lo = np.array([s[k]["low"] for s in sh]); hi = np.array([s[k]["high"] for s in sh])
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=PURPLE, ls=ls, marker=mk, ecolor=INK, elinewidth=.9, capsize=3, label=lb)
        for p, q in zip(x, m):
            ax.annotate(f"{round_half_up(q, 1):.1f}", (p, q), xytext=(18, 8) if k == "either" else (-18, -14), textcoords="offset points", ha="center", fontsize=9)
    ax.annotate(f"{round_half_up(M['none']['mean'], 1):.1f}", (0, M["none"]["mean"]), xytext=(17, 2), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks([0] + x); ax.set_ylim(0, 105); ax.set_xlim(-3, 55); ax.set_xlabel("2本目の手本から取る語の割合（%）"); ax.set_ylabel("枝分かれを全部正しく見込めた割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("1割を2本目から取るだけでも、当たりは下がる")
    save(fig, "a3004_by_share.png", SRC + "。1,000語・1,000回。細い線は平均の幅。間違いは見分けられると置いた値")

    # 図3：語の数、手本の枝
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    for ax, R, lab, t in ((axes[0], ln, ["200語", "400語", "1,000語"], "残った語の数"), (axes[1], br, [f"{z['name']}（{z['runs']}回）" for z in br], "2本の手本がいる枝（1,000語）")):
        z = np.arange(len(R)); bars(ax, z - .19, [k["none"] for k in R], RED, .36, "まざらない", fs=8.5); bars(ax, z + .19, [k["mixed"] for k in R], PURPLE, .36, "1本まざる", hatch="//", fs=8.5)
        ax.set_xticks(z); ax.set_xticklabels(lab); ax.set_title(t, fontsize=11.5)
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("枝分かれを全部正しく見込めた割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("下がる前の割合が低いと、下がるポイントも小さく見える", y=1.0)
    save(fig, "a3004_by_words_and_branch.png", SRC + "。1,000回。細い線は平均の幅。1本目の手本の木だけを正しいとし、間違いは見分けられると置いた値")


if __name__ == "__main__":
    main()
