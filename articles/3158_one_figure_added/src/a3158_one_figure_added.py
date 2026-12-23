"""3158 途中に図を1枚足すと、それより後ろの図の何%がページを移り、文を先に流す決まりと止める決まりのどちらが多いのか（図の送り）

文書ごとに101〜300行目のどこかへ図を1枚足して流し直し、説明の行が足した行より後ろの図のうち、ページの番号が変わった割合を数える。
足す高さ・場所・図の枚数・置き方を変えた場合も数える。足す1枚の乱数は共通の場のもので、場面だけの乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, extra_figure, in_order, flow, mean_band, ratio_band, gap_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。"
REMAKE = (315301, 315302, 315303, 315304, 315305)      # 場を作り直すときの種
SETTINGS = (("1ページ30行", {}, {"page": 30}), ("1ページ50行", {}, {"page": 50}), ("文章300行", {"lines": 300}, {"lines": 300}), ("文章1,200行", {"lines": 1200}, {"lines": 1200}),
            ("高さ4〜12行", {"low": 4, "high": 12}, {}), ("高さ14〜26行", {"low": 14, "high": 26}, {}), ("高さ全部14行", {"low": 14, "high": 14}, {}), ("ちょうどは入れない", {}, {"exact": False}))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def times(t, k=100.0):
    """［値, 下, 上］を k 倍する（割合を%にするとき100）"""
    return [k * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def remake_range(main, rows, keys):
    """作り直し5通りの範囲と、主な値がその中に入るか"""
    out = {}
    for k in keys:
        v = [r[k] for r in rows]; out[k] = {"main": main[k], "min": min(v), "max": max(v), "inside": bool(min(v) <= main[k] <= max(v))}
    return out


def err(rows, key):
    """点や棒に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def even_say(n, seed=FIELD_SEED):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]
    return 1 + np.floor((np.arange(n) + u) * LINES / n).astype(np.int64)


RULES = (("go", False), ("stop", True))


def added(stop, n=FIGS, seed=FIELD_SEED, first=101, last=300, high=None, even=False, fk={}, pk={}):
    """1枚足す前とあとで流し、後ろの図か［文書×枚］、ページの動き［文書×枚］、足す高さ、ページの数の増えを返す"""
    S, H = make_field(seed, **fk); S = even_say(n, seed) if even else S; x, y = extra_figure(seed, first=first, last=last); y = y if high is None else np.full_like(y, high)
    s, h = in_order(S, H, n); F = flow(s, h, stop, **pk)
    s2 = np.concatenate([S[:, :n], x[:, None]], 1); h2 = np.concatenate([H[:, :n], y[:, None]], 1); o = np.argsort(s2, 1, kind="stable")
    G = flow(np.take_along_axis(s2, o, 1), np.take_along_axis(h2, o, 1), stop, **pk); moved = G["fig_page"][o != n].reshape(s.shape) - F["fig_page"]
    return s > x[:, None], moved, y, G["pages"] - F["pages"]


def count(b, d): return ((d != 0) & b).sum(1), b.sum(1)


def pair(**kw):
    """2つの決まりの移る割合と、その差（止める−先に流す）"""
    q = {}
    for nm, st in RULES: b, d, y, _ = added(st, **kw); q[nm] = count(b, d)
    return {**flat("go_pct", times(ratio_band(*q["go"]))), **flat("stop_pct", times(ratio_band(*q["stop"]))), **flat("gap", times(gap_band(*q["stop"], *q["go"]))), "formula_pct": float(100 * y.mean() / kw.get("pk", {}).get("page", PAGE))}


def main():
    out = {"field_check": check_field()}; m = pair(); out["main"] = m; spread, order, data = [], [], {}; share = {}
    for nm, st in RULES:
        b, d, y, more = added(st); a, c = count(b, d); z = c > 0; p = a[z] / c[z]; share[nm] = p; k = np.cumsum(b, 1) * b; data[nm] = a; data["behind"] = c; data["high"] = y
        out[nm] = {"figs_behind": float(c.mean()), "docs_with_no_fig_behind": int((~z).sum()), "moved_figs_before": int(((d != 0) & ~b).sum()), "one_page_later_pct": float(100 * ((d == 1) & b).sum() / b.sum()),
                   "two_or_more_later": int(((d >= 2) & b).sum()), "moved_earlier": int(((d < 0) & b).sum()), "none_moved_docs_pct": times(mean_band(p == 0)), "all_moved_docs_pct": times(mean_band(p == 1)), "more_pages": mean_band(more)}
        cut = [("0%", p == 0)] + [(t, (p > lo) & ((p <= hi) if hi < 1 else (p < 1))) for t, lo, hi in (("0より多く\n20%まで", 0, .2), ("20〜40%", .2, .4), ("40〜60%", .4, .6), ("60〜80%", .6, .8), ("80%より多く\n100%未満", .8, 1))] + [("100%", p == 1)]
        spread += [{"rule": nm, "share": t.replace("\n", ""), "docs_pct": float(100 * w.mean())} for t, w in cut]; labels = [t for t, _ in cut]
        order += [{"rule": nm, "nth": i, **flat("pct", times(mean_band(((d != 0) & (k == i)).sum(1)[(k == i).any(1)]))), "docs": int((k == i).any(1).sum())} for i in range(1, 13)]
    p, q = share["stop"], share["go"]; out["docs_stop_more_same_fewer_pct"] = [float(100 * x.mean()) for x in (p > q, p == q, p < q)]
    # ---- 足す高さ・置き方 ----
    height = [{"added_lines": x, **pair(high=x)} for x in range(8, 21, 2)]
    rob = [{"setting": "主な場", **m}, {"setting": "10枚", **pair(n=10)}, {"setting": "30枚", **pair(n=30)}, {"setting": "1区間に1枚ずつ", **pair(even=True)}, {"setting": "30枚を1区間に1枚ずつ", **pair(n=30, even=True)}, {"setting": "1〜100行目に足す", **pair(first=1, last=100)}, {"setting": "301〜500行目に足す", **pair(first=301, last=500)}]
    for nm, fk, pk in SETTINGS:
        if "lines" not in pk: rob.append({"setting": nm, **pair(fk=fk, pk=pk)})
    small = [{"added_lines": x, **pair(high=x)} for x in (1, 2, 4, 6)]
    remake = []
    for k in REMAKE:
        r = {"seed": k, **pair(seed=k)}
        for nm, st in RULES: b, d, _, _ = added(st, seed=k); a, c = count(b, d); z = c > 0; r[nm + "_none_docs_pct"] = float(100 * (a[z] == 0).mean()); r[nm + "_all_docs_pct"] = float(100 * (a[z] == c[z]).mean())
        remake.append(r)
    ref = {**m, **{nm + "_none_docs_pct": out[nm]["none_moved_docs_pct"][0] for nm, _ in RULES}, **{nm + "_all_docs_pct": out[nm]["all_moved_docs_pct"][0] for nm, _ in RULES}}
    out.update(spread=spread, by_order=order, by_added_height=height, by_added_height_small=small, robust=rob, remake=remake,
               remake_range=remake_range(ref, remake, ("go_pct", "stop_pct", "gap", "go_none_docs_pct", "stop_none_docs_pct", "go_all_docs_pct", "stop_all_docs_pct")))
    with open(RES / "a3158_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_added_height.csv", small + height); write_csv(RES / "by_order.csv", order); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "documents_moved.csv", [{"document": i + 1, "added_lines": int(data["high"][i]), "figs_behind": int(data["behind"][i]), "moved_go": int(data["go"][i]), "moved_stop": int(data["stop"][i])} for i in range(DOCS)])

    # ---- 図1：移る割合と、文書ごとの分かれ方 ----
    name = {"go": "文を先に流す", "stop": "文を止める"}; col = {"go": BLUE, "stop": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={"width_ratios": [1, 2.7]}); ax = axes[0]
    for i, (nm, _) in enumerate(RULES): ax.bar(i, m[nm + "_pct"], width=.56, color=col[nm], yerr=err([m], nm + "_pct"), ecolor=INK); ax.text(i, m[nm + "_pct_hi"] + .8, show(m[nm + "_pct"]) + "%", ha="center")
    ax.axhline(m["formula_pct"], color=GRAY, lw=1.6, ls="--"); ax.text(.5, 46.5, "破線：足した高さ÷40＝" + show(m["formula_pct"]) + "%", ha="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels([name["go"], name["stop"]]); ax.set_xlim(-.5, 1.5); ax.set_ylim(0, 50); ax.set_ylabel("ページを移った、後ろの図の割合（%）"); ax.set_title("全部の文書を合わせた割合", fontsize=11.5); ax = axes[1]
    for j, (nm, _) in enumerate(RULES):
        v = [r["docs_pct"] for r in spread if r["rule"] == nm]; ax.bar(np.arange(7) + (j - .5) * .4, v, width=.38, color=col[nm], label=name[nm])
        for i, w in enumerate(v): ax.text(i + (j - .5) * .4, w + .9, show(w, 1 if w >= .1 else 2), ha="center", fontsize=9)
    ax.set_xticks(range(7)); ax.set_xticklabels(labels, fontsize=9); ax.set_ylim(0, 74); ax.set_xlabel("1本の文書の中で、後ろの図のうち移った割合"); ax.set_ylabel("文書の割合（%）"); ax.legend(frameon=False); ax.set_title("文書ごとの分かれ方", fontsize=11.5)
    fig.suptitle("平均の差は7ポイントほどでも、文書ごとの動き方は大きく違う", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, "a3158_moved_share.png", SRC + "20枚の図の文書20,000本の101〜300行目に、高さ8〜20行の図を1枚足す。左の細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：足す高さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); al = small + height; t = [r["added_lines"] for r in al]
    for nm, mk in (("go", "o"), ("stop", "s")):
        ax.errorbar(t, [r[nm + "_pct"] for r in al], yerr=err(al, nm + "_pct"), color=col[nm], marker=mk, ms=6, lw=2, ecolor=INK, elinewidth=1, label=name[nm])
    ax.plot(t, [r["formula_pct"] for r in al], color=GRAY, ls="--", lw=1.6, label="式の目安（足した高さ÷40）", zorder=5)
    for r in al:
        if r["added_lines"] >= 8: ax.text(r["added_lines"], r["stop_pct_hi"] + 1.6, show(r["stop_pct"]), ha="center", fontsize=9); ax.text(r["added_lines"], r["go_pct_lo"] - 4.4, show(r["go_pct"]), ha="center", fontsize=9)
    ax.axvspan(0, 7, color=GRAY, alpha=.12, lw=0); ax.text(3.6, 57, "場の図の高さ（8〜20行）\nより低い図を足す", ha="center", fontsize=9)
    ax.set_xlim(0, 21); ax.set_ylim(0, 72); ax.set_xticks(t); ax.set_xlabel("足した図の高さ（行）"); ax.set_ylabel("ページを移った、後ろの図の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0, .74)); ax.set_title("高い図を足すほど、2つの決まりの差が開く", fontsize=12.5)
    save(fig, "a3158_added_height.png", SRC + "20枚の図の文書20,000本の101〜300行目に1枚足す。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図3：足した所から何枚目か ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for nm, mk in (("go", "o"), ("stop", "s")):
        w = [r for r in order if r["rule"] == nm]; ax.errorbar([r["nth"] for r in w], [r["pct"] for r in w], yerr=err(w, "pct"), color=col[nm], marker=mk, lw=2, ecolor=INK, elinewidth=1, label=name[nm])
    ax.axhline(m["formula_pct"], color=GRAY, ls="--", lw=1.6, label="式の目安（足した高さ÷40）"); ax.set_ylim(0, 56); ax.set_xticks(range(1, 13)); ax.set_xlabel("足した図から数えて何枚目の図か"); ax.set_ylabel("ページを移った割合（%）")
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="lower center"); ax.set_title("12枚先まで見ても、移る割合は小さくなっていかない", fontsize=12.5)
    save(fig, "a3158_by_order.png", SRC + "20枚の図の文書20,000本の101〜300行目に1枚足す。その枚目の図がある文書だけで割った。細い線は値の幅（±1.96×標準誤差）")


if __name__ == "__main__":
    main()
