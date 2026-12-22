"""3002 間違いやすい語に間違いが集まると、つながりのない2本に偶然そろう間違いは何倍になるか（写しの系統）

つながりのない2本＝どちらも、もとの文から直に1回写したもの。直に写したものだけを20本作り、190組×1,000回で数える。
そのうえで、共通の場の木で枝分かれを全部正しく見込める割合と、多数決の間違いがどう動くかを数える。
"""
import csv
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_copies, kept, vote, wrong, true_groups, guess_groups, all_right, field_check, rounded, mean_band, boot_band,
                    round_half_up, FIELD_EXPECTED, FIELD_SEED, RUNS, WORDS, COPIES, P_ERR, ALT, KEEP, RES, DATA, save, RED, PURPLE, LIGHT, GRAY, INK)

REMAKE = (299701, 299702, 299703, 299704, 299705)      # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空の写しの系統（乱数の種 2997）"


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


def heavy_words(p=P_ERR, share=.1, part=.5):
    """先頭の share の語に、間違いの part を集める（間違いの平均の数は同じ）"""
    q = np.full(WORDS, p * (1 - part) / (1 - share)); q[:int(round(WORDS * share))] = p * part / share
    return q


def coincide(p, seed=FIELD_SEED, alt=ALT):
    """つながりのない2本に偶然そろう同じ間違いの語の数（1回ごとの、190組の平均）"""
    X = write_copies(np.full((RUNS, COPIES), -1), seed, p, WORDS, alt)
    n = np.stack([(X == k).sum(1) for k in range(1, alt + 1)])
    return (n * (n - 1) // 2).sum((0, 2)) / comb(COPIES, 2)


def pair_row(p=P_ERR, share=.1, part=.5, alt=ALT, seed=FIELD_SEED):
    a = coincide(p, seed, alt); b = coincide(heavy_words(p, share, part), seed, alt)
    return {"even": band(a), "even_formula": WORDS * p * p / alt, "gathered": band(b), "times": bband(lambda x, y: x / y, b, a),
            "times_formula": part ** 2 / share + (1 - part) ** 2 / (1 - share)}, a, b


def tree(p, seed=FIELD_SEED):
    """共通の場の木での、枝分かれ・見落とした組・ない組・多数決の間違い（1回ごと）"""
    F = make_field(seed, p=p); X = kept(F); T = true_groups(F["par"], F["order"][:, :KEEP]); V = vote(X, F["tie"]); o = {}
    for nm, ref in (("", None), ("unknown_", V)):
        G = guess_groups(X, ref=ref); o[nm + "right"] = 100 * all_right(T, G)
        o[nm + "missed"] = np.array([len(a - b) for a, b in zip(T, G)]); o[nm + "extra"] = np.array([len(b - a) for a, b in zip(T, G)])
    o["vote_wrong"] = wrong(V); return o


def tree_row(p=P_ERR, seed=FIELD_SEED, share=.1, part=.5):
    a, b = tree(p, seed), tree(heavy_words(p, share, part), seed); o = {}
    for k in a:
        o["even_" + k], o["gathered_" + k], o["change_" + k] = band(a[k]), band(b[k]), band(b[k] - a[k])
    bad = b["right"] == 0
    o["gathered_wrong_runs"] = int(bad.sum()); o["gathered_wrong_only_extra"] = int((bad & (b["missed"] == 0)).sum())
    return o, a, b


def main():
    out = {"field_check": checked()}
    m, a, b = pair_row(); out["main"] = m; rows = [{"name": "主な場", **m}]
    for nm, k in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("集まる語が全体の5%", {"share": .05}), ("集まる語が全体の20%", {"share": .2}),
                  ("集まる間違いが3割", {"part": .3}), ("集まる間違いが8割", {"part": .8}), ("別の語が1通り", {"alt": 1}), ("別の語が20通り", {"alt": 20})):
        rows.append({"name": nm, **pair_row(**k)[0]})
    out["pair_variants"] = rows
    t, ta, tb = tree_row(); out["tree"] = t; tv = [{"name": "主な場", **t}]
    for nm, k in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("集まる語が全体の5%", {"share": .05}), ("集まる間違いが8割", {"part": .8})):
        tv.append({"name": nm, **tree_row(**k)[0]})
    out["tree_variants"] = tv
    rem = []
    for sd in REMAKE:
        x = tree_row(seed=sd)[0]; y = pair_row(seed=sd)[0]
        rem.append({"seed": sd, "times": y["times"], **{k: x[k] for k in ("even_right", "gathered_right", "change_right", "change_vote_wrong")}})
    out["remade_fields"] = rem
    dump(out, 3002); write_csv(RES / "pair_variants.csv", rows); write_csv(RES / "tree_variants.csv", tv); write_csv(RES / "remade_fields.csv", rem)
    with open(DATA / "per_run.csv", "w", encoding="utf-8") as f:
        f.write("run,pair_even,pair_gathered,right_even,right_gathered,extra_even,extra_gathered\n")
        for r in range(RUNS):
            f.write(f"{r + 1},{a[r]:.6f},{b[r]:.6f},{int(ta['right'][r] > 0)},{int(tb['right'][r] > 0)},{ta['extra'][r]},{tb['extra'][r]}\n")

    # 図1：偶然そろう語は少ないのに、枝分かれの当たりは下がる
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5)); lab = ["どの語も同じ割合", "1割の語に半分が集まる"]
    bars(axes[0], [0], [m["even"]], LIGHT, .55, nd=4, unit="語", clip=None); bars(axes[0], [1], [m["gathered"]], PURPLE, .55, hatch="//", nd=4, unit="語", clip=None)
    axes[0].set_ylim(0, .09); axes[0].set_ylabel("つながりのない2本に偶然そろう間違い（語）"); axes[0].set_title("偶然そろう間違い（1,000語のうち）", fontsize=12)
    bars(axes[1], [0], [t["even_right"]], RED, .55); bars(axes[1], [1], [t["gathered_right"]], PURPLE, .55, hatch="//")
    axes[1].set_ylim(0, 112); axes[1].set_yticks(range(0, 101, 20)); axes[1].set_ylabel("枝分かれを全部正しく見込めた割合（%）"); axes[1].set_title("枝分かれの当たり", fontsize=12)
    for ax in axes:
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_xlim(-.6, 1.6)
    fig.tight_layout(w_pad=2.5); save(fig, "a3002_pair_and_tree.png", SRC + "。1,000回。細い線は平均の幅。間違いは見分けられると置いた値")

    # 図2：何倍か（数えた値と式）
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); y = np.arange(len(rows))[::-1]
    w = np.array([r["times"]["mean"] for r in rows]); lo = np.array([r["times"]["low"] for r in rows]); hi = np.array([r["times"]["high"] for r in rows])
    ax.barh(y, w, .6, color=PURPLE, hatch="//", edgecolor="white", linewidth=.6, label="数えた値")
    ax.errorbar(w, y, xerr=[w - lo, hi - w], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.plot([r["times_formula"] for r in rows], y, "D", color=GRAY, mec=INK, mew=.7, ms=6, label="式の値")
    for h, i in zip(hi, y):
        ax.annotate(f"{round_half_up(w[len(rows) - 1 - i], 2):.2f}倍", (h, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in rows]); ax.set_xlim(0, 7.8)
    ax.set_xlabel("どの語も同じ割合のときの何倍か"); ax.legend(frameon=False, loc="lower right", fontsize=9); ax.set_title("何倍になるかは、間違いの集まり方で決まる（式どおり）")
    save(fig, "a3002_times_by_setting.png", SRC + "。190組×1,000回。細い線は平均の幅")

    # 図3：外れの中身
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, k, tt in ((axes[0], "missed", "見落とした組"), (axes[1], "extra", "ないのに足した組")):
        bars(ax, [0], [t["even_" + k]], RED, .55, nd=3, unit="組", clip=None); bars(ax, [1], [t["gathered_" + k]], PURPLE, .55, hatch="//", nd=3, unit="組", clip=None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_xlim(-.6, 1.6); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(0, .27); axes[0].set_ylabel("1回あたりの組の数"); fig.suptitle("主な場では、枝分かれの外れは、ほとんどが「ないのに足した組」", y=1.0)
    save(fig, "a3002_missed_and_extra.png", SRC + "。1,000回。細い線は平均の幅")


if __name__ == "__main__":
    main()
