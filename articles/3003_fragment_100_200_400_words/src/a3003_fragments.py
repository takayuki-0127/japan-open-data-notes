"""3003 残った写しが100語・200語・400語の切れ端だけのとき、枝分かれを全部正しく見込める割合（写しの系統）

8本とも、同じ所の切れ端（先頭の語）が残ったとする。見込んだ組と本当の組が過不足なく同じ回を「全部正しい」と数える。
「どれが間違いか見分けられる」と置いた値と、見分けられず8本の多数決の文と比べた値を、必ず組で出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, kept, vote, true_groups, guess_groups, all_right, field_check, rounded, mean_band, boot_band, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, KEEP, MIN_SAME, RES, DATA, save, RED, GRAY, INK)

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


LEN = (100, 200, 400, 1000)


def runs_of(F, words, need=MIN_SAME, m=KEEP, known=True, T=None):
    """1回ごとの、全部正しいか・見つけた組・本当の組・見落とした組・ない組"""
    X = kept(F, m); T = true_groups(F["par"], F["order"][:, :m]) if T is None else T
    ref = None if known else vote(X, F["tie"], F["alt"])[:, :words]
    G = guess_groups(X[:, :, :words], F["alt"], need, ref); c = lambda f: np.array([f(a, b) for a, b in zip(T, G)])
    return 100 * all_right(T, G), c(lambda a, b: len(a & b)), c(lambda a, b: len(a)), c(lambda a, b: len(a - b)), c(lambda a, b: len(b - a))


def row(F, words, need=MIN_SAME, m=KEEP, known=True, T=None):
    r, hit, t, miss, ex = runs_of(F, words, need, m, known, T)
    return {"right": band(r), "found_share": bband(lambda x, y: 100 * x / y, hit, t), "true_groups": band(t), "missed": band(miss), "extra": band(ex)}


def both(F, words, m=KEEP, T=None):
    a = row(F, words, m=m, T=T); b = row(F, words, m=m, known=False, T=T)
    return {**a, **{"unknown_" + k: b[k] for k in ("right", "found_share", "missed", "extra")}}


def main():
    out = {"field_check": checked()}
    F = make_field(); T = true_groups(F["par"], F["order"][:, :KEEP])
    by = [{"words": w, **both(F, w, T=T)} for w in LEN]; out["main"] = by
    raw = {w: (runs_of(F, w, T=T)[0], runs_of(F, w, known=False, T=T)[0]) for w in LEN}
    with open(DATA / "right_per_run.csv", "w", encoding="utf-8") as f:
        f.write("run," + ",".join(f"right_{w}" for w in LEN) + "," + ",".join(f"right_{w}_unknown" for w in LEN) + "\n")
        for r in range(len(T)):
            f.write(f"{r + 1}," + ",".join(str(int(raw[w][q][r] > 0)) for q in (0, 1) for w in LEN) + "\n")
    H = make_field(p=.03); L = make_field(p=.005); need = []
    for nm, G in (("0.5%", L), ("1%", F), ("3%", H)):
        need += [{"err": nm, "words": w, "need": k, **row(G, w, k, T=T)} for w in LEN for k in (1, 2, 3, 5, 8)]
    out["need"] = need
    var = [{"name": "主な場", "words": v["words"], **{k: v[k] for k in v if k != "words"}} for v in by]
    for m in (5, 12):
        var += [{"name": f"残る写し{m}本", "words": w, **both(F, w, m)} for w in LEN]
    for nm, G in (("間違い0.5%", L), ("間違い3%", H), ("直に写したもの2本", make_field(first=2)), ("直に写したもの5本", make_field(first=5)),
                  ("直前の3本からだけ写す木", make_field(recent=3))):
        var += [{"name": nm, "words": w, **both(G, w)} for w in LEN]
    out["variants"] = var
    rem = []
    for sd in REMAKE:
        G = make_field(sd); rem += [{"seed": sd, "words": w, **both(G, w)} for w in LEN]
        G = make_field(sd, p=.03); rem += [{"seed": sd, "words": w, "err3_right": row(G, w)["right"]} for w in LEN]
    a = [r for r in rem if "right" in r]; b3 = [r for r in rem if "err3_right" in r]
    rem = [{**x, "err3_right": y["err3_right"]} for x, y in zip(a, b3)]; out["remade_fields"] = rem
    dump(out, 3003); write_csv(RES / "main_by_words.csv", by); write_csv(RES / "need.csv", need); write_csv(RES / "variants.csv", var); write_csv(RES / "remade_fields.csv", rem)
    x = np.arange(4); lab = [f"{w:,}語" for w in LEN]

    # 図1：見分けられる・見分けられない
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), sharey=True)
    bars(axes[0], x, [v["right"] for v in by], RED, .6); bars(axes[1], x, [v["unknown_right"] for v in by], RED, .6, hatch="//")
    for ax, t in ((axes[0], "どれが間違いか見分けられると置く"), (axes[1], "見分けられず、8本の多数決の文と比べる")):
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_title(t, fontsize=11.5); ax.set_xlabel("残った語の数")
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("枝分かれを全部正しく見込めた割合（%）")
    u = round_half_up(by[3]["unknown_right"]["mean"], 1); fig.suptitle(f"主な場では、間違いを見分けられないと、1,000語でも{u}%しか当たらない", y=1.0)
    save(fig, "a3003_by_words.png", SRC + "。1,000回。細い線は平均の幅")

    # 図2：間違いの割合ごと
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True); vv = lambda n: [v["right"] for v in var if v["name"] == n]
    for ax, n, t in zip(axes, ("間違い0.5%", "主な場", "間違い3%"), ("1回写すごとの間違い 0.5%", "1%（主な場）", "3%")):
        bars(ax, x, vv(n), RED, .62); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9.5); ax.set_title(t, fontsize=11.5); ax.set_xlabel("残った語の数")
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("枝分かれを全部正しく見込めた割合（%）")
    fig.suptitle("間違いが3%の写しでは、長いほど当たるとは限らない", y=1.02)
    save(fig, "a3003_by_error_rate.png", SRC + "。1,000回。細い線は平均の幅。間違いは見分けられると置き、同じ間違い2語以上を組と見た値")

    # 図3：要る同じ間違いの語の数
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True); nx = np.arange(5)
    for ax, (e, w, t) in zip(axes, (("1%", 200, "間違い1%・200語"), ("1%", 1000, "間違い1%・1,000語"), ("3%", 1000, "間違い3%・1,000語"))):
        bars(ax, nx, [r["right"] for r in need if r["err"] == e and r["words"] == w], RED, .66, fs=8.5)
        ax.set_xticks(nx); ax.set_xticklabels(["1", "2", "3", "5", "8"]); ax.set_title(t, fontsize=11.5); ax.set_xlabel("組と認めるのに要る同じ間違い（語以上）", fontsize=9.5)
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("枝分かれを全部正しく見込めた割合（%）")
    fig.suptitle("よく当たる線は、文の長さと間違いの割合で変わる", y=1.02)
    save(fig, "a3003_by_need.png", SRC + "。1,000回。細い線は平均の幅。間違いは見分けられると置いた値")


if __name__ == "__main__":
    main()
