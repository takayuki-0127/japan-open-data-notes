"""3160 図の高さを一律に2割縮めると、離れる図の割合と、文を止める決まりのページの空きは、それぞれ何割減るのか（図の送り）

20枚の図の高さを0.8倍して四捨五入で行の数にし、縮める前と同じ文書で比べる。縮める割合・丸め方・図の枚数・置き方を変えた場合も数える。
場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, in_order, flow, away, blank_sum, mean_band, ratio_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, LOW, HIGH, DATA, RES, BLUE, ORANGE, GRAY, INK)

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


def shrink(h, k, up=False):
    """高さを k 倍して行の数にする（四捨五入。up=True なら切り上げ）"""
    return (np.ceil(h * k - 1e-9) if up else np.floor(h * k + .5)).astype(np.int64)


def less(t):
    """何倍か［値, 下, 上］を、何%減ったか［値, 下, 上］にする"""
    return [100 * (1 - t[0]), 100 * (1 - t[2]), 100 * (1 - t[1])]


def run(s, h, k=.8, up=False, reps=1000, detail=False, **pk):
    """縮める前とあとを2つの決まりで流し、離れる図の減り・空きの減り・高さの減り（%）を返す"""
    g = shrink(h, k, up); pg = pk.get("page", PAGE); A, B, C, D = flow(s, h, **pk), flow(s, h, stop=True, **pk), flow(s, g, **pk), flow(s, g, stop=True, **pk)
    a, b, c, d = (away(F).mean(1) for F in (A, B, C, D)); u, v = blank_sum(B, pg), blank_sum(D, pg)
    r = {"high_cut": float(100 * (1 - g.mean() / h.mean())), **flat("go_cut", less(ratio_band(c, a))), **flat("stop_cut", less(ratio_band(d, b))),
         **flat("blank_cut", boot_band(lambda x, y, z, w: 100 * (1 - (z / w) / (x / y)), *u, *v, reps=reps))}
    if detail:
        r.update(high_before=float(h.mean()), high_after=float(g.mean()), go_before=times(mean_band(a)), go_after=times(mean_band(c)), stop_before=times(mean_band(b)), stop_after=times(mean_band(d)), blank_before=times(ratio_band(*u)), blank_after=times(ratio_band(*v)),
                 formula_before=float(100 * h.mean() / pg), formula_after=float(100 * g.mean() / pg), blank_lines_before=mean_band(u[0]), blank_lines_after=mean_band(v[0]), go_pages_less=mean_band(A["pages"] - C["pages"]), stop_pages_less=mean_band(B["pages"] - D["pages"]),
                 go_docs_fewer_same_more_pct=[float(100 * x.mean()) for x in (c < a, c == a, c > a)], stop_docs_fewer_same_more_pct=[float(100 * x.mean()) for x in (d < b, d == b, d > b)],
                 blank_docs_fewer_same_more_pct=[float(100 * x.mean()) for x in (v[0] < u[0], v[0] == u[0], v[0] > u[0])])
        r["_docs"] = (h.sum(1), g.sum(1), (a * s.shape[1]), (c * s.shape[1]), (b * s.shape[1]), (d * s.shape[1]), u[0], v[0])
    return r


def main():
    out = {"field_check": check_field()}; S, H = make_field(); s, h = in_order(S, H); m = run(s, h, detail=True); docs = m.pop("_docs"); out["main"] = m
    amount = [{"shrink": nm, **run(s, h, k)} for nm, k in (("1割", .9), ("2割", .8), ("3割", .7), ("4割", .6), ("5割", .5))]
    out["round_up"] = run(s, h, up=True); out["lines_after"] = {str(x): [int(shrink(np.array(x), .8)), int(shrink(np.array(x), .8, True))] for x in range(LOW, HIGH + 1)}
    rob = [{"setting": "主な場（20枚）", **{k: v for k, v in amount[1].items() if k != "shrink"}}] + [{"setting": "%d枚" % n, **run(*in_order(S, H, n))} for n in (10, 30)]
    rob += [{"setting": "1区間に1枚ずつ", **run(even_say(FIGS), H[:, :FIGS])}, {"setting": "30枚を1区間に1枚ずつ", **run(even_say(FIGS_MAX), H)}, {"setting": "行の数を切り上げ", **out["round_up"]}]
    out["even_30"] = {k: v for k, v in run(even_say(FIGS_MAX), H, detail=True).items() if k != "_docs"}
    for nm, fk, pk in SETTINGS: rob.append({"setting": nm, **run(*in_order(*make_field(**fk)), **pk)})
    remake = [{"seed": k, **run(*in_order(*make_field(k)))} for k in REMAKE]
    out.update(by_amount=amount, robust=rob, remake=remake, remake_range=remake_range(m, remake, ("go_cut", "stop_cut", "blank_cut")))
    with open(RES / "a3160_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_amount.csv", amount); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    ks = ("high_before", "high_after", "go_away_before", "go_away_after", "stop_away_before", "stop_away_after", "stop_blank_before", "stop_blank_after")
    write_csv(DATA / "documents_before_after.csv", [{"document": i + 1, **{k: int(round(float(v[i]))) for k, v in zip(ks, docs)}} for i in range(DOCS)])

    # ---- 図1：縮める前と後 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), gridspec_kw={"width_ratios": [2, 1.1]})
    def bars(ax, i, p, q, cut, col, top):
        for j, v in enumerate((p, q)):
            ax.bar(i + (j - .5) * .38, v[0], width=.35, color="white" if j else col, edgecolor=col, lw=1.8, yerr=[[v[0] - v[1]], [v[2] - v[0]]], ecolor=INK); ax.text(i + (j - .5) * .38, v[2] + top * .012, show(v[0]) + "%", ha="center", fontsize=10)
        ax.text(i, top * .93, show(cut) + "%減", ha="center", fontsize=12, fontweight="bold")
    bars(axes[0], 0, m["go_before"], m["go_after"], m["go_cut"], BLUE, 54); bars(axes[0], 1, m["stop_before"], m["stop_after"], m["stop_cut"], ORANGE, 54); bars(axes[1], 0, m["blank_before"], m["blank_after"], m["blank_cut"], ORANGE, 7.4)
    for i in (0, 1): axes[0].plot([i - .42, i - .01], [m["formula_before"]] * 2, color=GRAY, ls="--", lw=2); axes[0].plot([i + .01, i + .42], [m["formula_after"]] * 2, color=GRAY, ls="--", lw=2, label="式の値（平均の高さ÷40）" if i == 0 else None)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["文を先に流す", "文を止める"]); axes[0].set_ylim(0, 54); axes[0].set_ylabel("離れる図の割合（%）"); axes[1].set_xticks([0]); axes[1].set_xticklabels(["文を止める"]); axes[1].set_xlim(-.6, .6); axes[1].set_ylim(0, 7.4); axes[1].set_ylabel("ページの空き（%）")
    from matplotlib.patches import Patch
    hd = [Patch(fc=INK, ec=INK, label="縮める前（塗り）"), Patch(fc="white", ec=INK, label="縮めた後（白抜き）")] + axes[0].get_legend_handles_labels()[0]
    fig.legend(handles=hd, frameon=False, fontsize=10, ncol=3, loc="lower center", bbox_to_anchor=(.5, .925)); fig.suptitle("図を2割縮めると、離れる図は2割あまり、ページの空きは3割あまり減る", fontsize=13, y=1.04); fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "a3160_before_after.png", SRC + "20枚の図の文書20,000本。高さは0.8倍を四捨五入した行の数。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：縮める割合を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 5)); x = [r["high_cut"] for r in amount]
    for key, col, mk, ls, lab in (("blank_cut", ORANGE, "D", "--", "ページの空きの減り（止める）"), ("stop_cut", ORANGE, "s", "-", "離れる図の減り（止める）"), ("go_cut", BLUE, "o", "-", "離れる図の減り（先に流す）")):
        ax.plot(x, [r[key] for r in amount], color=col, marker=mk, ls=ls, lw=2, ms=7, mfc="white" if key == "blank_cut" else col, label=lab)
    ax.plot([0, 60], [0, 60], color=GRAY, lw=1.6, ls=":", label="高さの減りと同じ（式の値）", zorder=0)
    for r in amount: ax.text(r["high_cut"], r["blank_cut"] + 3, show(r["blank_cut"]), ha="center", fontsize=9.5); ax.text(r["high_cut"] + .6, min(r["go_cut"], r["stop_cut"]) - 5, "先%s\n止%s" % (show(r["go_cut"]), show(r["stop_cut"])), ha="left", va="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["%s\n（%s%%）" % (r["shrink"], show(r["high_cut"])) for r in amount]); ax.set_xlim(0, 56); ax.set_ylim(0, 82); ax.set_xlabel("縮めた割合（かっこの中は、行の数に丸めたあとの本当の縮み）"); ax.set_ylabel("減った割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("1〜5割のどれで縮めても、離れる図より空きの方が大きく減る", fontsize=12.5); save(fig, "a3160_by_amount.png", SRC + "20枚の図の文書20,000本。高さは四捨五入で行の数にする", y=-0.05)

    # ---- 図3：置き方 ----
    t = np.arange(len(rob))[::-1]; fig, ax = plt.subplots(figsize=(9.4, 6))
    for key, col, mk, lab, dy in (("go_cut", BLUE, "o", "離れる図の減り（先に流す）", .16), ("stop_cut", ORANGE, "s", "離れる図の減り（止める）", -.16), ("blank_cut", ORANGE, "D", "ページの空きの減り（止める）", 0)):
        ax.errorbar([r[key] for r in rob], t + dy, xerr=err(rob, key), fmt=mk, ms=6, color=col, mfc="white" if key == "blank_cut" else col, ecolor=INK, elinewidth=1, label=lab)
        for i, r in zip(t, rob): ax.text(r[key + "_hi"] + .35, i + dy, show(r[key]), va="center", fontsize=8.5)
    ax.scatter([r["high_cut"] for r in rob], t, marker="|", s=260, color=GRAY, lw=2.4, label="高さの減り（式の値）", zorder=0); ax.set_yticks(t); ax.set_yticklabels([r["setting"] for r in rob]); ax.set_xlim(0, 41); ax.set_xlabel("減った割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0)); ax.set_title("2割縮めたときの減り方を、置き方ごとに並べる", fontsize=12.5, pad=48)
    save(fig, "a3160_settings.png", SRC + "書いていない所は20枚・1ページ40行・文章600行・高さ8〜20行・四捨五入。1通り20,000本。細い線は値の幅")


if __name__ == "__main__":
    main()
