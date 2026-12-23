"""3159 図の高さの合計が同じ240行でも、高さ8行の図30枚と高さ16行の図15枚とでは、離れる図の割合とページの空きは何倍違うのか（図の送り）

説明の行は共通の場の頭の30枚・15枚を使い、高さだけを全部8行・全部16行にして流す。12行×20枚・20行×12枚も並べる。
ページの空きは、図を入れるまで文を止める決まりで比べる。場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, flow, away, blank_sum, mean_band, ratio_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, GRAY, INK)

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


KINDS = ((8, 30), (12, 20), (16, 15), (20, 12))         # 高さ（行）と枚数。どれも合計240行


def run(S, x, n, **pk):
    """高さ x 行の図 n 枚を2つの決まりで流す"""
    s = np.sort(S[:, :n], 1); h = np.full_like(s, x); A, B = flow(s, h, **pk), flow(s, h, stop=True, **pk); a, b = away(A), away(B)
    return {"go": a.mean(1), "stop": b.mean(1), "go_n": a.sum(1), "stop_n": b.sum(1), "blank": blank_sum(B, pk.get("page", PAGE)), "go_pages": A["pages"], "stop_pages": B["pages"]}


def line(q, x, n, page=PAGE):
    return {"high": x, "figs": n, "formula_pct": 100 * x / page, **flat("go_pct", times(mean_band(q["go"]))), **flat("stop_pct", times(mean_band(q["stop"]))), **flat("go_figs_away", mean_band(q["go_n"])), **flat("stop_figs_away", mean_band(q["stop_n"])),
            **flat("stop_blank_pct", times(ratio_band(*q["blank"]))), **flat("stop_blank_lines", mean_band(q["blank"][0])), **flat("go_pages", mean_band(q["go_pages"])), **flat("stop_pages", mean_band(q["stop_pages"]))}


def ratios(lo, hi):
    """16行の値÷8行の値（空きの倍は文書を選び直した幅）と、枚数・ページの数の差（16行−8行）"""
    return {**flat("go_ratio", ratio_band(hi["go"], lo["go"])), **flat("stop_ratio", ratio_band(hi["stop"], lo["stop"])), **flat("blank_ratio", boot_band(lambda a, b, c, d: (a / b) / (c / d), *hi["blank"], *lo["blank"])),
            **flat("go_figs_gap", mean_band(hi["go_n"] - lo["go_n"])), **flat("stop_figs_gap", mean_band(hi["stop_n"] - lo["stop_n"])), **flat("go_pages_gap", mean_band(hi["go_pages"] - lo["go_pages"])), **flat("stop_pages_gap", mean_band(hi["stop_pages"] - lo["stop_pages"]))}


def both(S, S2=None, **pk):
    lo, hi = run(S, 8, 30, **pk), run(S if S2 is None else S2, 16, 15, **pk); pg = pk.get("page", PAGE); a, b = line(lo, 8, 30, pg), line(hi, 16, 15, pg)
    keep = ("go_pct", "stop_pct", "stop_blank_pct", "go_figs_away", "stop_figs_away"); return {**{k + "_8": a[k] for k in keep}, **{k + "_16": b[k] for k in keep}, **ratios(lo, hi)}


def main():
    out = {"field_check": check_field()}; S = make_field()[0]; Q = {x: run(S, x, n) for x, n in KINDS}
    table = [line(Q[x], x, n) for x, n in KINDS]; m = ratios(Q[8], Q[16]); out["kinds"] = table; out["main"] = m
    rob = [{"setting": "主な場", **both(S)}, {"setting": "1区間に1枚ずつ", **both(even_say(30), even_say(15))}]
    for nm, fk, pk in SETTINGS:
        if "low" not in fk: rob.append({"setting": nm, **both(make_field(**fk)[0], **pk)})
    remake = [{"seed": k, **both(make_field(k)[0])} for k in REMAKE]
    out.update(robust=rob, remake=remake, remake_range=remake_range(rob[0], remake, ("go_ratio", "stop_ratio", "blank_ratio", "go_figs_gap", "stop_figs_gap", "stop_pages_gap")))
    with open(RES / "a3159_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake); write_csv(DATA / "four_heights.csv", table)

    # ---- 図1：割合は2倍、枚数はほぼ同じ ----
    two = [r for r in table if r["high"] in (8, 16)]; rules = (("go", BLUE, "文を先に流す"), ("stop", ORANGE, "文を止める"))
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    for ax, key, top, yl, tt, f, un in ((axes[0], "_pct", 56, "離れる図の割合（%）", "割合で見ると約2倍", [r["formula_pct"] for r in two], "%"), (axes[1], "_figs_away", 8.6, "離れる図の枚数（1本の文書の平均）", "枚数で見るとほとんど同じ", [6, 6], "枚")):
        for j, (nm, col, lab) in enumerate(rules):
            t = np.arange(2) + (j - .5) * .36; ax.bar(t, [r[nm + key] for r in two], width=.34, color=col, yerr=err(two, nm + key), ecolor=INK, label=lab)
            for x, r in zip(t, two): ax.text(x, r[nm + key + "_hi"] + top * .012, show(r[nm + key], 1 if un == "%" else 2) + un, ha="center", fontsize=10)
        for i, v in enumerate(f): ax.plot([i - .42, i + .42], [v, v], color=GRAY, ls="--", lw=2, label="式の値" if i == 0 else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["高さ8行×30枚", "高さ16行×15枚"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[0].legend(frameon=False, fontsize=10, loc="upper left"); fig.suptitle("高さの合計が同じ240行の図を、細かく分けたときと大きいままのとき", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, "a3159_share_or_count.png", SRC + "20,000本、文章600行、1ページ40行。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：止める決まりの空きとページの数（4つの高さ） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5)); t = np.arange(4)
    for ax, key, top, yl, nd in ((axes[0], "stop_blank_pct", 8.4, "ページの空き（%）", 2), (axes[1], "stop_pages", 31, "ページの数（平均）", 2)):
        ax.bar(t, [r[key] for r in table], width=.58, color=ORANGE, yerr=err(table, key), ecolor=INK, label="文を止める")
        for i, r in zip(t, table): ax.text(i, r[key + "_hi"] + top * .012, show(r[key], nd), ha="center", fontsize=10)
        ax.set_xticks(t); ax.set_xticklabels(["%d行×%d枚" % k for k in KINDS]); ax.set_ylim(0, top); ax.set_ylabel(yl)
    axes[1].axhline(21, color=GRAY, ls="--", lw=1.8, label="行の合計（840行）÷40＝21ページ"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("図の行の合計が同じでも、高い図ほどページが空き、ページの数も増える", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, "a3159_blank_and_pages.png", SRC + "文を止める決まり、20,000本。空きは最後のページを除く。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図3：置き方を変えたときの倍 ----
    t = np.arange(len(rob))[::-1]; fig, ax = plt.subplots(figsize=(9, 4.9))
    for key, col, mk, ls, lab, dy in (("go_ratio", BLUE, "o", "-", "離れる図の割合（先に流す）", .22), ("stop_ratio", ORANGE, "s", "-", "離れる図の割合（止める）", 0), ("blank_ratio", ORANGE, "D", ":", "ページの空き（止める）", -.22)):
        ax.errorbar([r[key] for r in rob], t + dy, xerr=err(rob, key), fmt=mk, ms=6, color=col, mfc="white" if key == "blank_ratio" else col, ecolor=INK, elinewidth=1, label=lab)
        for i, r in zip(t, rob): ax.text(r[key + "_hi"] + .004, i + dy, show(r[key], 2), va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axvline(2, color=GRAY, ls="--", lw=1.6, label="式の値（2倍）", zorder=0); ax.set_yticks(t); ax.set_yticklabels([r["setting"] for r in rob]); ax.set_xlabel("高さ16行×15枚の値は、高さ8行×30枚の値の何倍か（横軸は途中から）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0)); ax.set_title("置き方を変えても、おおむね2倍の近くにある", fontsize=12.5, pad=48)
    save(fig, "a3159_settings.png", SRC + "書いていない所は文章600行・1ページ40行。1通り20,000本。細い線は値の幅")


if __name__ == "__main__":
    main()
