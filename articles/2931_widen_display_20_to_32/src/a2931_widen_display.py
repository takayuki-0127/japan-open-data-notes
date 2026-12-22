"""2931 表示の幅を20から32に広げると、切られる見出しの割合は何ポイント下がるのか？（見出しの切り詰め）

架空の見出し10,000本を100組。表示の幅を8から44まで4ずつ広げ、切られる見出しの割合の下がりを段ごとに数える。
20→32 の下がりを、12→20 の下がりと「幅1あたり」で比べる。この場面で足した乱数はない。
"""
import json
import math
import time
from common import *

SRC = "出典：作成者が置いた架空の見出し（記事2931、乱数の種 2925）"
GRID = tuple(range(8, 45, 4))


# ---------------- 書き出しと集計の小さな関数 ----------------
ALT = [("長さのばらつき0.25", dict(sd=.25)), ("長さのばらつき0.45", dict(sd=.45)),
       ("全角だけの見出し1割", dict(kind_p=(.1, .6, .3))), ("全角だけの見出し5割", dict(kind_p=(.5, .4, .1))),
       ("語が短い（全角1〜6字だけ）", dict(full_len=((1, 3, .5), (4, 6, .5)))),
       ("語が長い（7字以上が4割）", dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15))))]
ALT_SETS, SEEDS, SEED_SETS = 20, (292501, 292502, 292503), 30
KINDS = ("全角だけ", "まざる", "半角が多い")


def band(v):
    """組ごとの値 → 平均・散らばりの幅・1組（10,000本）の10%点と90%点"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "set_q10": float(q_inv(v, .1)), "set_q90": float(q_inv(v, .9))}


def pct(x, where=None):
    return 100 * by_set(x, where)


def show(d, nd=4):
    return f"{round_half_up(d['mean'], nd)}［{round_half_up(d['lo'], nd)}〜{round_half_up(d['hi'], nd)}］"


def txt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as g:
        ks = list(rows[0]); g.write(",".join(ks) + "\n")
        for r in rows:
            g.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, d):
    return {f"{name}_{k}": v for k, v in d.items()}


def prep(**kw):
    f = make_field(**kw); c, w = cum_width(f)
    return f, c, w


def other_fields(fn, seed_fn=None):
    """置き方を変えた6つ（20組ずつ）と、種を変えて作り直した場（30組ずつ）で fn を流す"""
    a = []
    for name, kw in ALT:
        f, c, w = prep(sets=ALT_SETS, **kw)
        a.append({"setting": name, "width_mean": float(w.mean() / 2), **fn(f, c, w)}); del f, c, w
        print(" ", name, flush=True)
    s = []
    for sd in SEEDS:
        f, c, w = prep(seed=sd, sets=SEED_SETS)
        s.append({"seed": sd, **fn(f, c, w), **(seed_fn(f, c, w) if seed_fn else {})}); del f, c, w
        print(" ", sd, flush=True)
    return a, s


def write_main(name, out):
    with open(RES / name, "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)


def formula_full_only(W):
    """全角だけの見出しが幅 W で切られる割合（式）：四捨五入した字数が W を超える割合"""
    return 50 * math.erfc(math.log((W + .5) / LEN_MEDIAN) / LEN_SD / math.sqrt(2))


def drops(f, c, w):
    g = {W: pct(w > 2 * W) for W in GRID}
    d = g[20] - g[32]; st = [float((g[a] - g[a + 4]).mean()) for a in GRID[:-1]]; i = int(np.argmax(st))
    return {**flat("drop", band(d)), "per1_12_20": float((g[12] - g[20]).mean() / 8), "per1_20_32": float(d.mean() / 12),
            "largest_step": f"{GRID[i]}→{GRID[i] + 4}", "largest_step_drop": st[i]}


def main():
    t0 = time.time()
    f, c, w = prep()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    g = {W: pct(w > 2 * W) for W in GRID}; d = g[20] - g[32]
    out["cut_pct"] = {str(W): band(g[W]) for W in WIDTHS}
    out["drop_20_32"] = band(d); out["drop_12_20"] = band(g[12] - g[20])
    out["per_width1"] = {"12_20": band((g[12] - g[20]) / 8), "20_32": band(d / 12), "ratio_12_20_over_20_32": float(((g[12] - g[20]).mean() / 8) / (d.mean() / 12))}
    out["still_cut_at_32_of_cut_at_20"] = band(pct(w > 64, w > 40)); out["no_longer_cut_of_cut_at_20"] = band(pct(w <= 64, w > 40))
    k20, k32 = keep_width(c, 38).astype(int), keep_width(c, 62).astype(int)
    out["more_chars_seen_when_cut_at_both"] = band(by_set(k32 - k20, w > 64))
    steps = [{"from": W, "to": W + 4, **flat("drop", band(g[W] - g[W + 4])), "drop_per_width1": float((g[W] - g[W + 4]).mean() / 4),
              "headlines_in_between_pct": float(100 * ((w > 2 * W) & (w <= 2 * W + 8)).mean())} for W in GRID[:-1]]
    out["steps"] = steps
    curve, kinds = [], []
    for W in range(8, 45):
        curve.append({"display_width": W, "all": float(100 * (w > 2 * W).mean()), **{f"kind{j + 1}": float(100 * (w[f["kind"] == j] > 2 * W).mean()) for j in range(3)}})
    for j in range(3):
        q = f["kind"] == j; h = {W: pct(w > 2 * W, q) for W in GRID}; st = [float((h[a] - h[a + 4]).mean()) for a in GRID[:-1]]; i = int(np.argmax(st))
        kinds.append({"kind": KINDS[j], "cut20": float(h[20].mean()), "cut32": float(h[32].mean()), **flat("drop", band(h[20] - h[32])),
                      "per1_12_20": float((h[12] - h[20]).mean() / 8), "per1_20_32": float((h[20] - h[32]).mean() / 12),
                      "largest_step": f"{GRID[i]}→{GRID[i] + 4}", "largest_step_drop": st[i]})
    out["by_kind"] = kinds
    out["full_only_formula"] = {"cut20": formula_full_only(20), "cut32": formula_full_only(32), "drop": formula_full_only(20) - formula_full_only(32)}
    base = drops(f, c, w); wm = float(w.mean() / 2)
    del f, c, w, k20, k32, q
    alt, seeds = other_fields(drops)
    table = [{"setting": "主な場", "width_mean": wm, **base}] + alt
    out["settings"], out["remade_fields"] = table, seeds
    write_main("a2931_main.json", out)
    wcsv(RES / "steps_by_4.csv", steps); wcsv(RES / "by_kind.csv", kinds); wcsv(RES / "settings.csv", table)
    wcsv(DATA / "cut_share_by_width.csv", curve)

    # 図1：4ずつ広げたときの下がり
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); inside = [20 <= s["from"] < 32 for s in steps]
    for on, col, lab in ((False, LIGHT, "ほかの段"), (True, GREEN, "20→32 にあたる3段（合わせて" + txt(d.mean()) + "ポイント）")):
        ax.bar([i for i, v in enumerate(inside) if v == on], [s["drop_mean"] for s, v in zip(steps, inside) if v == on], color=col, width=.7, label=lab)
    for i, s in enumerate(steps):
        ax.text(i, s["drop_mean"] + .35, txt(s["drop_mean"]), ha="center", fontsize=9.5)
    ax.set_xticks(range(len(steps))); ax.set_xticklabels([f"{s['from']}→{s['to']}" for s in steps]); ax.set_ylim(0, 27)
    ax.set_xlabel("表示の幅の広げ方（4ずつ）"); ax.set_ylabel("切られる見出しの割合の下がり（ポイント）", fontsize=10)
    ax.set_title("同じ4だけ広げても、下がりは段ごとに違う"); ax.legend(frameon=False, fontsize=9.5); save(fig, "a2931_steps.png", SRC)

    # 図2：種類ごとの切られる割合
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); xs = [r["display_width"] for r in curve]
    for j, col in enumerate((BLUE, ORANGE, GRAY)):
        ax.plot(xs, [r[f"kind{j + 1}"] for r in curve], color=col, lw=2, label=KINDS[j])
    ax.plot(xs, [r["all"] for r in curve], color=INK, lw=1.6, ls="--", label="全部の見出し")
    for W in (20, 32):
        ax.axvline(W, color=INK, lw=.9, ls=":"); ax.text(W + .3, 97, f"幅{W}", fontsize=9.5)
    ax.set_xlim(8, 44); ax.set_ylim(0, 102); ax.set_xticks(range(8, 45, 4)); ax.set_xlabel("表示の幅"); ax.set_ylabel("切られる見出し（%）")
    ax.set_title("広げて下がる所は、見出しの種類で違う"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, .9)); save(fig, "a2931_by_kind.png", SRC)

    # 図3：幅1あたりの下がり（置き方を変えた場も）
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); y = np.arange(len(table))[::-1]
    ax.hlines(y, [t["per1_20_32"] for t in table], [t["per1_12_20"] for t in table], color=LIGHT, lw=3)
    ax.plot([t["per1_20_32"] for t in table], y, "o", color=GREEN, ms=8, label="20→32 の幅1あたり")
    ax.plot([t["per1_12_20"] for t in table], y, "D", color=INK, ms=7, label="12→20 の幅1あたり")
    for yy, t in zip(y, table):
        ax.text(t["per1_20_32"] - .12, yy, txt(t["per1_20_32"]), ha="right", va="center", fontsize=9); ax.text(t["per1_12_20"] + .14, yy, txt(t["per1_12_20"]), va="center", fontsize=9)
    ax.set_xlim(0, 8); ax.set_ylim(-.6, 7.2); ax.set_yticks(y); ax.set_yticklabels([t["setting"] for t in table], fontsize=9.5); ax.set_xlabel("切られる見出しの割合の下がり（表示の幅1あたり、ポイント）")
    ax.set_title("狭い側の12→20のほうが、幅1あたりの下がりが大きい"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2); save(fig, "a2931_per_width1.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
