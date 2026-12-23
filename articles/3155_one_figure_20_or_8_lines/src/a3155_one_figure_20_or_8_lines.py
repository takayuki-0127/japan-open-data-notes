"""記事3155：図が1枚だけのとき、高さ20行の図が次のページへ送られる割合は、高さ8行の図の何倍か。ほかの図がまざると倍率はどう動くか"""
NO = 3155
import csv, json
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, FIELD_SEED, DOCS, FIGS_MAX, FIELD_EXPECTED, make_field, in_order, flow,
                    away, lag, blank_sum, mean_band, ratio_band, boot_band, round_half_up, field_check, rounded)

SEEDS = (315301, 315302, 315303, 315304, 315305)          # 場を作り直す種
SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。文章600行、1ページ40行、図の高さ8〜20行"


def r4(x): return round_half_up(round(float(x), 10), 4)              # 計算の端数で最後の桁がずれないよう、先に10桁でそろえる
def b4(b, k=1.0): return [r4(k * x) for x in b]                     # 値・幅の下・幅の上
def rate(F): return away(F).mean(1)                                  # 文書ごとの、離れる図の割合
def field(n=20, seed=FIELD_SEED, **kw): return in_order(*make_field(seed, **kw), n)
def both(s, h, **kw): return flow(s, h, **kw), flow(s, h, stop=True, **kw)
def span(v): return [min(v), max(v)]


def show(x, nd=1):
    """四捨五入して、桁をそろえた文字にする"""
    return f"{round_half_up(x, nd):.{nd}f}"


def variants():
    """置き方を変えた確かめ：名前・場の引数・流し方の引数"""
    return [("主な場", {}, {}), ("1ページ30行", {}, dict(page=30)), ("1ページ50行", {}, dict(page=50)),
            ("文章300行", dict(lines=300), dict(lines=300)), ("文章1200行", dict(lines=1200), dict(lines=1200)),
            ("高さ4〜12行", dict(low=4, high=12), {}), ("高さ14〜26行", dict(low=14, high=26), {}),
            ("高さは全部14行", dict(low=14, high=14), {}), ("ちょうどは入れない", {}, dict(exact=False))]


def even_field(n=20, seed=FIELD_SEED, lines=600):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]; _, h = make_field(seed)
    return 1 + np.floor((np.arange(n) + u) * lines / n).astype(np.int64), h[:, :n]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def one_changed(n, seed=FIELD_SEED, fk={}, **pk):
    """同じ文書のほかの図は8〜20行のまま、1枚目に引いた図だけを8行・20行にして流す。
    返す値：{(高さ, 止めるか): (その図が離れたか, 前の図がまだ待っていたか)}［文書］"""
    S, H = make_field(seed, **fk); r = {}; k = np.arange(len(S)); i = np.argmax(np.argsort(S[:, :n], 1, kind="stable") == 0, 1)
    for x in (8, 20):
        H2 = H.copy(); H2[:, 0] = x; s, h = in_order(S, H2, n)
        for st in (False, True):
            F = flow(s, h, st, **pk); r[x, st] = away(F)[k, i], (i > 0) & (F["fig_page"][k, np.maximum(i - 1, 0)] > F["say_page"][k, i])
    return r


def times_row(r, st):
    a, b = r[20, st][0], r[8, st][0]; t = b4(ratio_band(a, b)); g = b4(mean_band(a.astype(float) - b), 100)
    return {"h8_pct": r4(100 * b.mean()), "h20_pct": r4(100 * a.mean()), "times": t[0], "times_low": t[1], "times_high": t[2], "gap_pt": g[0], "gap_low": g[1], "gap_high": g[2],
            "not_waited_times": r4((a & ~r[20, st][1]).mean() / (b & ~r[8, st][1]).mean()), "h8_waited_pct": r4(100 * r[8, st][1].mean()), "h20_waited_pct": r4(100 * r[20, st][1].mean()), "h8_not_waited_pct": r4(100 * (b & ~r[8, st][1]).mean()), "h20_not_waited_pct": r4(100 * (a & ~r[20, st][1]).mean())}


def times_gap(r):
    """止める決まりの倍 − 先に流す決まりの倍"""
    return b4(boot_band(lambda a, b, c, d: c / d - a / b, r[20, False][0], r[8, False][0], r[20, True][0], r[8, True][0]))


def main():
    out = {"field_check": check_field()}; HS = (8, 10, 14, 16, 20)
    say = make_field()[0][:, :1]; one = np.arange(1, 601)[:, None]; c = {}; t = []
    for x in HS:
        F = flow(say, np.full_like(say, x)); c[x] = away(F)[:, 0]; g = b4(mean_band(c[x]), 100); G = flow(say, np.full_like(say, x), stop=True)
        al, ex = (r4(100 * away(flow(one, np.full_like(one, x), exact=e)).mean()) for e in (True, False))
        t.append({"height": x, "formula_pct": r4(100 * x / 40), "all_600_lines_pct": al, "counted_pct": g[0], "low": g[1], "high": g[2], "exact_not_allowed_pct": ex, "same_in_both_rules": bool((F["fig_page"] == G["fig_page"]).all())})
    write_csv(RES / "one_figure.csv", t); T = {z["height"]: z for z in t}
    out["main"] = {"formula_times": 2.5, "h8_pct": b4(mean_band(c[8]), 100), "h20_pct": b4(mean_band(c[20]), 100), "times": b4(ratio_band(c[20], c[8])), "exact_not_allowed_times": r4(T[20]["exact_not_allowed_pct"] / T[8]["exact_not_allowed_pct"])}
    out["one_other_settings"] = {}
    for nm, L, pg in (("page30", 600, 30), ("page50", 600, 50), ("lines590", 590, 40)):
        w = np.arange(1, L + 1)[:, None]; a, b = (float(away(flow(w, np.full_like(w, x), lines=L, page=pg)).mean()) for x in (20, 8)); out["one_other_settings"][nm] = {"h8_pct": r4(100 * b), "h20_pct": r4(100 * a), "times": r4(a / b)}
    rk = []
    for k in SEEDS:
        w = make_field(k)[0][:, :1]; a, b = (away(flow(w, np.full_like(w, x)))[:, 0] for x in (20, 8)); rk.append(r4(a.mean() / b.mean()))
    out["remake_one_times"] = rk; out["remake_one_range"] = span(rk)

    # ほかの図がまざるとき
    m = []; gaps = {}
    for n in (2, 5, 10, 20, 30):
        r = one_changed(n); gaps[str(n)] = times_gap(r)
        m += [{"figures": n, "rule": nm, **times_row(r, st)} for nm, st in (("先に流す", False), ("止める", True))]
    out["mixed_times_gap_stop_minus_go"] = gaps; write_csv(RES / "mixed.csv", m)
    out["mixed_remake"] = []
    for n in (20, 30):
        for k in SEEDS:
            r = one_changed(n, k); out["mixed_remake"].append({"figures": n, "seed": k, **{nm: r4(r[20, st][0].mean() / r[8, st][0].mean()) for nm, st in (("go", False), ("stop", True))}})
    out["mixed_remake_range"] = {f"{n}_{nm}": span([z[nm] for z in out["mixed_remake"] if z["figures"] == n]) for n in (20, 30) for nm in ("go", "stop")}
    v = []
    for nm, fk, pk in variants():
        if "low" in fk: continue                                    # 図の高さの置き方は変えない
        r = one_changed(20, fk=fk, **pk); g = times_gap(r); a, b = times_row(r, False), times_row(r, True)
        P = pk.get("exact", True); v.append({"case": nm, "one_figure_times": r4(2.5 if P else 21 / 9), "go_h8_pct": a["h8_pct"], "go_h20_pct": a["h20_pct"], "go_times": a["times"], "go_low": a["times_low"], "go_high": a["times_high"], "stop_h8_pct": b["h8_pct"], "stop_h20_pct": b["h20_pct"], "stop_times": b["times"], "stop_low": b["times_low"], "stop_high": b["times_high"], "times_gap": g[0], "gap_low": g[1], "gap_high": g[2]})
    write_csv(RES / "mixed_variants.csv", v); write_json(out)
    P = np.arange(1, 41); write_csv(DATA / "rest_lines.csv", [{"line_in_page": int(k), "rest_lines": int(40 - k), "h8_goes_next": int(40 - k < 8), "h20_goes_next": int(40 - k < 20)} for k in P])

    # 図1：説明の行がページのどこにあると送られるか
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 5.6))
    for ax, x in zip(axs, (8, 20)):
        for k in P:
            z = 40 - k < x; ax.add_patch(Rectangle((0, k - 1 + .12), 20, .76, facecolor=INK if z else LIGHT, lw=0))
        ax.add_patch(Rectangle((-.8, -.6), 21.6, 41.2, fill=False, ec=INK, lw=1)); y = 40 - x; ax.plot([-1.5, 28], [y, y], color=INK, ls=":", lw=1.4, clip_on=False)
        ax.text(22, y / 2, f"入る\n{40 - x}行", va="center", fontsize=11.5); ax.text(22, (40 + y) / 2, f"次のページへ\n{x}行", va="center", fontsize=11.5)
        ax.set_xlim(-2, 33); ax.set_ylim(41.5, -1.5); ax.axis("off"); ax.set_title(f"高さ{x}行の図：{x}÷40＝{show(100 * x / 40, 0)}%", fontsize=12.5)
    fig.suptitle("図が1枚なら、説明の行がページの終わりの「高さと同じ行数」にあると送られる", y=.98)
    fig.legend(handles=[Patch(color=LIGHT, label="説明がここなら、同じページに入る"), Patch(color=INK, label="説明がここなら、次のページへ送られる")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .03)); save(fig, f"a{NO}_where_it_goes_next.png", "出典：作成者が置いた決まり。1ページ40行、図は1枚だけ", y=.02)

    # 図2：1枚だけのとき
    fig, ax = plt.subplots(figsize=(7.8, 4.7)); ax.plot([0, 22], [0, 55], color=GRAY, lw=2, label="式の値（高さ÷40行）"); ax.errorbar(HS, [z["counted_pct"] for z in t], yerr=[[z["counted_pct"] - z["low"] for z in t], [z["high"] - z["counted_pct"] for z in t]], fmt="o", color=INK, ms=4, lw=1.3, capsize=5, label="数えた値（文書20,000本）と95%の幅")
    for z in t: ax.annotate(f"{show(z['counted_pct'])}%", (z["height"], z["counted_pct"]), xytext=(-9, 6), textcoords="offset points", ha="right", fontsize=11)
    ax.set_xlim(0, 22); ax.set_ylim(0, 58); ax.set_xticks([0, *HS]); ax.set_xlabel("図の高さ（行）"); ax.set_ylabel("次のページへ送られる割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("図が1枚だけなら、送られる割合は高さに比例する（式どおり）")
    save(fig, f"a{NO}_one_figure.png", "出典：作成者が置いた架空の文書（乱数の種 3153）。文章600行、1ページ40行、図は1枚だけ")

    # 図3：ほかの図がまざるとき
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.9)); X = np.arange(6); ns = [1, 2, 5, 10, 20, 30]; o = [out["main"][k][0] for k in ("h8_pct", "h20_pct")]
    for nm, col, mk, ls, dx in (("先に流す", BLUE, "o", "-", -.05), ("止める", ORANGE, "s", "--", .05)):
        q = [z for z in m if z["rule"] == nm]
        X1 = X + dx * (X > 0)
        a1.plot(X1, [o[1]] + [z["h20_pct"] for z in q], ls, marker=mk, color=col, ms=7); a1.plot(X1, [o[0]] + [z["h8_pct"] for z in q], ls, marker=mk, color=col, ms=7, mfc="white")
        a2.plot(X1, [out["main"]["times"][0]] + [z["times"] for z in q], ls, marker=mk, color=col, ms=7, label=nm); a2.vlines(X[1:] + dx, [z["times_low"] for z in q], [z["times_high"] for z in q], color=INK, lw=1.4)
        a2.annotate(f"{show(q[-1]['times'], 2)}倍", (5 + dx, q[-1]["times"]), xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    a1.plot(0, o[1], "D", color=INK, ms=8, zorder=5); a1.plot(0, o[0], "D", color=INK, mfc="white", ms=8, zorder=5); a2.plot(0, out["main"]["times"][0], "D", color=INK, ms=8, zorder=5)
    for y in (20, 50): a1.axhline(y, color=GRAY, lw=1.8, zorder=0)
    a2.axhline(2.5, color=GRAY, lw=1.8, zorder=0); a1.set_ylim(0, 66); a2.set_ylim(0, 3.1); a1.set_ylabel("その1枚が離れる割合（%）"); a2.set_ylabel("高さ20行のとき÷8行のとき（倍）"); a1.set_title("離れる割合", fontsize=12); a2.set_title("倍率", fontsize=12)
    for ax in (a1, a2): ax.set_xticks(X, ns); ax.set_xlim(-.4, 5.75); ax.set_xlabel("文書の図の枚数（その1枚を入れて）")
    a1.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", label="高さ20行にしたとき"), Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="高さ8行にしたとき")], frameon=False, loc="upper left", ncol=2, fontsize=9.5, bbox_to_anchor=(0, 1.01))
    a2.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="文を先に流す"), Line2D([], [], color=ORANGE, marker="s", ls="--", label="図を入れるまで文を止める"), Line2D([], [], color=INK, marker="D", ls="", label="1枚だけ（どちらの決まりも同じ）"), Line2D([], [], color=GRAY, lw=1.8, label="1枚だけのときの式の値"), Line2D([], [], color=INK, lw=1.4, label="95%の幅")], frameon=False, loc="lower left", fontsize=9.5)
    fig.suptitle("ほかの図がまざると、先に流す決まりだけ、2.5倍より小さくなっていく（主な場）", y=.99); fig.tight_layout(); save(fig, f"a{NO}_mixed.png", SRC + "。1枚の高さだけを8行か20行に変えた")
    print(json.dumps({k: x for k, x in out.items() if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"]); print(*t, *m, *v, sep="\n")


if __name__ == "__main__":
    main()
