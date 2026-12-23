"""3465 1回平均10秒・割合25%の行動を60秒の刻みで「間に少しでもしたか」で記録すると、割合は本当の何倍に出て、1回の長さが日ごとに違うと、2日の多い少ないは何%で逆になるのか？（行動の記録の刻み）

前半：60秒ごとの記録に出る割合を、時間で計った割合と比べる。刻み、割合、1回の長さ、長さの形を替える。
後半：割合と1回の長さが日ごとに違う4,000日を2日ずつ組にし、本当は多かった日の方が少なく出る組を数える。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, truth, marks, shown, mean_band, ratio_band, q_inv, any_formula, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, DAY, SEC, RES, DATA, ORANGE, PURPLE, BLUE, GREEN, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空の行動の記録（記事3465。乱数の種 3465）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
plt.rcParams["hatch.linewidth"] = 1.0


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(v):
    """割合（%）と95%の幅。0と100で止める"""
    return [min(max(100 * a, 0.0), 100.0) for a in mean_band(v)]


def span(rows):
    """作り直し5通りの最小と最大"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def bar(ax, p, b, width, nd=1, unit="", up=0, **kw):
    """棒と95%の幅と値"""
    ax.bar(p, b[0], width, **{"linewidth": 1.2, **kw})
    ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[2] + ax.get_ylim()[1] * .015 + up, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def plain_check(F, steps, days=10):
    """別の作り：0.01秒ごとの列を1つずつ見て数え直し、食い違いの数を返す"""
    n = bad = 0; T = truth(F)[:days]; G = dict(F, begin=F["begin"][:days], stop=F["stop"][:days])
    M = {(st, w): marks(G, st, w) for st in steps for w in ("any", "whole", "moment")}
    for r in range(days):
        x = np.zeros(DAY + 1, bool)
        for b, s in zip(G["begin"][r], G["stop"][r]):
            x[max(b, 0):max(s, 0)] = True
        n += 1; bad += int(T[r] != x[:DAY].mean())
        for st in steps:
            w = x[:DAY].reshape(-1, st * SEC)
            for way, v in (("any", w.any(1)), ("whole", w.all(1)), ("moment", x[st * SEC::st * SEC])):
                n += 1; bad += int(not np.array_equal(M[st, way][r], v))
    return {"days": days, "compared": n, "mismatch": bad}


def one_row(name, step, share, bout, kw):
    """1つの置き方の、出る割合・倍・式の値"""
    F = make_field(share=share, bout=bout, **kw); a, T = shown(F, step, "any"), truth(F)
    return {"name": name, "step": step, "share_pct": 100 * share, "bout": bout, "true_pct": 100 * T.mean(), "shown_pct": pct(a), "times": list(ratio_band(a, T)),
            "formula_pct": None if kw else 100 * any_formula(share, bout, step)}


def day_lengths(seed, lo=5., hi=20., days=4000, share=.25, spread=.06, step=60, way="any"):
    """割合と1回の長さの平均が日ごとに違う場。長さの近い日を100日ずつまとめて作る（1回の長さはその組の真ん中）"""
    rng = np.random.default_rng([seed, 0, 7]); L = np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * rng.random(days))
    p = np.clip(share + spread * rng.standard_normal(days), .05, .6); T, X, B = np.zeros(days), np.zeros(days), np.zeros(days)
    for k, i in enumerate(np.array_split(np.argsort(L), 40)):
        B[i] = float(np.median(L[i])); F = make_field(seed=seed, days=len(i), share=p[i], bout=float(B[i[0]]), who=100 + k)
        T[i] = truth(F); X[i] = shown(F, step, way)
    return T, X, B


def pairs(T, X, step):
    """前の半分と後の半分を1日ずつ組にする。逆の組、同じ数の組、本当の差（後−前）の向き"""
    n = len(T) // 2; a = T[:n] - T[n:]; b = np.rint((X[:n] - X[n:]) * (DAY // (step * SEC)))
    return a * b < 0, (b == 0) & (a != 0), a


def swap_row(name, seed=FIELD_SEED, step=60, **kw):
    T, X, B = day_lengths(seed, step=step, **kw); r, e, a = pairs(T, X, step); n = len(r); d = B[:n] - B[n:]
    out = {"name": name, "step": step, "swapped_pct": pct(r), "same_count_pct": 100 * e.mean(), "true_sd_pt": 100 * T.std(ddof=1), "shown_sd_pt": 100 * X.std(ddof=1),
           "gap_swapped_pt": 100 * abs(a[r]).mean(), "gap_other_pt": 100 * abs(a[~r]).mean()}
    if kw.get("lo", 5.) != kw.get("hi", 20.):      # 本当は少なかった日の方が、1回の長さが短かった組の割合（長さの組が違う組だけで数える）
        f = a * d > 0; out["swapped_less_day_shorter_pct"] = 100 * f[r & (d != 0)].mean(); out["other_less_day_shorter_pct"] = 100 * f[~r & (d != 0)].mean()
    return out, (T, X, B, r)


def near_swap(lo, hi, step=60, spread=.06, n=400_000):
    """近い式：1日ごとの本当の割合と「していた」の数の、平均・散らばり・いっしょに動く分を式で出し、左右対称の山の形と見て2日ずつ比べたときの逆の組（%）。
    日ごとの割合と1回の長さは、場と同じ決まりで40万組引く（行動そのものは作らない）"""
    rng = np.random.default_rng([3465, 0, 9]); N = DAY // (step * SEC); D = DAY / SEC; day = []
    for _ in range(2):
        L = np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * rng.random(n)); p = np.clip(.25 + spread * rng.standard_normal(n), .05, .6); tau = L * (1 - p); e = np.exp(-step * p / (L * (1 - p))); none = (1 - p) * e
        vt = 2 * p * (1 - p) * tau / D; vx = (none * (1 - none) + 2 * (1 - p) * p * e * e / (1 - np.exp(-step / tau))) / N; c = none * p * (step + 2 * tau) / D; a, b = rng.standard_normal((2, n))
        day.append((p + np.sqrt(vt) * a, np.rint(N * (1 - none + c / np.sqrt(vt) * a + np.sqrt(np.maximum(vx - c * c / vt, 0)) * b))))
    (t, x), (u, y) = day; return 100 * ((t - u) * (x - y) < 0).mean()


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    # ---- 前半 ----
    F = make_field(bout=10); T, a = truth(F), shown(F, 60, "any"); back = 1 - (1 - a) / np.exp(-60 / 30)
    out["plain_check"] = plain_check(F, (15, 60))
    G = make_field(bout=60); back60 = 1 - (1 - shown(G, 60, "any")) / np.exp(-60 / 30); del G
    out["main"] = {"true_pct": 100 * T.mean(), "shown_pct": pct(a), "times": list(ratio_band(a, T)), "formula_pct": 100 * any_formula(.25, 10, 60),
                   "day_min_pct": 100 * a.min(), "day_max_pct": 100 * a.max(), "day_times_min": (a / T).min(), "day_times_max": (a / T).max(),
                   "three_ways_pct": {w: pct(shown(F, 60, w)) for w in ("any", "moment", "whole")},
                   "divide_by_formula": {"bout10_mean_pct": 100 * back.mean(), "bout10_sd_pt": 100 * back.std(ddof=1), "bout10_below0_days_pct": 100 * (back < 0).mean(),
                                         "bout60_mean_pct": 100 * back60.mean(), "bout60_below0_days_pct": 100 * (back60 < 0).mean()}}
    five = 30_000; sample = {"begin": F["begin"][0], "stop": F["stop"][0], "marks": {w: marks(F, 60, w)[0, :5] for w in ("any", "whole", "moment")}}
    i = (sample["stop"] > 0) & (sample["begin"] < five); sample["bars"] = [(max(b, 0) / SEC, min(s, five) / SEC) for b, s in zip(sample["begin"][i], sample["stop"][i])]
    out["sample_first5min"] = {"on_seconds": sum(s - b for b, s in sample["bars"]), "true_pct": 100 * sum(s - b for b, s in sample["bars"]) / 300,
                               "marks": {w: [int(v) for v in m] for w, m in sample["marks"].items()}}
    write_csv(DATA / "sample_first5min.csv", [{"begin_sec": b, "stop_sec": s} for b, s in sample["bars"]])
    del F
    cond = [("主", 60, .25, 10, {})] + [("刻み%d秒" % s, s, .25, 10, {}) for s in (15, 30, 120)] + [("割合%d%%" % (100 * p + .5), 60, p, 10, {}) for p in (.05, .1, .5, .75)]
    cond += [("1回%d秒" % b, 60, .25, b, {}) for b in (3, 30, 60, 300, 600)]
    cond += [("していない間がどれも30秒", 60, .25, 10, dict(rest_shape=("even", 0))), ("していない間が右に長い", 60, .25, 10, dict(rest_shape=("long", 1.2))),
             ("1回がどれも10秒", 60, .25, 10, dict(bout_shape=("even", 0))), ("1回が右に長い", 60, .25, 10, dict(bout_shape=("long", 1.2)))]
    rows = [one_row(*c) for c in cond]; out["conditions"] = rows; R = {r["name"]: r for r in rows}
    # ---- 後半 ----
    same, vary = dict(lo=10, hi=10), {}; W = {}; keep = None
    for nm, kw in [("5〜20秒・刻み%d" % s, dict(step=s)) for s in (15, 30, 60, 120)] + [("10秒・刻み%d" % s, dict(same, step=s)) for s in (15, 30, 60, 120)] + [
            ("8〜12.5秒", dict(lo=8, hi=12.5)), ("2.5〜40秒", dict(lo=2.5, hi=40)), ("300〜1200秒", dict(lo=300, hi=1200)), ("5〜20秒・その瞬間", dict(way="moment")),
            ("5〜20秒・違い3", dict(spread=.03)), ("5〜20秒・違い10", dict(spread=.1)), ("5〜20秒・違い0", dict(spread=0)), ("10秒・違い0", dict(same, spread=0))]:
        W[nm], raw = swap_row(nm, **kw)
        if nm == "5〜20秒・刻み60":
            keep = raw
        if nm == "10秒・刻み60":
            keep10 = raw
    out["swap"] = list(W.values())
    out["near_swap_pct"] = {"5〜20秒": {s: near_swap(5, 20, s) for s in (15, 30, 60, 120)}, "10秒": {s: near_swap(10, 10, s) for s in (15, 30, 60, 120)}, "8〜12.5秒": near_swap(8, 12.5), "2.5〜40秒": near_swap(2.5, 40), "300〜1200秒": near_swap(300, 1200),
                            "5〜20秒・違い3": near_swap(5, 20, spread=.03), "5〜20秒・違い10": near_swap(5, 20, spread=.1), "5〜20秒・違い0": near_swap(5, 20, spread=0), "10秒・違い0": near_swap(10, 10, spread=0)}
    bad = sum(int(keep[3][j] != ((keep[0][j] > keep[0][2000 + j] and round(600 * keep[1][j]) < round(600 * keep[1][2000 + j])) or
                                (keep[0][j] < keep[0][2000 + j] and round(600 * keep[1][j]) > round(600 * keep[1][2000 + j])))) for j in range(2000))
    out["plain_check_pairs"] = {"pairs": 2000, "mismatch": bad}
    again = []
    for s in REMAKE:
        F = make_field(seed=s, bout=10); x, T = shown(F, 60, "any"), truth(F); del F
        again.append({"seed": s, "shown_pct": 100 * x.mean(), "times": x.mean() / T.mean(), "swapped_vary_pct": swap_row("", s)[0]["swapped_pct"][0], "swapped_same_pct": swap_row("", s, **same)[0]["swapped_pct"][0]})
    out["remake"] = span(again)
    F = make_field(bout=10, days=4000); r, e, _ = pairs(truth(F), shown(F, 60, "any"), 60); del F      # 同じ置き方を、日をまとめずに作った場
    out["same_share_same_length"] = {"grouped_pct": W["10秒・違い0"]["swapped_pct"], "not_grouped_pct": pct(r),
                                     "grouped_remake_pct": span([{"v": swap_row("", s, spread=0, **same)[0]["swapped_pct"][0]} for s in REMAKE])["v"]}
    with open(RES / "a3465_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "conditions.csv", [{**{k: r[k] for k in ("name", "step", "share_pct", "bout", "true_pct")}, "shown_pct": r["shown_pct"][0], "low": r["shown_pct"][1], "high": r["shown_pct"][2],
                                        "times": r["times"][0], "formula_pct": "" if r["formula_pct"] is None else r["formula_pct"]} for r in rows])
    write_csv(RES / "swap.csv", [{"name": w["name"], "step": w["step"], "swapped_pct": w["swapped_pct"][0], "low": w["swapped_pct"][1], "high": w["swapped_pct"][2], "same_count_pct": w["same_count_pct"]} for w in W.values()])
    write_csv(RES / "remake.csv", again)
    write_csv(DATA / "pairs.csv", [{"pair": j + 1, "true1_pct": 100 * keep[0][j], "shown1_pct": 100 * keep[1][j], "bout1": keep[2][j], "true2_pct": 100 * keep[0][2000 + j],
                                    "shown2_pct": 100 * keep[1][2000 + j], "bout2": keep[2][2000 + j], "swapped": int(keep[3][j])} for j in range(2000)])

    # 図1：1日目の始めの5分
    fig, ax = plt.subplots(figsize=(10, 3.7)); ax.set_xlim(0, 301); ax.set_ylim(-.1, 4)
    for b, s in sample["bars"]:
        ax.add_patch(plt.Rectangle((b, 3.1), s - b, .7, fc=LIGHT, ec=INK, lw=.6))
    names = [("any", ORANGE, "間に少しでもしたか"), ("whole", PURPLE, "間ずっとしていたか"), ("moment", BLUE, "その瞬間にしていたか")]
    for j, (w, c, _) in enumerate(names):
        for k, on in enumerate(sample["marks"][w]):
            ax.add_patch(plt.Rectangle((60 * k + 1.5, 2.1 - j), 57, .7, fc=c if on else "white", ec=c, lw=1.2))
            ax.text(60 * k + 30, 2.45 - j, "していた" if on else "していない", ha="center", va="center", fontsize=9, color="white" if on else INK)
    for k in range(1, 6):
        ax.axvline(60 * k, color=INK, lw=.8, ls=":")
    ax.set_yticks([3.45, 2.45, 1.45, .45], ["していた時間"] + [n for _, _, n in names]); ax.set_xticks(range(0, 301, 60)); ax.set_xlabel("記録の始まりからの秒（点線が60秒ごとの合図）")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title("同じ5分でも、付け方で「していた」の数が変わる（1日目の始めの5分、1回平均10秒）", fontsize=12)
    save(fig, "a3465_first5min.png", SRC)

    # 図2：刻み・1回の長さ・割合
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, names, xs, grid, fn, lab in ((axes[0], ("刻み15秒", "刻み30秒", "主", "刻み120秒"), (15, 30, 60, 120), np.linspace(5, 125, 200), lambda g: any_formula(.25, 10, g), "刻み（秒。1回平均10秒・割合25%）"),
                                         (axes[1], ("1回3秒", "主", "1回30秒", "1回60秒", "1回300秒", "1回600秒"), (3, 10, 30, 60, 300, 600), np.geomspace(2.5, 700, 200), lambda g: any_formula(.25, g, 60), "1回の長さの平均（秒。刻み60秒・割合25%）")):
        ax.plot(grid, 100 * fn(grid), color=GRAY, lw=2); ax.axhline(25, color=GREEN, lw=2)
        ax.plot(xs, [R[n]["shown_pct"][0] for n in names], "o", color=ORANGE, ms=8)
        for x, n in zip(xs, names):
            dx, dy, ha = (8, -13, "left") if ax is axes[0] else (0, -17, "center") if x < 30 else (6, 5, "left") if x < 300 else (0, 8, "center")
            ax.annotate(show(R[n]["shown_pct"][0]), (x, R[n]["shown_pct"][0]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9)
        ax.set_ylim(0, 112); ax.set_xlabel(lab); ax.set_ylabel("割合（%）")
    axes[1].set_xscale("log"); axes[1].set_xticks([3, 10, 30, 60, 300, 600], ["3", "10", "30", "60", "300", "600"]); axes[1].minorticks_off(); axes[0].set_xticks([15, 30, 60, 120])
    ax = axes[2]; ax.set_ylim(0, 7.2)
    for i, n in enumerate(("割合5%", "割合10%", "主", "割合50%", "割合75%")):
        bar(ax, i, R[n]["times"], .62, 2, "倍", color=ORANGE)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(range(5), ["5%", "10%", "25%", "50%", "75%"]); ax.set_xlabel("置いた割合（刻み60秒・1回平均10秒）"); ax.set_ylabel("出る割合÷本当の割合（倍）", labelpad=9)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, label="間に少しでもしたか（数えた値）"), Line2D([], [], color=GRAY, lw=2, label="式の値"), Line2D([], [], color=GREEN, lw=2, label="本当の割合（置いた25%）"),
                        Line2D([], [], color=INK, ls=":", lw=1, label="1倍")], loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, .95))
    fig.suptitle("多く出る大きさは、刻み・1回の長さ・割合のどれを替えても動く", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3465_conditions.png", SRC)

    # 図3：逆になる組
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, gridspec_kw={"width_ratios": [4, 5]}); h = dict(facecolor="white", edgecolor=ORANGE, hatch="///"); ax = axes[0]; ax.set_ylim(0, 58)
    for i, s in enumerate((15, 30, 60, 120)):
        bar(ax, i - .2, W["10秒・刻み%d" % s]["swapped_pct"], .37, color=ORANGE, edgecolor=ORANGE); bar(ax, i + .2, W["5〜20秒・刻み%d" % s]["swapped_pct"], .37, **h)
    ax.set_xticks(range(4), ["15秒", "30秒", "60秒", "120秒"]); ax.set_xlabel("刻み"); ax.set_ylabel("多い少ないが逆に出る組（%、2,000組）"); ax.set_title("刻みを替える", fontsize=11.5)
    ax = axes[1]; ax.set_title("刻み60秒で、1回の長さの違いを替える", fontsize=11.5)
    for i, (n, kw) in enumerate((("10秒・刻み60", dict(color=ORANGE, edgecolor=ORANGE)), ("8〜12.5秒", h), ("5〜20秒・刻み60", h), ("2.5〜40秒", h), ("300〜1200秒", h), ("5〜20秒・その瞬間", dict(facecolor="white", edgecolor=BLUE, hatch="///")))):
        bar(ax, i, W[n]["swapped_pct"], .62, **kw)
    ax.set_xticks(range(6), ["どの日も\n10秒", "8〜\n12.5秒", "5〜\n20秒", "2.5〜\n40秒", "300〜\n1,200秒", "5〜20秒・\nその瞬間"]); ax.axhline(50, color=INK, ls=":", lw=1); axes[0].axhline(50, color=INK, ls=":", lw=1)
    fig.legend(handles=[Patch(fc=ORANGE, ec=ORANGE, label="少しでも・長さがどの日も10秒"), Patch(label="少しでも・長さが日ごとに違う", **h), Patch(fc="white", ec=BLUE, hatch="///", label="その瞬間・長さが日ごとに違う"), Line2D([], [], color=INK, lw=1, label="95%の幅"), Line2D([], [], color=INK, ls=":", lw=1, label="半々（50%）")],
               loc="upper center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, .95))
    fig.suptitle("1回の長さが日ごとに違うと、2日の多い少ないが逆に出やすい（長い行動ではほとんど逆にならない）", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3465_swapped_pairs.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
