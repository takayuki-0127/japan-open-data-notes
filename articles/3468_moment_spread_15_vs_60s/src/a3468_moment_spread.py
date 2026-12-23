"""3468 1回平均10秒・割合25%の行動を「その瞬間にしていたか」で記録し、刻みを15秒から60秒に広げると、その日の本当の割合からのずれの振れは何倍になるのか？（行動の記録の刻み）

日ごとに、記録に出る割合から本当の割合を引いたずれを出し、2,000日のずれの標準偏差を刻みごとに比べる。
1回の長さ、割合、長さの形、見る時刻の決め方、作り直し5通りも比べる。長い日で成り立つ近い式の値と並べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, truth, marks, shown, is_on, mean_band, boot_band, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, DAYS, DAY, SEC, RES, DATA, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空の行動の記録（記事3468。乱数の種 3465）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
STEPS = (5, 15, 30, 60, 120)
BOUTS = (3, 10, 30, 60, 300)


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


def sd(x):
    return float(np.std(x, ddof=1))


def near_formula(bout, step, share=.25):
    """長い日で成り立つ近い式：ずれの標準偏差"""
    L = DAY / SEC; tau = 1 / (1 / bout + share / (bout * (1 - share))); r = np.exp(-step / tau)
    return np.sqrt(share * (1 - share) * (step / L * (1 + r) / (1 - r) - 2 * tau / L))


def pair_row(name, d15, d60, formula=None):
    b = boot_band(lambda x, y: sd(x) / sd(y), d60, d15)
    return {"name": name, "sd15_pt": 100 * sd(d15), "sd60_pt": 100 * sd(d60), "times": list(b), "near_formula_times": formula, "inside1_15_pct": pct(abs(d15) <= .01), "inside1_60_pct": pct(abs(d60) <= .01)}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows, spread = {}, {}
    for b in BOUTS:
        F = make_field(bout=b); T = truth(F); D = {s: shown(F, s, "moment") - T for s in STEPS}; n = "1回%d秒" % b
        rows[n] = pair_row(n, D[15], D[60], near_formula(b, 60) / near_formula(b, 15)); spread[b] = {"count_pt": {s: 100 * sd(D[s]) for s in STEPS}, "near_formula_pt": {s: 100 * near_formula(b, s) for s in STEPS}}
        rows[n].update({"times_30_over_15": sd(D[30]) / sd(D[15]), "times_60_over_30": sd(D[60]) / sd(D[30]), "true_sd_pt": 100 * sd(T)})
        if b == 10:
            d15, d60 = D[15], D[60]; out["plain_check"] = plain_check(F, (15, 60)); rng = np.random.default_rng([3468, 0]); free = {}
            out["mean_off_pt"] = {s: [100 * v for v in mean_band(D[s])] for s in (15, 60)}
            for s in (15, 60):
                k = DAY // (s * SEC); t = np.arange(k) * s * SEC + rng.integers(0, s * SEC, (DAYS, k)); free[s] = is_on(F, t).mean(1) - T
            rows["刻みの中のでたらめな時刻"] = pair_row("刻みの中のでたらめな時刻", free[15], free[60])
        del F
    out["main"] = rows["1回10秒"]
    out["unrelated_marks"] = {"sd15_pt": 100 * np.sqrt(.25 * .75 / 2400), "sd60_pt": 100 * np.sqrt(.25 * .75 / 600), "times": 2.0}
    for n, share, kw in (("割合10%", .1, {}), ("割合50%", .5, {}), ("長さが右に長い", .25, dict(rest_shape=("long", 1.2), bout_shape=("long", 1.2))), ("長さがほぼ同じ（±20%）", .25, dict(rest_shape=("even", .2), bout_shape=("even", .2)))):
        F = make_field(share=share, bout=10, **kw); T = truth(F)
        rows[n] = pair_row(n, shown(F, 15, "moment") - T, shown(F, 60, "moment") - T, None if kw else near_formula(10, 60, share) / near_formula(10, 15, share)); del F
    out["settings"] = list(rows.values()); out["by_step"] = spread; again = []
    for s in REMAKE:
        F = make_field(seed=s, bout=10); T = truth(F); a, b = [100 * sd(shown(F, k, "moment") - T) for k in (15, 60)]; again.append({"seed": s, "sd15_pt": a, "sd60_pt": b, "times": b / a}); del F
    out["remake"] = span(again)
    with open(RES / "a3468_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [{"name": r["name"], "sd15_pt": r["sd15_pt"], "sd60_pt": r["sd60_pt"], "times": r["times"][0], "low": r["times"][1], "high": r["times"][2], "near_formula_times": r["near_formula_times"] or "",
                                      "inside1_15_pct": r["inside1_15_pct"][0], "inside1_60_pct": r["inside1_60_pct"][0]} for r in rows.values()])
    write_csv(RES / "by_step.csv", [{"bout": b, "step": s, "sd_pt": spread[b]["count_pt"][s], "near_formula_pt": spread[b]["near_formula_pt"][s]} for b in BOUTS for s in STEPS])
    write_csv(RES / "remake.csv", again)
    write_csv(DATA / "per_day.csv", [{"day": d + 1, "off15_pt": 100 * d15[d], "off60_pt": 100 * d60[d]} for d in range(DAYS)])

    # 図1：刻みと振れ
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6)); ax = axes[0]; g = np.linspace(4, 125, 200)
    for b, m, l in ((3, "^", ":"), (10, "o", "-"), (60, "s", "--"), (300, "D", "-.")):
        ax.plot(g, [100 * near_formula(b, x) for x in g], color=GRAY, ls=l, lw=1.6); ax.plot(STEPS, [spread[b]["count_pt"][s] for s in STEPS], m, color=BLUE, mfc=BLUE if b == 10 else "white", ms=7)
        ax.text(127, spread[b]["count_pt"][120], "1回%d秒" % b, va="center", fontsize=9)
    ax.set_xlim(0, 148); ax.set_ylim(0, 2.8); ax.set_xticks(STEPS); ax.set_xlabel("刻み（秒）"); ax.set_ylabel("ずれの標準偏差（ポイント）"); ax.set_title("ずれの振れは、長い行動の方が小さい", fontsize=11.5)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="数えた値（塗りが1回平均10秒）"), Line2D([], [], color=GRAY, lw=1.6, label="近い式")], loc="upper left", frameon=False, fontsize=9)
    ax = axes[1]; ax.set_ylim(0, 5)
    for i, b in enumerate(BOUTS):
        bar(ax, i, rows["1回%d秒" % b]["times"], .6, 2, "倍", color=BLUE, edgecolor=BLUE); ax.plot([i - .38, i + .38], [rows["1回%d秒" % b]["near_formula_times"]] * 2, color=GRAY, lw=2.5)
    ax.axhline(2, color=GRAY, ls="--", lw=1.6); ax.set_xticks(range(5), ["%d秒" % b for b in BOUTS]); ax.set_xlabel("1回の長さの平均"); ax.set_ylabel("60秒の振れ÷15秒の振れ（倍）"); ax.set_title("広げたときの倍は、長い行動の方が大きい", fontsize=11.5)
    ax.legend(handles=[Patch(fc=BLUE, label="数えた値"), Line2D([], [], color=GRAY, lw=2.5, label="近い式"), Line2D([], [], color=GRAY, ls="--", lw=1.6, label="「2倍のはず」"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper left", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3468_by_step.png", SRC)

    # 図2：1日ごとのずれ
    fig, ax = plt.subplots(figsize=(9, 4.4)); bins = np.arange(-6, 6.01, .25)
    ax.hist(100 * d15, bins=bins, color=BLUE, alpha=.35); ax.hist(100 * d15, bins=bins, histtype="step", color=BLUE, lw=1.5); ax.hist(100 * d60, bins=bins, histtype="step", color=BLUE, lw=1.8, ls="--")
    for x in (-1, 1):
        ax.axvline(x, color=INK, ls=":", lw=1)
    ax.set_xlim(-6, 6); ax.set_xlabel("その日の本当の割合からのずれ（ポイント。0.25ポイントごと、点線が±1）"); ax.set_ylabel("日の数（2,000日のうち）"); ax.set_title("真ん中はどちらも0のまま、60秒では横に広がる（1回平均10秒）", fontsize=12)
    ax.legend(handles=[Patch(fc=BLUE, alpha=.35, ec=BLUE, label="刻み15秒"), Line2D([], [], color=BLUE, ls="--", lw=1.8, label="刻み60秒")], loc="upper right", frameon=False)
    save(fig, "a3468_daily_off.png", SRC)

    # 図3：条件を替えた倍
    fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_ylim(0, 4.6); names = ("1回10秒", "割合10%", "割合50%", "長さが右に長い", "長さがほぼ同じ（±20%）", "刻みの中のでたらめな時刻")
    for i, n in enumerate(names):
        bar(ax, i, rows[n]["times"], .6, 2, "倍", color=BLUE, edgecolor=BLUE)
    ax.axhline(2, color=GRAY, ls="--", lw=1.6); ax.set_xticks(range(6), ["主（割合25%）", "割合10%", "割合50%", "長さが\n右に長い", "長さがほぼ同じ\n（±20%）", "刻みの中の\nでたらめな時刻"]); ax.set_ylabel("60秒の振れ÷15秒の振れ（倍）")
    ax.set_title("1回平均10秒のまま、置き方を替えたとき（どの棒も2倍を超えた）", fontsize=12)
    ax.legend(handles=[Patch(fc=BLUE, label="数えた値"), Line2D([], [], color=GRAY, ls="--", lw=1.6, label="「2倍のはず」"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper right", ncol=3, frameon=False, fontsize=9)
    save(fig, "a3468_settings.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
