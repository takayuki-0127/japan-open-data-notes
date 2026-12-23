"""3466 1回平均60秒・割合25%の行動を「ずっとしていたか」で記録すると、刻みが15秒と60秒とで出る割合は何%と何%で、式で戻した値が本当の±2ポイントに入る日は何%ずつなのか？（行動の記録の刻み）

前半：刻みの始めから終わりまで切れ目なくしていたときだけ付ける記録の割合を、刻みと長さの形を替えて数える。
後半：1回の長さの平均を知っているとして式で戻し、その日の本当の割合から±2ポイントに入る日を数える。いつも「25%」と答えたときと並べる。
"""
import json, time
from math import erf, sqrt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, truth, marks, shown, on_before, mean_band, gap_band, ratio_band, whole_formula, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, DAY, SEC, RES, DATA, ORANGE, PURPLE, GREEN, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空の行動の記録（記事3466。乱数の種 3465）"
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


def one_row(name, F, step, share=.25, bout=60, plain=True):
    a, T = shown(F, step, "whole"), truth(F)
    return {"name": name, "step": step, "true_pct": 100 * T.mean(), "shown_pct": pct(a), "times": list(ratio_band(a, T)), "formula_pct": 100 * whole_formula(share, bout, step) if plain else None}


def part_marks(F, step, cut):
    """刻みの cut 割以上していれば「していた」と付ける記録の、日ごとの割合"""
    t = np.arange(DAY // (step * SEC) + 1) * step * SEC
    return (np.diff(on_before(F, t), axis=1) >= cut * step * SEC).mean(1)


def near_back(step, bout=60, share=.25, near=.02):
    """近い式：戻した値と本当の割合のずれの標準偏差（ポイント）と、ずれを左右対称の山の形と見たときの±near に入る日（%）。同じ形で、いつも「25%」のときも出す"""
    n = DAY / SEC / step; q = np.exp(-step / bout); tau = bout * (1 - share); r = np.exp(-step / tau); D = DAY / SEC; v = share * (1 - share)
    true = 2 * v * tau / D; back = (share * (1 - share * q) / q + 2 * v / (1 - r)) / n - 2 * v * (step + 2 * tau) / D + true
    return {"step": step, "off_sd_pt": 100 * sqrt(back), "inside_pct": 100 * erf(near / sqrt(2 * back)), "always25_sd_pt": 100 * sqrt(true), "always25_inside_pct": 100 * erf(near / sqrt(2 * true))}


def shape_formula(shape, bout, step, share=.25):
    """長さの形を替えたときの、ずっとしていた割合：1秒あたりの回数×（1回の長さが刻みを越えた分の平均）。長さの形を細かく区切って足す"""
    u = (np.arange(2_000_000) + .5) / 2_000_000
    if shape[0] == "even":
        x = bout * (1 + shape[1] * (2 * u - 1))
    else:                                       # 右に長い形：対数の値を細かく区切り、山の高さを重みにする
        z = 24 * u - 12; w = np.exp(-z * z / 2); x = bout * np.exp(shape[1] * z - shape[1] ** 2 / 2); return 100 * share / bout * float((np.maximum(x - step, 0) * w).sum() / w.sum())
    return 100 * share / bout * float(np.maximum(x - step, 0).mean())


def back_row(name, F, step, bout=60, near=.02, way="whole"):
    """式で戻した値（その瞬間の記録は戻さない）と本当の割合のずれ"""
    T, x = truth(F), shown(F, step, way); v = x / np.exp(-step / bout) if way == "whole" else x; e = v - T
    return {"name": name, "step": step, "used_bout": bout if way == "whole" else None, "near_pt": 100 * near, "inside_pct": pct(abs(e) <= near), "back_mean_pct": 100 * v.mean(),
            "true_mean_pct": 100 * T.mean(), "off_mean_pt": [100 * u for u in mean_band(e)], "off_sd_pt": 100 * e.std(ddof=1)}, e


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(bout=60); T = truth(F)
    out["plain_check"] = plain_check(F, (15, 60))
    # ---- 前半 ----
    steps = (5, 15, 30, 60, 120, 300); a, b = shown(F, 15, "whole"), shown(F, 60, "whole")
    out["by_step"] = [one_row("主", F, s) for s in steps]
    out["main"] = {"drop_pt": [100 * v for v in gap_band(a, b)], "times_60_over_15": list(ratio_band(b, a)), "any_pct": {s: pct(shown(F, s, "any")) for s in (15, 60)}, "one_mark_back_pt_60": 100 / 600 / np.exp(-1),
                   "marks_per_day": {s: shown(F, s, "whole").mean() * DAY / SEC / s for s in (15, 60)}}
    rows = [one_row("主", F, 15), one_row("主", F, 60)]; curves = {}; keep = {}
    out["part_marks"] = [{"name": "刻みの%d割以上" % (10 * c), "step": s, "shown_pct": pct(part_marks(F, s, c))} for c in (.9, .5) for s in (15, 60)]
    five = 30_000; i = (F["stop"][0] > 0) & (F["begin"][0] < five); bars = [(max(x, 0) / SEC, min(y, five) / SEC) for x, y in zip(F["begin"][0][i], F["stop"][0][i])]
    pic = {15: marks(F, 15, "whole")[0, :20], 60: marks(F, 60, "whole")[0, :5]}
    write_csv(DATA / "sample_first5min.csv", [{"begin_sec": x, "stop_sec": y} for x, y in bars])
    out["sample_first5min"] = {"on_seconds": sum(y - x for x, y in bars), "marks15": int(pic[15].sum()), "marks60": int(pic[60].sum())}
    out["shape_formula_pct"] = {n: {s: shape_formula(sh, 60, s) for s in (15, 60)} for n, sh in (("1回がどれも60秒", ("even", 0)), ("1回60秒±50%", ("even", .5)), ("1回が右に長い", ("long", 1.2)))}
    # ---- 後半 ----
    out["near_back"] = {"1回%d秒" % b: [near_back(s, b) for s in st] for b, st in ((60, (5, 15, 30, 60, 120)), (10, (15,)), (30, (15, 60)), (300, (15, 60)), (600, (15, 60)))}
    B = {}; off = {}
    for s in (5, 15, 30, 60, 120):
        B["主", s], off[s] = back_row("主", F, s)
    for s in (15, 60):
        for nr in (.01, .03):
            B["±%d" % (100 * nr), s] = back_row("主", F, s, near=nr)[0]
        for w in (50, 70):
            B["%d秒と置く" % w, s] = back_row("%d秒と置いて戻す" % w, F, s, w)[0]
        B["その瞬間", s] = back_row("その瞬間（戻さない）", F, s, way="moment")[0]
    out["always25"] = {"inside2_pct": pct(abs(T - .25) <= .02), "inside1_pct": pct(abs(T - .25) <= .01), "inside3_pct": pct(abs(T - .25) <= .03), "true_sd_pt": 100 * T.std(ddof=1),
                       "minus_back60_pt": [100 * v for v in gap_band(abs(T - .25) <= .02, abs(off[60]) <= .02)], "closer_than_back60_days_pct": pct(abs(T - .25) < abs(off[60]))}
    write_csv(DATA / "per_day.csv", [{"day": d + 1, "true_pct": 100 * T[d], "whole15_pct": 100 * a[d], "whole60_pct": 100 * b[d], "off15_pt": 100 * off[15][d], "off60_pt": 100 * off[60][d]} for d in range(len(T))])
    del F
    for nm, share, bout, kw in (("1回10秒", .25, 10, {}), ("1回30秒", .25, 30, {}), ("1回300秒", .25, 300, {}), ("1回600秒", .25, 600, {}), ("1回がどれも60秒", .25, 60, dict(bout_shape=("even", 0))), ("1回60秒±50%", .25, 60, dict(bout_shape=("even", .5))),
                                ("1回が右に長い", .25, 60, dict(bout_shape=("long", 1.2))), ("していない間が右に長い", .25, 60, dict(rest_shape=("long", 1.2))), ("割合50%", .5, 60, {}), ("割合75%", .75, 60, {})):
        G = make_field(share=share, bout=bout, **kw)
        for s in (15, 60):
            rows.append(one_row(nm, G, s, share, bout, not kw))
            if "割合" not in nm and "していない間" not in nm:
                B[nm, s] = back_row(nm, G, s, bout)[0]
        if nm in ("1回がどれも60秒", "1回が右に長い"):
            curves[nm] = [100 * shown(G, s, "whole").mean() for s in steps]
        if share == .25 and not kw:
            keep[nm] = pct(abs(truth(G) - .25) <= .02)
        del G
    out["conditions"] = rows; out["back"] = list(B.values()); out["always25_other_bout_pct"] = keep; out["curves_pct"] = {"steps": steps, **curves}
    again = []
    for s in REMAKE:
        F = make_field(seed=s, bout=60); T5 = truth(F); r = {"seed": s}
        for k in (15, 60):
            r["whole%d_pct" % k] = 100 * shown(F, k, "whole").mean(); r["inside%d_pct" % k] = back_row("", F, k)[0]["inside_pct"][0]
        r["always25_inside_pct"] = 100 * (abs(T5 - .25) <= .02).mean(); again.append(r); del F
    out["remake"] = span(again)
    with open(RES / "a3466_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "conditions.csv", [{"name": r["name"], "step": r["step"], "true_pct": r["true_pct"], "shown_pct": r["shown_pct"][0], "low": r["shown_pct"][1], "high": r["shown_pct"][2],
                                        "formula_pct": "" if r["formula_pct"] is None else r["formula_pct"]} for r in rows])
    write_csv(RES / "back.csv", [{"name": r["name"], "step": r["step"], "used_bout": r["used_bout"] or "", "near_pt": r["near_pt"], "inside_pct": r["inside_pct"][0], "low": r["inside_pct"][1], "high": r["inside_pct"][2],
                                  "back_mean_pct": r["back_mean_pct"], "off_sd_pt": r["off_sd_pt"]} for r in B.values()])
    write_csv(RES / "remake.csv", again)

    # 図1：1日目の始めの5分と、刻みごとの割合
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [6, 5]}); ax = axes[0]; ax.set_xlim(0, 301); ax.set_ylim(-.1, 3.1)
    for x, y in bars:
        ax.add_patch(plt.Rectangle((x, 2.1), y - x, .7, fc=LIGHT, ec=INK, lw=.6))
    for row, s in ((1.1, 15), (.1, 60)):
        for k, on in enumerate(pic[s]):
            ax.add_patch(plt.Rectangle((s * k + 1, row), s - 2, .7, fc=PURPLE if on else "white", ec=PURPLE, lw=1.1))
    ax.set_yticks([2.45, 1.45, .45], ["していた\n時間", "刻み15秒", "刻み60秒"]); ax.set_xticks(range(0, 301, 60)); ax.set_xlabel("記録の始まりからの秒（1日目の始めの5分）"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title("刻みの始めから終わりまで切れ目がないときだけ付く", fontsize=11.5)
    ax.legend(handles=[Patch(fc=LIGHT, ec=INK, label="していた時間"), Patch(fc=PURPLE, label="ずっとしていた"), Patch(fc="white", ec=PURPLE, label="付かない")], loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False, fontsize=9)
    ax = axes[1]; g = np.linspace(3, 300, 300); ax.plot(g, 100 * whole_formula(.25, 60, g), color=GRAY, lw=3); ax.axhline(25, color=GREEN, lw=2)
    ax.plot(steps, [r["shown_pct"][0] for r in out["by_step"]], "o", color=PURPLE, ms=7)
    ax.plot(steps, curves["1回がどれも60秒"], "s--", color=PURPLE, mfc="white", ms=6, lw=1.3); ax.plot(steps, curves["1回が右に長い"], "^:", color=PURPLE, mfc="white", ms=7, lw=1.5)
    ax.set_ylim(0, 30); ax.set_xlim(0, 305); ax.set_xticks([5, 15, 30, 60, 120, 300], ["5", "", "30", "60", "120", "300"]); ax.set_xlabel("刻み（秒。15秒の目盛りは文字を省いた）"); ax.set_ylabel("出る割合（%）")
    ax.set_title("平均が同じ60秒でも、長さの形で60秒の値は分かれる", fontsize=11.5)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PURPLE, label="短いほど多い長さ（主）"), Line2D([], [], color=GRAY, lw=3, label="式の値（主）"), Line2D([], [], marker="s", ls="--", color=PURPLE, mfc="white", label="どれも60秒"),
                       Line2D([], [], marker="^", ls=":", color=PURPLE, mfc="white", label="右に長い"), Line2D([], [], color=GREEN, lw=2, label="本当の割合（置いた25%）")], loc="upper right", bbox_to_anchor=(1, .8), frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3466_by_step.png", SRC)

    # 図2：条件ごとの15秒と60秒
    fig, ax = plt.subplots(figsize=(11.5, 4.5)); names = ("主", "1回10秒", "1回30秒", "1回600秒", "1回がどれも60秒", "1回60秒±50%", "1回が右に長い", "していない間が右に長い"); P = {(r["name"], r["step"]): r for r in rows}; ax.set_ylim(0, 31)
    for i, n in enumerate(names):
        bar(ax, i - .2, P[n, 15]["shown_pct"], .37, up=.6 if n == "1回600秒" else 0, color=PURPLE, edgecolor=PURPLE); q = P[n, 60]["shown_pct"]; bar(ax, i + .2, q, .37, 3 if q[0] < .01 else 2 if q[0] < 1 else 1, facecolor="white", edgecolor=PURPLE, hatch="///")
    ax.axhline(25, color=GREEN, lw=2, zorder=0); ax.set_xticks(range(len(names)), ["1回平均\n60秒（主）", "1回平均\n10秒", "1回平均\n30秒", "1回平均\n600秒", "1回がどれも\n60秒", "1回60秒\n±50%", "1回が\n右に長い", "していない間が\n右に長い"], fontsize=9.5)
    ax.set_ylabel("「ずっとしていたか」で出る割合（%）"); ax.set_title("1回600秒ならほとんど下がらず、どれも60秒なら60秒の刻みでほぼ消える", fontsize=12, pad=28)
    ax.legend(handles=[Patch(fc=PURPLE, label="刻み15秒"), Patch(fc="white", ec=PURPLE, hatch="///", label="刻み60秒"), Line2D([], [], color=GREEN, lw=2, label="本当の割合（置いた25%）"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, frameon=False, fontsize=9)
    save(fig, "a3466_conditions.png", SRC)

    # 図3：戻した値
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [5, 7]}); ax = axes[0]; bins = np.arange(-10, 10.01, .5)
    ax.hist(100 * off[15], bins=bins, histtype="step", color=PURPLE, lw=1.8); ax.hist(100 * off[60], bins=bins, histtype="step", color=PURPLE, lw=1.8, ls="--"); ax.hist(100 * (.25 - T), bins=bins, histtype="step", color=GRAY, lw=1.8)
    for x in (-2, 2):
        ax.axvline(x, color=INK, ls=":", lw=1)
    ax.set_xlim(-10, 10); ax.set_xlabel("その日の本当の割合からのずれ（ポイント。点線が±2）"); ax.set_ylabel("日の数（2,000日のうち、0.5ポイントごと）"); ax.set_title("平均は合っても、60秒では1日ずつが散らばる", fontsize=11.5)
    ax.legend(handles=[Line2D([], [], color=PURPLE, lw=1.8, label="15秒を戻した値"), Line2D([], [], color=PURPLE, lw=1.8, ls="--", label="60秒を戻した値"), Line2D([], [], color=GRAY, lw=1.8, label="いつも「25%」")], loc="upper right", frameon=False, fontsize=9)
    ax = axes[1]; ax.set_ylim(0, 122); w = dict(facecolor="white", edgecolor=PURPLE)
    items = [(B["主", s]["inside_pct"], w, "%d秒" % s) for s in (5, 15, 30, 60, 120)] + [(out["always25"]["inside2_pct"], dict(color=GRAY), "いつも\n「25%」"), (B["1回600秒", 60]["inside_pct"], w, "1回600秒\n刻み60秒"), (B["1回が右に長い", 60]["inside_pct"], w, "右に長い\n刻み60秒"), (B["50秒と置く", 60]["inside_pct"], w, "50秒と置く\n刻み60秒")]
    for i, (v, kw, _) in enumerate(items):
        bar(ax, i + .5 * (i > 4) + .5 * (i > 5), v, .66, 2, **kw)
    ax.plot([-.5, 6], [out["always25"]["inside2_pct"][0]] * 2, color=GRAY, ls="--", lw=1.2, zorder=0)
    ax.set_xticks([i + .5 * (i > 4) + .5 * (i > 5) for i in range(len(items))], [t for _, _, t in items], fontsize=9); ax.set_ylabel("本当の±2ポイントに入る日（%）"); ax.set_title("1回平均60秒の場では、60秒で戻した値は「25%」より入る日が少ない", fontsize=11.5)
    ax.text(2, -.075, "刻み（1回平均60秒）", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
    ax.legend(handles=[Patch(label="式で戻した値", **w), Patch(fc=GRAY, label="いつも「25%」"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3466_put_back.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
