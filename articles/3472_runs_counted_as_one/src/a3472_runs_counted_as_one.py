"""3472 30秒ごとの「少しでもしたか」の記録で「していた」が続く所を1回と数えると、1回10秒と60秒の行動の回数は本当の何分の1になり、いちばん長い1回は本当の何倍の長さに出るのか？（行動の記録の刻み）

前半は、続く所の数と本当の回数を比べ、式の値と並べる。後半は、1日の中でいちばん長く続いた所の長さを、本当の最長の1回と比べる。
刻み、記録の仕方、1回の長さ、付け間違い、していない間の形、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, marks, mean_band, ratio_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, DAY, DAYS, SEC, TAIL, RES, DATA, ORANGE, BLUE, PURPLE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の行動の記録（記事3472。乱数の種 3465）"
SRC_SLIP = "出典：作成者が置いた架空の行動の記録（記事3472。乱数の種 3465、付け間違いは 3472）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
STEPS = (15, 30, 60)
WAYS = [("any", "少しでもしたか", ORANGE), ("moment", "その瞬間にしていたか", BLUE), ("whole", "ずっとしていたか", PURPLE)]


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


def flat(name, b):
    """値・幅の下・幅の上を3つの列にする"""
    return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(b):
    return [100 * v for v in b]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def span(rows, key):
    """作り直し5通りの最小と最大"""
    v = [x[key] for x in rows]
    return [min(v), max(v)]


def slow_line(F, r):
    """別の作り：r 日目を0.01秒ごとの列にする（していれば True）"""
    x = np.zeros(F["day"] + TAIL, bool)
    for b, s in zip(F["begin"][r], F["stop"][r]):
        x[max(b, 0):max(s, 0)] = True
    return x


def strip(ax, y, F, r=0, face=LIGHT, minutes=5):
    """見本図の1行：していた時間の帯"""
    for b, s in zip(F["begin"][r], F["stop"][r]):
        if s > max(b, 0) and b < minutes * 6000:
            ax.broken_barh([(max(b, 0) / 100, (min(s, minutes * 6000) - max(b, 0)) / 100)], (y - .32, .64), facecolor=face, edgecolor=INK, lw=.6)


def ticks_row(ax, y, m, step, color, minutes=5, hatch=None):
    """見本図の1行：「していた」と付いた刻み"""
    for j in range(minutes * 60 // step):
        ax.broken_barh([(j * step, step)], (y - .32, .64), facecolor=color if m[j] else "white", edgecolor=INK, lw=.6, hatch=hatch if m[j] else None)


def runs(m):
    """「していた」が続く所の数（日ごと）"""
    return (m & ~np.concatenate([np.zeros((len(m), 1), bool), m[:, :-1]], axis=1)).sum(1)


def longest(m):
    """「していた」がいちばん長く続いた刻みの数（日ごと）"""
    n = np.zeros(len(m), int); top = n.copy()
    for j in range(m.shape[1]):
        n = np.where(m[:, j], n + 1, 0); top = np.maximum(top, n)
    return top


def bouts(F):
    """その日に始まった回の数（日ごと）"""
    return ((F["begin"] >= 0) & (F["begin"] < DAY)).sum(1)


def real_longest(F):
    """記録の10時間の中の、いちばん長い1回（秒。日ごと）"""
    return (np.minimum(F["stop"], DAY) - np.maximum(F["begin"], 0)).max(1) / SEC


def runs_formula(bout, step, share=.25):
    """続く所の数：記録の数×（1−割合）×e×（1−e）。e＝exp(−刻み÷していない間の平均)"""
    e = np.exp(-step / (bout * (1 - share) / share)); return 36000 / step * (1 - share) * e * (1 - e)


def slip_formula(bout, step, slip, way="any", share=.25):
    """付け間違いがあるときの続く所の数÷本当の回数。となり合う2つの刻みの付き方の組の割合から、「付かない→付く」になる組を数える"""
    rest = bout * (1 - share) / share; r = np.exp(-step / (bout * (1 - share)))
    if way == "any":
        e = np.exp(-step / rest); up = (1 - share) * e * (1 - e)
    else:
        up = share * (1 - share) * (1 - r)
    return 36000 / step * (up * ((1 - slip) ** 2 + slip ** 2) + (1 - 2 * up) * slip * (1 - slip)) / (36000 * share / bout)


def by_hand(line):
    """別の作り：並びを1つずつ見て、続く所の長さを順に書き出す"""
    out, now = [], 0
    for v in line:
        if v:
            now += 1
        elif now:
            out.append(now); now = 0
    return out + [now] if now else out


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows = []; far = []; K = {}; keep = {}; n = bad = 0
    for b in (3, 10, 30, 60, 300):
        F = make_field(bout=b); real, top = bouts(F), real_longest(F); K[b, "real"], K[b, "top"] = real, top
        for w, _, _ in WAYS:
            for st in STEPS:
                m = marks(F, st, w); r, x = runs(m), longest(m) * st
                rows.append({"bout": b, "way": w, "step": st, "true_count": real.mean(), **flat("run_count", mean_band(r)), "formula_run_count": runs_formula(b, st) if w == "any" else "", **flat("count_ratio", ratio_band(r, real)), "one_in": real.mean() / r.mean() if r.any() else ""})
                far.append({"bout": b, "way": w, "step": st, **flat("true_longest_sec", mean_band(top)), **flat("shown_longest_sec", mean_band(x)), **flat("longest_ratio", ratio_band(x, top)), "shorter_than_true_days_pct": 100 * (x < top).mean()})
                if st == 30:
                    K[b, w] = r, x
                    if b in (10, 60):
                        keep[b, w] = m[0].copy()
        if b in (10, 60):
            keep[b] = {"begin": F["begin"][:1].copy(), "stop": F["stop"][:1].copy(), "day": DAY}
            for d in range(4):
                s = slow_line({"begin": F["begin"][d:d + 1], "stop": F["stop"][d:d + 1], "day": DAY}, 0)
                for st in STEPS:
                    y = s[:DAY].reshape(-1, st * SEC)
                    for w, v in (("any", y.any(1)), ("whole", y.all(1)), ("moment", s[st * SEC:DAY + 1:st * SEC])):
                        L = by_hand(v); m = marks({"begin": F["begin"][d:d + 1], "stop": F["stop"][d:d + 1], "day": DAY}, st, w); n += 2; bad += int(len(L) != runs(m)[0]) + int(max(L, default=0) != longest(m)[0])
                L = by_hand(s[:DAY]); n += 1; bad += int(max(L) != round(top[d] * SEC))
        del F, m; print("bout", b, round(time.time() - t0, 1))
    out["slow_check"] = {"values": n, "mismatch": bad}
    get = lambda T, b, w, st: next(x for x in T if (x["bout"], x["way"], x["step"]) == (b, w, st))
    each = lambda a, n, c, m: n.mean() / a.mean() / (m.mean() / c.mean())
    for w in ("any", "moment"):
        a, c = K[10, w][0], K[60, w][0]
        out["count_" + w] = {"one_in_10s": K[10, "real"].mean() / a.mean(), "one_in_60s": K[60, "real"].mean() / c.mean(), "times_different": list(boot_band(each, a, K[10, "real"], c, K[60, "real"])),
                             "true_count_10s_over_60s": list(ratio_band(K[10, "real"], K[60, "real"], False)), "shown_count_10s_over_60s": list(ratio_band(a, c, False))}
    out["count_any"].update({"true_10s": K[10, "real"].mean(), "true_60s": K[60, "real"].mean(), "shown_10s": K[10, "any"][0].mean(), "shown_60s": K[60, "any"][0].mean(), "formula_10s": runs_formula(10, 30), "formula_60s": runs_formula(60, 30),
                             "formula_one_in_10s": 900 / runs_formula(10, 30), "formula_one_in_60s": 150 / runs_formula(60, 30)})
    out["longest"] = {"bout10": get(far, 10, "any", 30), "bout60": get(far, 60, "any", 30), "true_60s_over_10s": list(ratio_band(K[60, "top"], K[10, "top"], False)), "shown_60s_over_10s": list(ratio_band(K[60, "any"][1], K[10, "any"][1], False)),
                      "link_between_two_fields": {"true": np.corrcoef(K[60, "top"], K[10, "top"])[0, 1], "shown": np.corrcoef(K[60, "any"][1], K[10, "any"][1])[0, 1]},
                      "moment_shown_60s_over_10s": list(ratio_band(K[60, "moment"][1], K[10, "moment"][1], False))}
    rng = np.random.default_rng([3472, 0]); slip = []
    for b in (10, 60):
        F = make_field(bout=b); real = K[b, "real"]; M = {w: marks(F, 30, w) for w in ("any", "moment")}; del F
        for e in (.02, .05, .1):
            for w in ("any", "moment"):
                z = runs(M[w] ^ (rng.random((DAYS, 1200)) < e)); slip.append({"bout": b, "slip_pct": 100 * e, "way": w, "run_count": z.mean(), **flat("count_ratio", ratio_band(z, real)), "formula_count_ratio": slip_formula(b, 30, e, w)})
    shape = []
    for name, kw in (("rest_long_1.2", dict(rest_shape=("long", 1.2))), ("rest_even_50", dict(rest_shape=("even", .5))), ("share_10", dict(share=.1))):
        for b in (10, 60):
            F = make_field(bout=b, **kw); real, top = bouts(F), real_longest(F)
            for st in (30, 60):
                m = marks(F, st, "any"); r, x = runs(m), longest(m) * st
                shape.append({"case": name, "bout": b, "step": st, "true_count": real.mean(), "run_count": r.mean(), **flat("count_ratio", ratio_band(r, real)), "true_longest_sec": top.mean(), "shown_longest_sec": x.mean(), **flat("longest_ratio", ratio_band(x, top))})
            del F, m
    print("conditions", round(time.time() - t0, 1)); redo = []
    for s in REMAKE:
        q = {}
        for b in (10, 60):
            F = make_field(bout=b, seed=s); m = marks(F, 30, "any"); q[b] = bouts(F).mean() / runs(m).mean(), (longest(m) * 30).mean(), real_longest(F).mean(); del F, m
        redo.append({"seed": s, "one_in_10s": q[10][0], "one_in_60s": q[60][0], "times_different": q[10][0] / q[60][0], "longest_ratio_10s": q[10][1] / q[10][2], "longest_ratio_60s": q[60][1] / q[60][2], "true_60s_over_10s": q[60][2] / q[10][2], "shown_60s_over_10s": q[60][1] / q[10][1]})
    out["remake"] = {k: span(redo, k) for k in redo[0] if k != "seed"}
    (RES / "a3472_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "run_count.csv", rows); write_csv(RES / "longest.csv", far); write_csv(RES / "slips.csv", slip); write_csv(RES / "by_shape.csv", shape); write_csv(RES / "remake.csv", redo)
    write_csv(DATA / "per_day_30s.csv", [{"day": i + 1, **{k + "_%ds" % b: v for b in (10, 60) for k, v in (("true_count", K[b, "real"][i]), ("run_count", K[b, "any"][0][i]), ("true_longest_sec", K[b, "top"][i]), ("shown_longest_sec", K[b, "any"][1][i]))}} for i in range(DAYS)])
    print("count", round(time.time() - t0, 1))

    # ---- 図1：1日目の始めの5分 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, b in zip(axes, (10, 60)):
        strip(ax, 3, keep[b])
        for y, (w, _, c) in zip((2, 1, 0), WAYS):
            ticks_row(ax, y, keep[b, w], 30, c)
        ax.set_yticks([3, 2, 1, 0], ["していた時間", "少しでもしたか", "その瞬間にしていたか", "ずっとしていたか"]); ax.set_xlim(0, 300); ax.set_ylim(-.5, 3.5); ax.set_xticks(range(0, 301, 30)); ax.set_title("1回平均%d秒" % b)
    axes[1].set_xlabel("1日目の始まりからの秒"); fig.suptitle("30秒ごとの3つの記録（1日目の始めの5分）")
    fig.legend(handles=[Patch(fc=LIGHT, ec=INK, label="していた時間")] + [Patch(fc=c, ec=INK, label="付いた刻み（%s）" % s) for s, c in (("少しでも", ORANGE), ("その瞬間", BLUE), ("ずっと", PURPLE))], ncol=4, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.04)); fig.tight_layout()
    save(fig, "a3472_first_five_minutes.png", SRC, y=-.06)

    # ---- 図2：回数（前半） ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [2, 3]}); ax = axes[0]; C = out["count_any"]
    for i, b in enumerate((10, 60)):
        for dx, v, c in ((-.2, C["true_%ds" % b], GREEN), (.2, C["shown_%ds" % b], ORANGE)):
            ax.bar(i + dx, v, .38, color=c); ax.text(i + dx, v + (14 if c == GREEN else 26), show(v), ha="center", fontsize=10)
        ax.plot(i + .2, C["formula_%ds" % b], "x", color=GRAY, ms=8, mew=2, zorder=4)
    ax.set_xticks([0, 1], ["1回平均10秒", "1回平均60秒"]); ax.set_ylabel("1日の回数"); ax.set_ylim(0, 1000); ax.set_title("30秒の刻みで数えた回数"); ax.legend(handles=[Patch(fc=GREEN, label="本当の回数"), Patch(fc=ORANGE, label="続く所の数（少しでも）"), Line2D([], [], ls="", marker="x", color=GRAY, mew=2, label="式の値")], frameon=False, fontsize=9.5, loc="upper right")
    ax = axes[1]; B = (3, 10, 30, 60, 300)
    for st, ls, mk in zip(STEPS, (":", "-", "--"), "^os"):
        y = [get(rows, b, "any", st)["count_ratio"] for b in B]; ax.plot(range(5), y, ls=ls, marker=mk, color=ORANGE, lw=2, label="刻み%d秒" % st)
        if st == 30:
            for i, v in enumerate(y):
                ax.text(i + (.07 if i else -.09), v - (.035 if i else -.012), show(v, 2), fontsize=9.5, va="top" if i else "center", ha="left" if i else "right")
    ax.axhline(1, color=INK, ls=":", lw=1); ax.text(0, 1.015, "本当の回数と同じ", fontsize=9); ax.set_xlim(-.45, 4.4); ax.set_xticks(range(5), ["%d秒" % b for b in B]); ax.set_xlabel("1回の長さの平均"); ax.set_ylabel("続く所の数÷本当の回数"); ax.set_ylim(0, 1.12); ax.set_title("1回の長さと刻みを替える（数字は30秒）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); fig.tight_layout()
    save(fig, "a3472_run_count.png", SRC)

    # ---- 図3：いちばん長い1回（後半） ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [2, 3]}); ax = axes[0]
    for i, b in enumerate((10, 60)):
        z = get(far, b, "any", 30)
        for dx, k, c in ((-.2, "true_longest_sec", GREEN), (.2, "shown_longest_sec", ORANGE)):
            ax.bar(i + dx, z[k], .38, color=c); ax.errorbar(i + dx, z[k], yerr=[[z[k] - z[k + "_low"]], [z[k + "_high"] - z[k]]], color=INK, lw=1, capsize=3); ax.text(i + dx, z[k + "_high"] + 9, show(z[k]), ha="center", fontsize=10)
    ax.set_xticks([0, 1], ["1回平均10秒", "1回平均60秒"]); ax.set_ylabel("1日でいちばん長い1回（秒、日の平均）"); ax.set_ylim(0, 860); ax.set_title("30秒の刻みで見た最長の1回"); ax.legend(handles=[Patch(fc=GREEN, label="本当の最長"), Patch(fc=ORANGE, label="記録の最長（少しでも）"), Line2D([], [], color=INK, lw=1, label="95%の幅")], frameon=False, fontsize=9.5, loc="upper right")
    ax = axes[1]
    for b, ls, mk in ((10, "-", "o"), (60, "--", "s"), (300, ":", "^")):
        for w, _, c in WAYS:
            y = [get(far, b, w, st)["longest_ratio"] for st in STEPS]; ax.plot(range(3), y, ls=ls, marker=mk, color=c, lw=1.8)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_yscale("log"); ax.set_yticks([.25, .5, 1, 2, 5, 10, 20, 40], ["0.25", "0.5", "1", "2", "5", "10", "20", "40"]); ax.minorticks_off(); ax.set_ylim(.22, 48); ax.set_xticks(range(3), ["%d秒" % s for s in STEPS]); ax.set_xlabel("刻み"); ax.set_ylabel("記録の最長÷本当の最長（倍、対数の目盛り）"); ax.set_title("記録の仕方と1回の長さを替える")
    ax.legend(handles=[Line2D([], [], color=c, lw=2, label=s) for _, s, c in WAYS] + [Line2D([], [], color=INK, ls=ls, marker=mk, label="1回平均%d秒" % b) for b, ls, mk in ((10, "-", "o"), (60, "--", "s"), (300, ":", "^"))], frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, .5)); fig.tight_layout()
    save(fig, "a3472_longest.png", SRC)

    # ---- 図4：付け間違いがあるときの回数 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for b, ls, mk in ((10, "-", "o"), (60, "--", "s")):
        y = [get(rows, b, "any", 30)["count_ratio"]] + [x["count_ratio"] for x in slip if x["bout"] == b and x["way"] == "any"]; ax.plot(range(4), y, ls=ls, marker=mk, color=ORANGE, lw=2, label="1回平均%d秒" % b)
        for i, v in enumerate(y):
            ax.text(i, v + .04, show(v, 2), ha="center", fontsize=10)
    ax.axhline(1, color=INK, ls=":", lw=1, label="本当の回数と同じ"); ax.set_xticks(range(4), ["なし", "2%", "5%", "10%"]); ax.set_xlabel("刻みごとに付け間違える割合"); ax.set_ylabel("続く所の数÷本当の回数"); ax.set_ylim(0, 1.4); ax.set_title("付け間違いがあると、回数が本当より多く出ることもある"); ax.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, .42))
    save(fig, "a3472_slips.png", SRC_SLIP)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
