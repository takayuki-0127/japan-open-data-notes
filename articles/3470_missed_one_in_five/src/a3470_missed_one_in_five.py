"""3470 行動の回のうち2割を丸ごと見逃すと、30秒の刻みの「少しでもしたか」の割合は何ポイント下がり、時間で計った割合の下がり方と何ポイント違うのか？（行動の記録の刻み）

同じ行動から、2割の回を丸ごと消した記録を作り、消す前と比べる。刻み、見逃し方、見逃す割合、1回の長さ、作り直し5通りも比べる。
でたらめに見逃す場合だけは、2つの状態の行き来から出る式の値も並べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, marks, shown, truth, mean_band, gap_band, q_inv, round_half_up, field_check, rounded, save, any_formula,
                    FIELD_EXPECTED, FIELD_SEED, SEC, LEAD, TAIL, RES, DATA, ORANGE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の行動の記録（記事3470。乱数の種 3465 と 3470）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
STEPS = (15, 30, 60, 120)
WAYS = [("any", "でたらめに"), ("short", "短い回から"), ("long", "長い回から"), ("block", "5分ずつまとめて")]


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


def miss(F, seed, part=.2, how="any"):
    """回のうち part を丸ごと見逃した記録。見逃した回は長さ0にする"""
    b, s = F["begin"], F["stop"]; rng = np.random.default_rng([seed, 0, 5])
    if how == "any":
        gone = rng.random(b.shape) < part
    elif how == "short":
        gone = (s - b) < q_inv((s - b).ravel(), part)
    elif how == "long":
        gone = (s - b) > q_inv((s - b).ravel(), 1 - part)
    else:                                       # 5分のまとまりごとに見逃す（回の始まりの時刻で分ける）
        gone = np.take_along_axis(rng.random((len(b), 400)) < part, np.clip((b + LEAD * 2) // 30000, 0, 399), 1)
    return dict(F, stop=np.where(gone, b, s))


def miss_formula(share, bout, step, part):
    """でたらめに見逃すときの、少しでもした刻みの割合。
    「していない」と「しているが見逃している」の2つの状態だけを刻みの間ずっと行き来する見込みを1から引く"""
    rest = bout * (1 - share) / share
    A = np.array([[-1 / rest, part / rest], [1 / bout, -1 / bout]]); w, V = np.linalg.eig(A)
    stay = (V @ np.diag(np.exp(w * step)) @ np.linalg.inv(V)).sum(1)
    return 100 * float(1 - (1 - share) * stay[0] - share * part * stay[1])


def time_formula(share, part, how):
    """長さで選んで見逃すときの、時間で計った割合の下がり（ポイント）。短いほど多い長さで、短い方・長い方の part が占める時間から出す"""
    k = 1 - part if how == "short" else part; rest = k * (1 - np.log(k)); return 100 * share * float(1 - rest if how == "short" else rest)


def drops(F, G, st, way="any"):
    """記録の下がり、時間で計った割合の下がり、その差、何%減か"""
    x, y = shown(F, st, way), shown(G, st, way); T, t = truth(F), truth(G)
    return x, y, {**flat("before_pct", pct(mean_band(x))), **flat("after_pct", pct(mean_band(y))), **flat("drop_point", pct(gap_band(x, y))),
                  **flat("time_drop_point", pct(gap_band(T, t))), **flat("drop_minus_time_point", pct(mean_band((x - y) - (T - t)))),
                  "drop_relative_pct": 100 * (1 - y.mean() / x.mean()), "time_drop_relative_pct": 100 * (1 - t.mean() / T.mean())}


def one_day(F, r=0):
    return {"begin": F["begin"][r:r + 1].copy(), "stop": F["stop"][r:r + 1].copy(), "day": F["day"]}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(bout=10); steps = []; ways = []
    G = miss(F, 3470); inside = (F["begin"] >= 0) & (F["begin"] < F["day"])
    out["missed_share_of_bouts_pct"] = 100 * ((G["stop"] == G["begin"]) & inside).sum() / inside.sum()
    for how, name in WAYS:
        H = G if how == "any" else miss(F, 3470, .2, how)
        for st in STEPS:
            x, y, d = drops(F, H, st); f = 100 * any_formula(.25, 10, st) - miss_formula(.25, 10, st, .2) if how == "any" else None
            ways.append({"way": how, "step": st, **d, "formula_drop_point": "" if f is None else f})
            if (how, st) == ("any", 30):
                days = (x.copy(), y.copy(), truth(F), truth(H)); out["main"] = {**d, "formula_drop_point": f, "formula_after_pct": miss_formula(.25, 10, 30, .2), "formula_time_drop_point": 5., "days_drop_larger_than_time_pct": 100 * ((x - y) > days[2] - days[3]).mean()}
    out["formula_time_drop_by_way_point"] = {h: time_formula(.25, .2, h) for h in ("short", "long")}
    out["moment_30"] = drops(F, G, 30, "moment")[2]; print("ways", round(time.time() - t0, 1))
    n = bad = 0
    for r in range(4):
        x = slow_line(one_day(G, r), 0)[:G["day"]]; bad += int(truth(one_day(G, r))[0] != x.mean()); n += 1
        for st in (15, 30, 60):
            bad += int((x.reshape(-1, st * SEC).any(1) != marks(one_day(G, r), st, "any")[0]).sum()); n += 36000 // st
    out["slow_check"] = {"values": n, "mismatch": bad}
    keep = one_day(F), one_day(G); m = marks(keep[0], 30, "any")[0], marks(keep[1], 30, "any")[0]
    other = []
    for q in (.1, .2, .3, .5):
        H = miss(F, 3470, q); other.append({"case": "missed", "value": q, "bout": 10, "share": .25, **drops(F, H, 30)[2], "formula_drop_point": 100 * any_formula(.25, 10, 30) - miss_formula(.25, 10, 30, q)})
    del F, G, H
    for case, val, bout, sh in (("bout", 60, 60, .25), ("bout", 300, 300, .25), ("share", .05, 10, .05), ("share", .5, 10, .5)):
        F = make_field(bout=bout, share=sh); H = miss(F, 3470); other.append({"case": case, "value": val, "bout": bout, "share": sh, **drops(F, H, 30)[2], "formula_drop_point": 100 * any_formula(sh, bout, 30) - miss_formula(sh, bout, 30, .2)}); del F, H
    redo = []
    for s in REMAKE:
        F = make_field(seed=s, bout=10); H = miss(F, s); a = 100 * (shown(F, 30, "any") - shown(H, 30, "any")).mean(); t = 100 * (truth(F) - truth(H)).mean(); redo.append({"seed": s, "drop_point": a, "time_drop_point": t, "drop_minus_time_point": a - t}); del F, H
    out["remake"] = {k: span(redo, k) for k in ("drop_point", "time_drop_point", "drop_minus_time_point")}
    (RES / "a3470_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_way_and_step.csv", ways); write_csv(RES / "by_condition_30s.csv", other); write_csv(RES / "remake.csv", redo)
    write_csv(DATA / "per_day_30s.csv", [{"day": i + 1, "before_pct": 100 * a, "after_pct": 100 * b, "time_before_pct": 100 * c, "time_after_pct": 100 * d} for i, (a, b, c, d) in enumerate(zip(*days))])
    print("count", round(time.time() - t0, 1))

    # ---- 図1：1日目の始めの5分 ----
    fig, ax = plt.subplots(figsize=(9, 3.8)); strip(ax, 3, keep[0]); ticks_row(ax, 2.2, m[0], 30, ORANGE); strip(ax, 1, keep[0], face="white"); strip(ax, 1, keep[1]); ticks_row(ax, .2, m[1], 30, ORANGE, hatch="///")
    ax.set_yticks([3, 2.2, 1, .2], ["見逃しなし：していた時間", "30秒の記録", "2割を見逃し：見つけた時間", "30秒の記録"]); ax.set_xlim(0, 300); ax.set_ylim(-.3, 3.5); ax.set_xticks(range(0, 301, 30)); ax.set_xlabel("1日目の始まりからの秒")
    ax.set_title("回を丸ごと見逃したときの記録（1日目の始めの5分）")
    ax.legend(handles=[Patch(fc=LIGHT, ec=INK, label="していた時間・見つけた時間"), Patch(fc="white", ec=INK, label="見逃した回、付かない刻み"), Patch(fc=ORANGE, ec=INK, label="付いた刻み（見逃しなし）"), Patch(fc=ORANGE, ec=INK, hatch="///", label="付いた刻み（見逃しあり）")], ncol=2, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.42, -.19))
    save(fig, "a3470_first_five_minutes.png", SRC, y=-.23)

    # ---- 図2：刻みごとの下がり ----
    row = [x for x in ways if x["way"] == "any"]; p = np.arange(len(STEPS)); fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, k, t, yl, tt in ((axes[0], "drop_point", "time_drop_point", "下がり（ポイント）", "ポイントで見た下がり"), (axes[1], "drop_relative_pct", "time_drop_relative_pct", "もとの値の何%減ったか", "割合で見た下がり")):
        ax.plot(p, [x[k] for x in row], "-o", color=ORANGE, lw=2, label="30秒などの刻みの「少しでもしたか」"); ax.plot(p, [x[t] for x in row], "--s", color=GREEN, lw=2, label="時間で計った割合")
        for i, x in enumerate(row):
            up = x[k] > x[t]; ax.text(i, x[k] + (.035 if up else -.035) * max(12, max(z[k] for z in row)) * 1.2, show(x[k]), ha="center", va="bottom" if up else "top", fontsize=10)
        ax.set_xticks(p, ["%d秒" % s for s in STEPS]); ax.set_xlabel("刻み"); ax.set_ylabel(yl); ax.set_title(tt); ax.set_ylim(0, 1.25 * max(max(x[k], x[t]) for x in row))
    axes[0].plot(p, [x["formula_drop_point"] for x in row], "x", color=GRAY, ms=8, mew=2, label="式の値", zorder=4)
    h, l = axes[0].get_legend_handles_labels(); l[0] = "「少しでもしたか」の割合"; fig.legend(h, l, ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.06)); fig.suptitle("でたらめに2割の回を見逃したとき（1回平均10秒）"); fig.tight_layout()
    save(fig, "a3470_drop_by_step.png", SRC, y=-.08)

    # ---- 図3：見逃し方ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); g = [x for x in ways if x["step"] == 30]
    for i, x in enumerate(g):
        for dx, k, c in ((-.2, "time_drop_point", GREEN), (.2, "drop_point", ORANGE)):
            ax.bar(i + dx, x[k], .38, color=c); ax.errorbar(i + dx, x[k], yerr=[[x[k] - x[k + "_low"]], [x[k + "_high"] - x[k]]], color=INK, lw=1, capsize=3); ax.text(i + dx, x[k + "_high"] + .3, show(x[k]), ha="center", fontsize=10)
    ax.set_xticks(range(4), [n for _, n in WAYS]); ax.set_ylabel("下がり（ポイント）"); ax.set_ylim(0, 21); ax.set_title("回の2割を見逃したときの下がりは、どの回を見逃すかで変わる（30秒の刻み）")
    ax.legend(handles=[Patch(fc=GREEN, label="時間で計った割合"), Patch(fc=ORANGE, label="「少しでもしたか」の割合"), Line2D([], [], color=INK, lw=1, label="95%の幅")], frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, .98))
    save(fig, "a3470_by_way_of_missing.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
