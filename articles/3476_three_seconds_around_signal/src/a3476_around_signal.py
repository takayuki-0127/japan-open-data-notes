"""3476 「その瞬間」と決めても合図の前後3秒にしていれば「していた」と付ける癖があると、割合25%・1回10秒の行動は何%に出るのか？（行動の記録の刻み）

合図の3秒前から3秒後までに少しでもしていれば「していた」と付ける記録を、合図の瞬間だけを見る記録と比べる。
"""
import csv, json
from math import erf
import numpy as np
import matplotlib.pyplot as plt
from common import *

STEP, SIDE = 60, 3.0          # 刻み（秒）、合図の前後に広げる幅（秒）
REMAKES = tuple(range(346501, 346506))
SRC = "出典：作成者が置いた架空の行動の記録（乱数の種 3465）"


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(b):
    """割合の［値・幅の下・幅の上］を%にする。幅は0〜100で止める"""
    return [100 * b[0], max(100 * b[1], 0.0), min(100 * b[2], 100.0)]


def pts(b):
    """割合の差の［値・幅の下・幅の上］をポイントにする"""
    return [100 * v for v in b]


def lab(x, nd=2):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


def span(v):
    return [float(min(v)), float(max(v))]


def habit(F, before=SIDE, after=SIDE, way="any", step=STEP):
    """合図の before 秒前から after 秒後までを見て付ける記録［日×合図］。way："any"＝少しでもしていれば、"whole"＝ずっとしていたときだけ"""
    t = np.arange(1, F["day"] // (step * SEC) + 1) * step * SEC
    d = on_before(F, t + int(after * SEC)) - on_before(F, t - int(before * SEC))
    return d > 0 if way == "any" else d == int((before + after) * SEC)


def near_flip(width):
    """近い式：行動A（25%・1回60秒）と行動B（20%・1回10秒）の「していた」の数の差の平均と散らばりを式で出し、左右対称の山の形と見て、Bの方が多い日（%）。数は整数なので0.5ずらす。width は見る幅（秒）"""
    n = 600; mean = var = 0.
    for sign, p, b in ((1, .25, 60), (-1, .2, 10)):
        tau = b * (1 - p); e = np.exp(-width * p / tau); none = (1 - p) * e; mean += sign * n * (1 - none)
        var += n * (none * (1 - none) + 2 * p * (1 - p) * e * e * np.exp(-(STEP - width) / tau) / (1 - np.exp(-STEP / tau)))
    return 50 * (1 + erf((-.5 - mean) / (2 * var) ** .5))


def main():
    out = checked(); F = make_field(bout=10); T = truth(F); rows = []; n = DAY // (STEP * SEC)

    def add(kind, name, x, T=T, formula=None):
        r = {"shown": pct(mean_band(x)), "times": list(ratio_band(x, T)), "true": 100 * float(T.mean())} | ({} if formula is None else {"formula": 100 * float(formula)})
        rows.append({"kind": kind, "name": name, "shown": r["shown"][0], "low": r["shown"][1], "high": r["shown"][2], "true": r["true"], "times": r["times"][0], "formula": r.get("formula", "")}); return r

    three = habit(F); right = marks(F, STEP, "moment"); x = three.mean(1)
    out["main"] = add("主", "前後3秒に少しでも", x, formula=any_formula(.25, 10, 6)); out["right"] = add("主", "合図の瞬間だけ", right.mean(1), formula=.25)
    out["more"] = pts(gap_band(x, right.mean(1))); out["days_over_true"] = 100 * float((x > T).mean()); out["added_only"] = bool((three | right == three).all())
    out["by_step"] = {str(s): {"habit": add("刻み（癖あり）", f"{s}秒", habit(F, step=s).mean(1), formula=any_formula(.25, 10, 6)), "right": add("刻み（合図の瞬間）", f"{s}秒", shown(F, s, "moment")), "any": add("刻み（間に少しでも）", f"{s}秒", shown(F, s, "any"), formula=any_formula(.25, 10, s))} for s in (15, 30, 60)}
    out["by_side"] = {f"{w:g}": {"any": add("前後の幅（少しでも）", f"{w:g}秒", habit(F, w, w).mean(1), formula=any_formula(.25, 10, 2 * w)), "whole": add("前後の幅（ずっと）", f"{w:g}秒", habit(F, w, w, "whole").mean(1), formula=whole_formula(.25, 10, 2 * w))} for w in (.5, 1, 2, 3, 5, 10)}
    out["one_side"] = {"before": add("片側だけ", "前3秒", habit(F, 3, 0).mean(1), formula=any_formula(.25, 10, 3)), "after": add("片側だけ", "後3秒", habit(F, 0, 3).mean(1), formula=any_formula(.25, 10, 3))}
    strict = habit(F, way="whole"); rng = np.random.default_rng([3476, 0]); out["part"] = {}
    for q in (.2, .5):
        out["part"][f"{q:g}"] = add("合図の一部だけ", f"{10 * q:g}割で前後3秒に少しでも", np.where(rng.random((DAYS, n)) < q, three, right).mean(1), formula=(1 - q) * .25 + q * any_formula(.25, 10, 6))
    out["mixed"] = add("合図の一部だけ", "半分は少しでも・半分はずっと", np.where(rng.random((DAYS, n)) < .5, three, strict).mean(1), formula=(any_formula(.25, 10, 6) + whole_formula(.25, 10, 6)) / 2)
    out["by_bout"] = {}; out["by_share"] = {}; out["by_rest"] = {}
    for b in (3, 10, 30, 60, 300): G = make_field(bout=b); out["by_bout"][str(b)] = add("1回の長さ", f"{b}秒", habit(G).mean(1), truth(G), any_formula(.25, b, 6))
    for s in (.05, .1, .25, .5): G = make_field(bout=10, share=s); out["by_share"][f"{s:g}"] = add("割合", f"{100 * s:g}%", habit(G).mean(1), truth(G), any_formula(s, 10, 6))
    for k, l, sh in (("even", "どれも30秒", ("even", 0)), ("long", "右に長く散らばる", ("long", 1.2))): G = make_field(bout=10, rest_shape=sh); out["by_rest"][k] = add("していない間の長さ", l, habit(G).mean(1), truth(G))
    A, C = make_field(bout=60), make_field(bout=10, share=.2, who=1); up = truth(A) > truth(C); a, c = marks(A, STEP, "moment").sum(1), marks(C, STEP, "moment").sum(1); p, q = habit(A).sum(1), habit(C).sum(1)
    out["swap"] = {"a": add("2つの行動（癖あり）", "行動A：割合25%・1回60秒", p / n, truth(A), any_formula(.25, 60, 6)), "b": add("2つの行動（癖あり）", "行動B：割合20%・1回10秒", q / n, truth(C), any_formula(.2, 10, 6)), "a_right": pct(mean_band(a / n)), "b_right": pct(mean_band(c / n)),
                   "a_more_days": pct(mean_band(up)), "flip_habit": pct(mean_band(up & (q > p))), "flip_right": pct(mean_band(up & (c > a))), "near_flip_habit": near_flip(6), "near_flip_right": near_flip(0)}
    del A, C, G; re = []
    for s in REMAKES:
        G = make_field(seed=s, bout=10); u, v = habit(G).mean(1), shown(G, STEP, "moment"); re.append({"seed": s, "habit": 100 * float(u.mean()), "right": 100 * float(v.mean()), "more": 100 * float((u - v).mean()), "times": float(u.mean() / truth(G).mean()), "strict": 100 * float(habit(G, way="whole").mean())})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3476_main.json"); write(RES / "a3476_conditions.csv", rows)
    write(DATA / "a3476_daily_share.csv", [{"day": i + 1, "true_pct": 100 * float(T[i]), "right_pct": 100 * float(right[i].mean()), "habit_pct": 100 * float(x[i]), "strict_pct": 100 * float(strict[i].mean())} for i in range(DAYS)])

    # 図1：1日目の始めの5分（見本）
    fig, ax = plt.subplots(figsize=(11, 3.4)); b, s = F["begin"][0] / SEC, F["stop"][0] / SEC
    for u, v in zip(b, s):
        if v > 0 and u < 306: ax.barh(3, min(v, 306) - max(u, 0), left=max(u, 0), height=.55, color=LIGHT, edgecolor=INK, lw=.8)
    for j in range(5):
        t = 60 * (j + 1); ax.plot([t, t], [.4, 3.45], color=INK, lw=1); ax.axvspan(t - 3, t + 3, ymin=.02, ymax=.9, color=BROWN, alpha=.22, lw=0)
        for y, m, col in ((2, right[0, j], BLUE), (1, three[0, j], BROWN)): ax.plot(t, y, "o", ms=13, mfc=col if m else "white", mec=col, mew=1.8, zorder=5)
    ax.set_yticks((3, 2, 1), ("していた時間", "合図の瞬間だけ", "前後3秒に少しでも")); ax.set(xlim=(0, 306), ylim=(.4, 3.8), xlabel="1日目の始まりからの時間（秒）"); ax.set_xticks(range(0, 301, 60))
    k = lambda c, f: plt.Line2D([], [], marker="o", ls="", ms=10, mfc=c if f else "white", mec=c, mew=1.6)
    ax.legend([k(BLUE, 1), k(BROWN, 1), k(INK, 0), plt.Rectangle((0, 0), 1, 1, fc=BROWN, alpha=.22)], ["「していた」と付けた（瞬間だけ）", "「していた」と付けた（前後3秒）", "白抜き：付けなかった", "合図の前後3秒"], frameon=False, ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.2))
    ax.set_title("合図の瞬間にしていなくても、前後3秒にかかれば「していた」になる"); save(fig, "a3476_first_minutes.png", SRC + "。割合25%・1回平均10秒、1日目の始めの5分。合図は60秒ごと（縦の線）", y=-.2)

    # 図2：前後の幅
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); ws = (.5, 1, 2, 3, 5, 10); g = np.linspace(0, 10, 101)
    ax.plot(g, 100 * any_formula(.25, 10, 2 * g), color=GRAY, lw=1.8, label="式の値"); ax.plot(g, 100 * whole_formula(.25, 10, 2 * g), color=GRAY, lw=1.8)
    for w, l, c, mk in (("any", "前後に少しでもしていれば付ける", BROWN, "o"), ("whole", "前後ずっとしていたときだけ付ける", PURPLE, "s")):
        v = [out["by_side"][f"{q:g}"][w]["shown"] for q in ws]; ax.plot(ws, [q[0] for q in v], mk, color=c, ms=8, label=l)
        for q, r in zip(ws[1:], v[1:]): ax.text(q + .15, r[0] + (-3.4 if w == "any" else 1.6), lab(r[0]) + "%", fontsize=9.5)
    ax.plot(0, out["right"]["shown"][0], "D", color=BLUE, ms=8, label="合図の瞬間だけ", zorder=6, clip_on=False); ax.axhline(25, color=INK, ls=":", lw=1); ax.text(10.95, 25.8, "置いた割合 25%", ha="right", fontsize=9.5)
    ax.set(xlim=(0, 11), ylim=(0, 70), xlabel="合図の前と後に、それぞれ広げて見る幅（秒）", ylabel="記録に出る割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("少しでもと付ければ多く、ずっとのときだけ付ければ少なく出る"); save(fig, "a3476_by_side.png", SRC + "。割合25%・1回平均10秒、60秒ごとの合図、2,000日の平均")

    # 図3：刻み
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); st = (15, 30, 60)
    for w, l, c, mk, ls in (("any", "刻みの間に少しでもしていれば付ける", ORANGE, "^", "--"), ("habit", "合図の前後3秒に少しでもしていれば付ける", BROWN, "o", "-"), ("right", "合図の瞬間にしていれば付ける", BLUE, "s", "-")):
        v = [out["by_step"][str(q)][w]["shown"][0] for q in st]; ax.plot(range(3), v, ls + mk, color=c, ms=8, label=l)
        for i, q in enumerate(v): ax.text(i, q + 3, lab(q) + "%", ha="center", fontsize=10)
    ax.axhline(out["main"]["true"], color=GREEN, ls=":", lw=1.6, label="時間で計った本当の割合", zorder=1); ax.set_xticks(range(3), [f"{q}秒" for q in st]); ax.set(ylim=(0, 125), xlim=(-.3, 2.3), xlabel="刻み", ylabel="記録に出る割合（%）"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("前後3秒の癖の分は、刻みを細かくしても減らない"); save(fig, "a3476_by_step.png", SRC + "。割合25%・1回平均10秒、2,000日の平均")


if __name__ == "__main__":
    main()
