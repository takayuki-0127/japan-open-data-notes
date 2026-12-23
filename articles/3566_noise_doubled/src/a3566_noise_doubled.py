"""3566 値のばらつきが2倍になると、同じ割合で正しい周期を選ぶのに、記録の回数は何倍要るのか？（周期探し）

ばらばらの時刻の記録で、ばらつき1の40回と同じ割合で正しい周期を選ぶのに、ばらつき2では何回要るかを4,000通りで数える。
近い式で見込む4倍と並べ、毎晩同じ時刻の記録ではいくら増やしても届かないことも見る。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

REMAKES = tuple(range(356101, 356106))
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(x, nd=3):
    """図に書く数（四捨五入し、終わりの0を落とす）"""
    s = f"{round_half_up(x, nd):.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def span(v):
    """作り直しのいちばん小さい値といちばん大きい値"""
    return [float(min(v)), float(max(v))]


N1 = (10, 15, 20, 25, 30, 35, 40, 50, 60, 80)                 # ばらつき1で数える回数
N2 = (40, 60, 80, 100, 120, 140, 160, 200, 240, 320)          # ばらつき2で数える回数
N15 = (50, 60, 70, 80, 90, 100, 120)                          # ばらつき1.5で数える回数


def right(d, n, noise=1.0, night=False, freq=None, **kw):
    t = times_nightly(d, n) if night else times_random(d, n)
    return near(search(t, values(t, d, noise=noise, **kw), freq)[0], kw.get("period", PERIOD))


def pc(ok):
    return 100 * float(ok.mean())


def meet(level, ns, shares):
    """割合が level% になる回数。数えた回数の間を直線で結んで読む"""
    return float(np.interp(level, shares, ns))


def main():
    out = {"field_check": checked()}; rows = []; d = draws()
    A = {n: right(d, n) for n in N1}; B = {n: right(d, n, 2.) for n in N2}; C = {n: right(d, n, 1.5) for n in N15}
    for s, D in ((1, A), (1.5, C), (2, B)):
        for n, ok in D.items(): q = pct_band(ok); rows.append({"times": "ばらばら", "noise": float(s), "records": n, "right_pct": q[0], "low": q[1], "high": q[2]})
    a, b, c = ([pc(D[n]) for n in D] for D in (A, B, C))
    goal = a[N1.index(40)]; need = meet(goal, N2, b)
    g = np.random.default_rng([3566, 1]); pick = [g.integers(0, RUNS, RUNS) for _ in range(1000)]
    near_n = [40, 120, 140]; boot = np.array([meet(pc(A[40][i]), near_n[1:], [pc(B[120][i]), pc(B[140][i])]) if pc(B[120][i]) <= pc(A[40][i]) <= pc(B[140][i]) else meet(pc(A[40][i]), N2, [pc(B[n][i]) for n in N2]) for i in pick])
    lo, hi = (float(q_inv(boot, q)) for q in (.025, .975))
    out["main"] = {"goal": pct_band(A[40]), "need": [need, lo, hi], "times": [need / 40, lo / 40, hi / 40], "near_formula_times": 4, "near_formula_records": 160,
                   "at_160": pct_band(B[160]), "at_160_minus_goal": diff_band(B[160], A[40]), "at_40": pct_band(B[40]), "at_40_minus_goal": diff_band(B[40], A[40])}
    out["noise1"] = {str(n): pct_band(ok) for n, ok in A.items()}; out["noise2"] = {str(n): pct_band(ok) for n, ok in B.items()}; out["noise15"] = {str(n): pct_band(ok) for n, ok in C.items()}
    out["other_goals"] = {str(p): {"noise1": meet(p, N1, a), "noise2": meet(p, N2, b), "times": meet(p, N2, b) / meet(p, N1, a)} for p in (50, 80, 90, 95)}
    n15 = meet(goal, N15, c); out["noise15_need"] = {"need": n15, "times": n15 / 40, "near_formula_times": 2.25}
    N = {s: {n: right(d, n, s, night=True) for n in (20, 40, 60, 80, 100)} for s in (1., 2.)}; out["nightly"] = {str(int(s)): {str(n): pct_band(ok) for n, ok in D.items()} for s, D in N.items()}
    for s, D in N.items():
        for n, ok in D.items(): q = pct_band(ok); rows.append({"times": "毎晩", "noise": s, "records": n, "right_pct": q[0], "low": q[1], "high": q[2]})

    alt = {}
    for key, name, kw, ns in (("period_2.3", "周期2.3日", dict(period=2.3), (120, 140, 160)), ("period_7.3", "周期7.3日", dict(period=7.3), (120, 140, 160)), ("amp_0.7", "振れ0.7", dict(amp=.7), (100, 120, 140, 160)), ("amp_1.5", "振れ1.5", dict(amp=1.5), (120, 140, 160)), ("from_1.5_days", "試す周期を1.5日から", dict(freq=trial_freq(329)), (120, 140, 160))):
        q = pc(right(d, 40, **kw)); v = [pc(right(d, n, 2., **kw)) for n in ns]; assert v[0] <= q <= v[-1], (key, q, v)
        m = meet(q, ns, v); alt[key] = {"name": name, "goal": q, "noise2": dict(zip(map(str, ns), v)), "need": m, "times": m / 40}
    out["alt"] = alt

    re = []
    for s in REMAKES:
        q = draws(s); a5 = {n: pc(right(q, n)) for n in (40, 50, 60)}; b5 = {n: pc(right(q, n, 2.)) for n in (120, 140, 160, 200)}
        m = meet(a5[40], list(b5), list(b5.values())); u, w = meet(90, list(a5), list(a5.values())), meet(90, list(b5), list(b5.values()))
        re.append({"seed": s, "goal": a5[40], "need": m, "times": m / 40, "at_160_minus_goal": b5[160] - a5[40], "times_90": w / u})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3566_main.json"); write(RES / "a3566_by_records.csv", rows)
    write(DATA / "a3566_right_or_not.csv", [{"run": i + 1, "noise1_40": int(A[40][i]), "noise2_40": int(B[40][i]), "noise2_140": int(B[140][i]), "noise2_160": int(B[160][i])} for i in range(RUNS)])

    # 図1：回数と正しい割合
    fig, ax = plt.subplots(figsize=(9.8, 5)); 
    ax.plot(N1, a, "-o", color=BLUE, ms=6, label="ばらつき1"); ax.plot(N2, b, "--o", color=BLUE, mfc="white", mew=1.6, ms=6.5, label="ばらつき2")
    ax.axhline(goal, color=INK, lw=1.1, ls=":"); ax.text(322, goal - 4.6, f"40回の割合 {lab(goal, 3)}%", ha="right", fontsize=10)
    for x, t, dx, ha in ((40, "40回", 3, "left"), (need, f"数えた値\n{lab(need, 1)}回\n（{lab(need / 40, 4)}倍）", -3, "right")): ax.vlines(x, 0, goal, color=INK, lw=1.2); ax.text(x + dx, 3, t, fontsize=10.5, va="bottom", ha=ha)
    ax.vlines(160, 0, b[N2.index(160)], color=GRAY, lw=1.6, ls="--"); ax.text(163, 3, "近い式の見込み\n160回\n（4倍）", fontsize=10.5, va="bottom")
    ax.set(xlim=(0, 328), ylim=(0, 104), xlabel="記録の回数（ばらばらの時刻、100日の間）", ylabel="正しい周期を選べた割合（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("ばらつきが2倍になると、同じ割合に要る記録は約3.4倍。近い式の4倍より少ない"); save(fig, "a3566_by_records.png", SRC + "。点は4,000通りで数えた割合、間は直線で結んだ")

    # 図2：狙う割合ごとの倍
    fig, ax = plt.subplots(figsize=(9, 4.6)); it = [(50, out["other_goals"]["50"]["times"]), (goal, need / 40), (80, out["other_goals"]["80"]["times"]), (90, out["other_goals"]["90"]["times"]), (95, out["other_goals"]["95"]["times"])]
    ax.bar(range(5), [i[1] for i in it], .58, color=BLUE, label="数えた値"); ax.axhline(4, color=INK, ls=":", lw=1.5, label="近い式の見込み（4倍）")
    for x, k in ((1, "times"), (3, "times_90")): ax.plot(x + .37 + np.zeros(5), [r[k] for r in re], "o", ms=4.5, color=GRAY, label="作り直し5通り" if x == 1 else None, zorder=4)
    for x, (p, v) in enumerate(it): ax.text(x, v - .3, lab(v, 4) + "倍", ha="center", fontsize=11, color="white")
    ax.set_xticks(range(5), [lab(p, 3) + "%" for p, _ in it]); ax.set(ylim=(0, 5), xlabel="そろえる、正しい周期を選べる割合", ylabel="ばらつき2で要る回数 ÷ ばらつき1で要る回数"); ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=10)
    ax.set_title("どの割合にそろえても、数えた倍は4倍に届かない"); save(fig, "a3566_by_goal.png", SRC + "。72.225%は、ばらつき1の40回の割合。作り直しは72.225%にあたる所と90%だけ")

    # 図3：毎晩同じ時刻
    fig, ax = plt.subplots(figsize=(9, 4.6)); ns = (20, 40, 60, 80, 100)
    ax.plot(ns, [out["noise1"].get(str(n), [np.nan])[0] for n in (20, 40, 60, 80)] + [np.nan], "-o", color=BLUE, label="ばらばらの時刻・ばらつき1"); ax.plot(ns[1:], [out["noise2"][str(n)][0] for n in ns[1:]], "--o", color=BLUE, mfc="white", mew=1.6, label="ばらばらの時刻・ばらつき2")
    for s, ls, mf in (("1", "-", ORANGE), ("2", "--", "white")): v = [out["nightly"][s][str(n)][0] for n in ns]; ax.plot(ns, v, ls + "o", color=ORANGE, mfc=mf, mew=1.6, label=f"毎晩同じ時刻（前後10分）・ばらつき{s}"); ax.annotate(lab(v[-1], 3) + "%", (100, v[-1]), (8, 5 if s == "1" else -5), textcoords="offset points", fontsize=10)
    ax.axhline(goal, color=INK, lw=1.1, ls=":"); ax.text(103, goal - 5, "72.225%", fontsize=10); ax.set(xlim=(15, 113), ylim=(0, 104), xlabel="記録の回数（100日の間）", ylabel="正しい周期を選べた割合（%）"); ax.set_xticks(ns); ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
    ax.set_title("毎晩同じ時刻では、100日とも記録しても72.225%に届かない"); save(fig, "a3566_nightly.png", SRC + "。4,000通り。毎晩1回では、100日に100回まで", y=-.13)


if __name__ == "__main__":
    main()
