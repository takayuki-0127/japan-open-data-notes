"""3473 割合0.2%・1回10秒のまれな行動は、60秒ごとの「その瞬間」の記録で10時間見ても、1度も記録されない日が何%あり、5回ずつ固まって起きると何%に増えるのか？（行動の記録の刻み）

まれな行動を10,000日分作り、記録が0になる日を、行動そのものがない日と、行動はあったのに記録に出ない日に分けて数える。
後半は、同じ割合のまま、平均5回ずつ固まって起きる行動で同じことを数える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SEED = 3473
N = 10000                     # 日の数
SHARE, BOUT, STEP = .002, 10.0, 60
REMAKES = tuple(range(346501, 346506))
SRC = "出典：作成者が置いた架空の行動の記録（乱数の種 3473）"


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


def rare(seed=SEED, days=N, share=SHARE, bout=BOUT, **kw):
    return make_field(seed=seed, days=days, share=share, bout=bout, **kw)


def bunch(seed=SEED, days=N, share=SHARE, bout=BOUT, near=20., size=5.):
    """平均 size 回ずつ固まって起きるまれな行動。固まりの中は近い間（平均 near 秒）、固まりの間は長い間。割合は変えない"""
    rest = bout * (1 - share) / share; far = (rest - (1 - 1 / size) * near) * size; rows = 40
    while True:
        rng = [np.random.default_rng([seed, 0, k]) for k in (11, 12, 13)]
        e = rng[0].standard_exponential((rows, days))
        B = np.maximum(np.floor(rng[1].standard_exponential((rows, days)) * bout * SEC + .5), 1).astype(np.int64)
        off = rng[2].random((rows, days)) < 1 / size; off[0] = True
        R = np.maximum(np.floor(np.where(off, far, near) * e * SEC + .5), 1).astype(np.int64)
        stop = np.cumsum(R + B, axis=0) - LEAD
        if stop[-1].min() >= DAY + TAIL:
            return {"begin": (stop - B).T.copy(), "stop": stop.T.copy(), "day": DAY}
        rows *= 2


def times(F):
    """日ごとの行動の回数（1日の中に少しでもかかった回）"""
    return ((F["stop"] > 0) & (F["begin"] < DAY)).sum(1)


def zero(F, step=STEP, way="moment"):
    """記録が0の日を、行動のない日と、行動はあった日に分ける（%）"""
    n = times(F); z = shown(F, step, way) == 0; did = n > 0
    return {"zero": pct(mean_band(z)), "no_act": pct(mean_band(~did)), "acted_but_zero": pct(mean_band(z & did)), "zero_in_acted": pct(mean_band(z[did]))}


def full(F, step=STEP):
    """主の2つの場の詳しい値"""
    n = times(F); m = marks(F, step, "moment").sum(1); T = truth(F); z = m == 0; r = zero(F, step); s = m / (DAY // (step * SEC))
    r.update(true_pct=100 * float(T.mean()), times=float(n.mean()), seconds=float(T.mean() * DAY / SEC), times_when_zero=float(n[z].mean()), seconds_when_zero=float(T[z].mean() * DAY / SEC),
             times_when_recorded=float(n[~z].mean()), marks_pct={str(k): 100 * float((m == k).mean()) for k in (0, 1, 2)} | {"3+": 100 * float((m > 2).mean())},
             shown_all_days=pct(mean_band(s)), shown_recorded_days=100 * float(s[~z].mean()),
             in_a_row={str(d): pct(mean_band(z[:len(z) // d * d].reshape(-1, d).all(1))) for d in (2, 3, 5)})
    return r, z


def near(size=1.0, share=SHARE, bout=BOUT, step=STEP):
    """近い式：1日の回数と、1回が合図に当たる割合から。size：1つの固まりの回数の平均（固まりの中の回は別々に当たると置く）"""
    per = DAY / SEC * share / bout; hit = bout / step * (1 - np.exp(-step / bout)); miss = (1 - hit) / size / (1 - (1 - hit) * (1 - 1 / size))
    return {"times": per, "hit_pct": 100 * float(hit), "zero": 100 * float(np.exp(-per / size * (1 - miss))), "no_act": 100 * float(np.exp(-per / size))}


def main():
    out = checked(); rows = []

    def add(kind, name, F, step=STEP, way="moment"):
        r = zero(F, step, way); r["times"] = float(times(F).mean()); r["true_pct"] = 100 * float(truth(F).mean())
        rows.append({"kind": kind, "name": name, "step": step, "way": way, "times": r["times"], "zero": r["zero"][0], "no_act": r["no_act"][0], "acted_but_zero": r["acted_but_zero"][0], "zero_in_acted": r["zero_in_acted"][0]}); return r

    A, B = rare(), bunch(); out["plain"], za = full(A); out["bunch"], zb = full(B)
    out["more_zero"] = pts(gap_band(zb, za, False)); da, db = (za & (times(A) > 0)), (zb & (times(B) > 0))
    out["more_no_act"] = pts(gap_band(times(B) == 0, times(A) == 0, False)); out["more_acted_but_zero"] = pts(gap_band(db, da, False))
    out["near"] = {"plain": near(), "bunch": near(5.0)}
    out["by_step"] = {k: {str(s): add(k, f"刻み{s}秒", F, s) for s in (15, 30, 60, 120, 300)} for k, F in (("固まらない", A), ("固まり5回", B))}
    out["any"] = add("固まらない", "少しでも", A, way="any")
    out["by_bout"] = {str(b): add("固まらない", f"1回{b}秒", rare(bout=b)) for b in (3, 10, 30, 60, 120)}
    out["by_share"] = {str(s): add("固まらない", f"割合{100 * s:g}%", rare(days=4000, share=s)) for s in (.001, .005, .01)}
    out["same_length"] = add("固まらない", "1回がどれも10秒", rare(days=4000, bout_shape=("even", 0)))
    out["by_size"] = {str(k): add("固まり", f"固まり{k}回", bunch(size=k)) for k in (1, 2, 3, 5, 10)}
    out["by_near"] = {str(g): add("固まり5回", f"固まりの中の間{g}秒", bunch(near=g)) for g in (5, 20, 60, 300)}
    out["by_share_bunch"] = {str(s): {str(k): add(f"固まり{k}回", f"割合{100 * s:g}%", bunch(share=s, size=k)) for k in (1, 5)} for s in (.001, .01)}
    re = []
    for s in REMAKES:
        p, q = zero(rare(s)), zero(bunch(s)); re.append({"seed": s, "plain": {k: v[0] for k, v in p.items()}, "bunch": {k: v[0] for k, v in q.items()}, "more_zero": q["zero"][0] - p["zero"][0]})
    out["remake"] = re; out["remake_span"] = {w: {k: span([r[w][k] for r in re]) for k in re[0][w]} for w in ("plain", "bunch")} | {"more_zero": span([r["more_zero"] for r in re])}
    dump(out, "a3473_main.json"); write(RES / "a3473_conditions.csv", rows)
    top = max(int(times(F).max()) for F in (A, B)); write(DATA / "a3473_days_by_times.csv", [{"times": k, **{f"{w}_{c}": int(((times(F) == k) & y).sum()) for w, F, z in (("plain", A, za), ("bunch", B, zb)) for c, y in (("days", z | ~z), ("zero_days", z))}} for k in range(top + 1)])
    a, b = out["plain"], out["bunch"]

    # 図1：記録0の日の内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, (r, h) in enumerate(((a, None), (b, "///"))):
        ax.bar(i, r["no_act"][0], .5, color=GREEN, edgecolor="white", label="行動そのものがない日" if i == 0 else None)
        ax.bar(i, r["acted_but_zero"][0], .5, bottom=r["no_act"][0], color=BLUE, hatch=h, edgecolor="white", label="行動はあったのに記録0の日" + ("（もと）" if i == 0 else "（固まって起きる）"))
        edge(ax, i, r["zero"]); ax.text(i, r["zero"][2] + 1, f"記録0の日 {lab(r['zero'][0])}%", ha="center", fontsize=11)
        ax.text(i + .28, r["no_act"][0] + r["acted_but_zero"][0] / 2, f"{lab(r['acted_but_zero'][0])}%", va="center", fontsize=10); ax.text(i + .28, max(r["no_act"][0] / 2, 1.3), f"{lab(r['no_act'][0])}%", va="center", fontsize=10)
    ax.set_xticks((0, 1), ("1回ずつ、でたらめに起きる", "平均5回ずつ固まって起きる")); ax.set(ylim=(0, 74), xlim=(-.55, 1.65), ylabel="10,000日のうちの割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("60秒の刻みでは、固まって起きると増えるのは、行動そのものがない日"); save(fig, "a3473_zero_days.png", SRC + "。割合0.2%・1回平均10秒、60秒ごとの「その瞬間」。細い線は95%の幅")

    # 図2：1回の長さ
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); bs = (3, 10, 30, 60, 120); v = [out["by_bout"][str(q)] for q in bs]; x = np.arange(5)
    ax.bar(x, [r["no_act"][0] for r in v], .55, color=GREEN, edgecolor="white", label="行動そのものがない日"); ax.bar(x, [r["acted_but_zero"][0] for r in v], .55, bottom=[r["no_act"][0] for r in v], color=BLUE, edgecolor="white", label="行動はあったのに記録0の日")
    ax.plot(x, [r["zero_in_acted"][0] for r in v], "D--", color=INK, mfc="white", ms=7, label="行動があった日だけで見た、記録0の割合")
    for i, r in enumerate(v): edge(ax, i, r["zero"]); ax.text(i, r["zero"][2] + 1, f"{lab(r['zero'][0])}%", ha="center", fontsize=10)
    ax.set_xticks(x, [f"1回{q}秒\n1日{lab(r['times'])}回" for q, r in zip(bs, v)]); ax.set(ylim=(0, 72), ylabel="日の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("割合が同じ0.2%なら、1回が長いほど、行動のない日が増える"); save(fig, "a3473_by_length.png", SRC + "。割合0.2%、60秒ごとの「その瞬間」、各10,000日。細い線は95%の幅")

    # 図3：刻み
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); st = (15, 30, 60, 120, 300); x = np.arange(5)
    for w, l, ls, mfc, dy in (("固まり5回", "平均5回ずつ固まって起きる", "--", "white", 2.5), ("固まらない", "1回ずつ、でたらめに起きる（もと）", "-", BLUE, -6)):
        v = [out["by_step"][w][str(s)]["zero"] for s in st]; ax.plot(x, [q[0] for q in v], ls, marker="o", color=BLUE, mfc=mfc, ms=7, label=l)
        for i, q in enumerate(v): edge(ax, i, q); low = dy < 0 and i > 0; ax.text(i + (.1 if low else -.08), q[0] + (dy if i > 0 or dy > 0 else 0), f"{lab(q[0])}%", ha="left" if low else "right", fontsize=9.5)
    ax.set_xticks(x, [f"{s}秒" for s in st]); ax.set(ylim=(0, 92), xlim=(-.55, 4.6), xlabel="刻み", ylabel="1度も記録されない日（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("固まる・固まらないの差は細かい刻みで大きく、300秒ではほとんどない"); save(fig, "a3473_by_step.png", SRC + "。割合0.2%・1回平均10秒、「その瞬間」の記録、各10,000日。細い線は95%の幅")


if __name__ == "__main__":
    main()
