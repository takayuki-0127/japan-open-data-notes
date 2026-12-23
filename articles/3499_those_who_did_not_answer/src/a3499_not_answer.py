"""3499 自分の見当が大きすぎると感じた人ほど答えないとき、答えた人だけの真ん中の値の方が全員の答えより本当の数に近くなるのは、全員が何%多めに言う場からなのか？（みんなの見当）

共通の場（場の種3489）の架空の見当を使う。答える割合は 1÷(1＋見当の2乗)。全員に共通のかたよりを少しずつ変え、外れが入れかわる所を探す。場面の種 3499 で、答えるかどうかを引く。
"""
import json
from common import *

REMAKES = (348901, 348902, 348903, 348904, 348905)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(rows, key):
    """幅つきの図のための、平均と上下の長さ"""
    m = np.array([r[key + "_mean"] for r in rows]); lo = np.array([r[key + "_low"] for r in rows]); hi = np.array([r[key + "_high"] for r in rows])
    return m, np.array([m - lo, hi - m])


def pm(v, nd=2):
    """符号つきの値（四捨五入）"""
    return ("%+.*f" % (nd, round_half_up(v, nd))).replace("-", "−")


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空の見当の場（%s）"


ASK = 40                                 # 聞く人数


def chance(g, power=2., line=None, low=False):
    """答える割合。主：1÷(1＋見当の power 乗)。low：小さい見当ほど答えない（見当の逆数で決める）。line：その倍を超えたら2割、ほかは8割"""
    return np.where(g > line, .2, .8) if line else 1 / (1 + (1 / g if low else g) ** power)


def line_up(g, u):
    """回ごとに、見当の小さい順に人を並べ替える（答えるかの乱数も同じ順に動かす）"""
    o = np.argsort(g, 0); return np.take_along_axis(g, o, 0), np.take_along_axis(u[:len(g)], o, 0)


def answers(g, u, **kw):
    """並べ替えた見当から、答えた人だけの真ん中の値・平均［回］、答えた人数［回］。だれも答えない回は nan"""
    yes = u < chance(g, **kw); n = yes.cumsum(0); c = n[-1]; k = np.maximum(c, 1); r = np.arange(g.shape[1]); at = lambda j: g[np.minimum((n < j).sum(0), len(g) - 1), r]
    m = (at((k + 1) // 2) + at(k // 2 + 1)) / 2; none = c == 0; m[none] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return m, np.where(none, np.nan, (g * yes).sum(0) / c), c


def row(name, g, u, **kw):
    g, u = line_up(g, u); m, a, c = answers(g, u, **kw); ok = c > 0; m, a, b, d = m[ok], a[ok], middle(g)[ok], average(g)[ok]
    return {"name": name, "asked": len(g), "answered": float(c.mean()), "answered_min": int(c.min()), "runs_no_answer": int((~ok).sum()), **flat("shift", band(100 * (m - 1))), **flat("shift_all", band(100 * (b - 1))),
            **flat("versus_all", rband(m, b)), **flat("miss", band(miss(m))), **flat("miss_all", band(miss(b))), **flat("gap", band(miss(m) - miss(b))), "closer_pct": float(100 * (miss(m) < miss(b)).mean()),
            **flat("avg_shift", band(100 * (a - 1))), **flat("avg_miss", band(miss(a))), **flat("avg_miss_all", band(miss(d)))}


def turn(g, u, start=1.1, which=0, **kw):
    """答えた人だけの方が近くなり始めるかたより（倍）：外れの差（答えた人だけ−全員）の平均が0になる所。g はかたよりなしの見当
    low・high：差の幅（95%）が0をまたぐ範囲。0になる所の近くで、差がまっすぐ動くと見て出す"""
    g, u = line_up(g, u); whole = average(g) if which else middle(g)
    def gap(c):
        v = answers(c * g, u, **kw)[which]; ok = ~np.isnan(v); return mean_band(miss(v[ok]) - miss(c * whole[ok]))
    a, b = start - .05, start + .05; fa, fb = gap(a)[0], gap(b)[0]
    for _ in range(12):
        if abs(b - a) < 1e-6 or fb == fa:
            break
        a, fa, b = b, fb, float(np.clip(b - fb * (b - a) / (fb - fa), .3, 3)); fb = gap(b)[0]
    m, lo, _ = gap(b); slope = abs(gap(b + .02)[0] - gap(b - .02)[0]) / .04; h = (m - lo) / slope
    return {"lean": b, "low": b - h, "high": b + h, "gap_left": m}


# ---- 人がとても多いとき（式） ----
def many(lean=1., power=2., spread=SPREAD):
    """答えた人だけの真ん中の値（倍）"""
    x = np.linspace(-8, 8, 40001); w = np.exp(-x * x / 2) / (1 + (lean * np.exp(spread * x)) ** power); c = np.cumsum(w); c = (c - w / 2) / c[-1]
    return float(lean * np.exp(spread * np.interp(.5, c, x)))


def many_turn(power=2., spread=SPREAD):
    """全員の外れ（かたより−1）と、答えた人だけの外れ（1−真ん中の値）が同じになるかたより"""
    a, b = 1., 3.
    for _ in range(50):
        m = (a + b) / 2; a, b = (m, b) if 1 - many(m, power, spread) > m - 1 else (a, m)
    return (a + b) / 2


def main():
    out = start_results(); own, both = make_noise(); u = np.random.default_rng([3499, 0]).random((100, RUNS)); G = lambda n=ASK, **k: guesses(own[:n], both, **k)
    out["rule"] = {"shift_pct": 100 * (many() - 1), "turn": many_turn(), "turn_by_spread": {str(s): many_turn(spread=s) for s in (.25, .5, 1.)}, "turn_by_power": {str(p): many_turn(p) for p in (.5, 1., 2., 3., 4.)}, "shift_by_power": {str(p): 100 * (many(1., p) - 1) for p in (.5, 1., 2., 3., 4., 8.)}}
    out["main"] = row("主（かたよりなし）", G(), u); T = lambda start=1.1, n=ASK, o=own, w=u, sp=SPREAD, al=0., **kw: turn(guesses(o[:n], both, al, sp), w, start, **kw)
    out["turn"] = T(); c = out["turn"]["lean"]; out["at_turn"] = row("%.4f倍" % c, G(lean=c), u); out["same_number_at_random"] = band(miss(middle(G(20))))
    leans = [row("%g倍" % v, G(lean=v), u) for v in (.8, .9, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 2.)]
    for v, r in zip((.8, .9, 1., 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 2.), leans):
        r["lean"] = v; r["rule_miss"] = 100 * abs(many(v) - 1); r["rule_miss_all"] = 100 * abs(v - 1)
    out["small_silent_by_lean"] = [dict(row("小さすぎると感じた人ほど答えない・%g倍" % v, G(lean=v), u, low=True), lean=v) for v in (.7, .8, .9, 1., 1.1, 1.2, 1.3, 1.5)]
    how = [row("見当の%g乗" % p, G(), u, power=p) for p in (.5, 1., 2., 3., 4., 8.)] + [row(("本当の数" if v == 1 else "%g倍" % v) + "を超えた人は2割、ほかは8割", G(), u, line=v) for v in (1., 1.5, 2.)] + [row("小さすぎると感じた人ほど答えない", G(), u, low=True)]
    asked = [row("%d人" % n, G(n), u) for n in (10, 20, 40, 100)]
    rows = [("主（40人・散らばり0.5・2乗）", out["turn"])] + [("%d人に聞く" % n, T(n=n)) for n in (10, 20, 100)] + [("散らばり%s" % s, T(sp=s)) for s in (.25, 1.)] + [("答えにくさ：見当の%g乗" % p, T(power=p)) for p in (.5, 1., 4.)]
    rows += [("答えにくさ：1.5倍を超えた人は2割", T(line=1.5)), ("似かより0.3", T(1., al=.3)), ("形：均しい", T(o=make_noise(shape="flat")[0])), ("形：散らばりの大きい人がまざる", T(o=make_noise(shape="tails")[0])), ("平均でまとめる", T(1., which=1))]
    rows.append(("小さすぎると感じた人ほど答えない（これより少なめに言う場で近い）", T(.85, low=True)))
    turns = [{"name": n, **t} for n, t in rows]
    out["alike"] = row("似かより0.3", G(alike=.3), u); out["spreads"] = [row("散らばり%s" % s, G(spread=s), u) for s in (.25, 1.)]
    rem = []
    for s in REMAKES:
        o = make_noise(s)[0]; w = np.random.default_rng([3499 + s - FIELD_SEED, 0]).random((100, RUNS)); q = row("", guesses(o[:ASK]), w)
        rem.append({"seed": s, "turn": T(o=o, w=w)["lean"], "shift": q["shift_mean"], "miss": q["miss_mean"], "miss_all": q["miss_all_mean"]})
    out["remake"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in rem[0] if k != "seed"}
    out.update(by_lean=leans, by_how=how, by_asked=asked, turns=turns); finish(out, "a3499_main.json")
    wcsv(RES / "by_lean.csv", leans); wcsv(RES / "by_how_and_asked.csv", how + asked); wcsv(RES / "turns.csv", turns); wcsv(RES / "remake.csv", rem)
    g = G()[:, 0]; wcsv(DATA / "first_run_40_people.csv", [{"person": i + 1, "guess": float(g[i]), "chance_to_answer": float(chance(g[i])), "answered": int(u[i, 0] < chance(g[i]))} for i in range(ASK)])

    # 図1：かたよりごとの外れ
    src = SRC % "乱数の種 3489・3499"; fig, ax = plt.subplots(figsize=(8.8, 4.8)); show = [r for r in leans if r["lean"] <= 1.5]; x = [r["lean"] for r in show]; z = np.linspace(.8, 1.5, 141)
    ax.plot(z, [100 * abs(many(v) - 1) for v in z], color=GRAY, ls="--", lw=1.3, label="式（人がとても多いとき）"); ax.plot(z, 100 * np.abs(z - 1), color=GRAY, ls="--", lw=1.3)
    for k, col, mk, l in (("miss_all", BLUE, "o", "40人全員が答える"), ("miss", PINK, "s", "答えた人だけ（大きい見当ほど答えない）")):
        m, e = err(show, k); ax.errorbar(x, m, e, color=col, marker=mk, lw=1.7, label=l, **EB)
    t = out["turn"]["lean"]; ax.axvline(t, color=INK, ls=":", lw=1.3); ax.text(t + .01, 47, "%.2f倍で入れかわる\n右では答えた人だけの方が近い" % round_half_up(t, 2), fontsize=10, va="top")
    ax.set_ylim(0, 54); ax.set_xlim(.79, 1.51); ax.set_xlabel("全員に共通のかたより（本当の数の何倍を中心に言うか。1倍はかたよりなし）"); ax.set_ylabel("真ん中の値の外れ（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0))
    ax.set_title("答えた人だけの方が近くなるのは、全員が1割あまり多めに言う場から"); save(fig, "a3499_by_lean.png", src + "。40人に聞く。20,000回の平均")

    # 図2：入れかわる所
    fig, ax = plt.subplots(figsize=(9, 6)); show = turns[:-1]; y = np.arange(len(show))[::-1]
    for i, r in zip(y, show):
        ax.plot([r["low"], r["high"]], [i, i], color=INK, lw=1); ax.plot(r["lean"], i, "o", mfc=INK if i == y[0] else "white", mec=INK, ms=8); left = r["lean"] < 1; ax.text(r["low"] - .012 if left else r["high"] + .015, i, "%.2f倍" % round_half_up(r["lean"], 2), va="center", ha="right" if left else "left", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in show]); ax.set_xlim(.75, 1.5); ax.set_xlabel("答えた人だけの方が近くなり始めるかたより（倍）。点線の1倍はかたよりなし")
    ax.set_title("入れかわる所は、散らばり・答えにくさ・似かよりで動く"); save(fig, "a3499_turning_points.png", src + "。20,000回の平均。差の幅（95%）が0をまたぐ範囲は、どれも印の大きさほど", y=.0)

    # 図3：かたよりなしで、どれだけ低く出るか
    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(how))[::-1]; m, e = err(how, "shift"); ax.barh(y, m, .6, color=PINK, xerr=e, error_kw=EB, label="答えた人だけの真ん中の値")
    r = [out["rule"]["shift_by_power"][k] for k in ("0.5", "1.0", "2.0", "3.0", "4.0", "8.0")]
    for i, (yy, v) in enumerate(zip(y[:6], r)):
        ax.plot([v, v], [yy - .38, yy + .38], color=GRAY, ls="--", lw=2, label="式（人がとても多いとき）" if i == 0 else None)
    for i, q in zip(y, how):
        v = q["shift_mean"]; ax.text(q["shift_low"] - 1.2 if v < 0 else q["shift_high"] + .8, i, pm(v) + "%", va="center", ha="right" if v < 0 else "left", fontsize=9.5)
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-40, 40); ax.set_yticks(y); ax.set_yticklabels([q["name"] + ("（主）" if q["name"] == "見当の2乗" else "") for q in how]); ax.set_xlabel("本当の数より低く出る（左）・高く出る（右）（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("かたよりのない場で、答えにくさの置き方ごとのずれ"); save(fig, "a3499_shift_by_rule.png", src + "。40人に聞く。20,000回の平均。黒い細い線は平均の確かさの幅（95%）", y=-.03)
    print(json.dumps({k: out[k] for k in ("rule", "main", "turn", "at_turn", "remake", "turns")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
