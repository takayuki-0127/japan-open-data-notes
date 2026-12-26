"""3824 ゆれる棒は、両端から5%以内に1回りの時間の何%いて、回す棒に近い側の端と遠い側の端とで何倍違うか（四つの棒の仕掛け）

回す棒を同じ速さで回し、ゆれる棒の角度が両端から「ゆれ幅の5%」以内にある時間を数える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, tight, turn, ends, swing, go_back_ratio, near_ends, share_band, median_band, field_check, rounded, round_half_up, q_inv, FIELD_EXPECTED,
                    FIELD_SEED, DRAWS, SETS, STEPS, RES, DATA, save, BLUE, ORANGE, GREEN, BROWN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3824）。4本の棒の仕掛け20,000組、乱数の種 3813"

def med(x):
    return float(q_inv(x, 0.5)) if len(x) else float("nan")


def pc(h):
    return float(np.mean(h) * 100)


def tens(x):
    """10%点と90%点"""
    return [float(q_inv(x, .1)), float(q_inv(x, .9))]


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        w.writerows([[f"{round_half_up(r[k], 6):.6f}" if isinstance(r[k], float) else r[k] for k in ks] for r in rows])


PLACES = {"10〜20cmから選ぶ": dict(low=10., high=20.), "2〜20cmから選ぶ": dict(low=2., high=20.), "8〜12cmから選ぶ": dict(low=8., high=12.),
          "短い棒ほど出やすい": dict(how="short"), "1cmおきの長さだけ": dict(how="whole"), "きつい所のない組だけ": dict(only=True)}


def place(only=False, **kw):
    """決まりを1つ変えた組20,000（400,000組から選び直す）"""
    q = field(draws=DRAWS * 2, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def pins(bars, deg, crossed=False):
    """回す棒が deg 度のときの、4つのピンの位置（台の左・回す棒の先・ゆれる棒の先・台の右）"""
    a, b, c, d = bars; p = turn(np.array([bars]), 7200, crossed); i = int(round(deg * 20)) % 7200; o = p[2][0, i]
    A = np.array([a * np.cos(p[0][i]), a * np.sin(p[0][i])]); return np.array([[0, 0], A, [d + c * np.cos(o), c * np.sin(o)], [d, 0]])


def draw_bars_on(ax, P, alpha=1., lw=5, names=True):
    for i, (k, col, n) in enumerate([((0, 3), BROWN, "台の棒"), ((0, 1), ORANGE, "回す棒"), ((1, 2), GREEN, "つなぐ棒"), ((3, 2), BLUE, "ゆれる棒")]):
        ax.plot(P[list(k), 0], P[list(k), 1], color=col, lw=lw, alpha=alpha, solid_capstyle="round", label=n if names else None, zorder=2)
    ax.plot(P[:, 0], P[:, 1], "o", color="white", mec=INK, ms=6, alpha=alpha, zorder=4)


def mean_band(x):
    x = np.asarray(x, float); e = 1.96 * x.std() / np.sqrt(len(x)); return float(x.mean()), float(x.mean() - e), float(x.mean() + e)


def wave(part):
    """なめらかな波の往復なら、両端から part 以内にいる時間の合計（%、式）"""
    return float(4 * np.degrees(np.arccos(1 - 2 * part)) / 360 * 100)


def scene(q, part=.05, steps=STEPS):
    far, near = near_ends(q, part, steps); y = near / far; z = np.maximum(near, far) / np.minimum(near, far)
    r = {"sets": len(q), "both": mean_band(near + far), "near_mean": float(near.mean()), "far_mean": float(far.mean()), "near_over_far": median_band(y), "near_over_far_10_90": tens(y), "longer_over_shorter": med(z),
         "near_longer": share_band(near > far), "far_longer_sets": int((far > near).sum()), "same_sets": int((far == near).sum()), "over1.5": share_band(y > 1.5)}
    return r, near, far


def main():
    out = {"field_check": checked()}; q = field(); r, near, far = scene(q); out["main"] = r; s = near + far; y = near / far; g = go_back_ratio(q); w = swing(q)
    r.update({"both_med": med(s), "both_10_90": tens(s), "wave": wave(.05), "both_over_wave": pc(s > wave(.05)), "near_10_90": tens(near), "far_10_90": tens(far), "over2": pc(y > 2), "over3": pc(y > 3)})
    m = far > near
    out["far_longer"] = {"sets": int(m.sum()), "bars_med": [med(q[m, k]) for k in range(4)], "bars_med_all": [med(q[:, k]) for k in range(4)], "near_over_far_med": med(y[m]), "near_over_far_min": float(y[m].min()), "near_over_far_max": float(y[m].max()),
                         "crank_over_ground_med": med(q[m, 0] / q[m, 3]), "crank_over_ground_med_all": med(q[:, 0] / q[:, 3])}
    out["go_back"] = {n: {"sets": int(k.sum()), "near_over_far": med(y[k]), "both_mean": float(s[k].mean())} for n, k in (("1.1倍以内", g <= 1.1), ("1.1〜1.5倍", (g > 1.1) & (g <= 1.5)), ("1.5〜2倍", (g > 1.5) & (g <= 2)), ("2倍超", g > 2))}
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable"); out["go_back_rank_corr"] = float(np.corrcoef(rank(y), rank(g))[0, 1])
    out["tight"] = {n: {"sets": int(k.sum()), "near_over_far": med(y[k]), "both_mean": float(s[k].mean())} for n, k in (("きつい所のある組", tight(q)), ("ない組", ~tight(q)))}
    out["line"] = {f"{int(p * 100)}%": {**scene(q, p)[0], "wave": wave(p)} for p in (.02, .05, .1)}
    out["steps"] = {str(360 / k): scene(q, steps=k)[0] for k in (360, 720, 1440, 2880)}
    out["remake"] = {str(k): scene(field(FIELD_SEED * 100 + k))[0] for k in range(1, 6)}
    out["places"] = {n: scene(place(**kw))[0] for n, kw in PLACES.items()}
    dump(out, "a3824_main.json")
    row = lambda n, v: {"rule": n, "sets": v["sets"], "both_mean_pct": v["both"][0], "near_mean_pct": v["near_mean"], "far_mean_pct": v["far_mean"], "near_over_far_median": v["near_over_far"][0], "near_over_far_10pct": v["near_over_far_10_90"][0], "near_over_far_90pct": v["near_over_far_10_90"][1], "near_longer_pct": v["near_longer"][0], "far_longer_sets": v["far_longer_sets"]}
    wcsv(RES / "places.csv", [row("主な場", r)] + [row(n, v) for n, v in out["places"].items()] + [row(f"作り直し{k}", v) for k, v in out["remake"].items()] + [row(f"端から{k}", v) for k, v in out["line"].items()] + [row(f"{k}度おき", v) for k, v in out["steps"].items()])
    wcsv(DATA / "per_set.csv", [{"set": i + 1, **{c: float(q[i, j]) for j, c in enumerate("abcd")}, "near_pct": float(near[i]), "far_pct": float(far[i]), "swing_deg": float(w[i])} for i in range(SETS)])
    figures(out, q, near, far)


def figures(out, q, near, far):
    # ---- 図1：1組目 ----
    lo, hi = (float(v[0]) for v in ends(q[:1])); o = np.degrees(turn(q[:1])[2][0]); deg = np.arange(STEPS) / 2; w = .05 * (hi - lo)
    P = [pins(q[0], deg[int(k)]) for k in (o.argmax(), o.argmin())]; fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})
    draw_bars_on(a0, P[0]); draw_bars_on(a0, P[1], alpha=.28, names=False); a0.set_aspect("equal"); a0.set_ylim(-5, 14.5); a0.set_xlabel("横（cm）"); a0.set_ylabel("縦（cm）"); a0.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    a0.set_title("濃い絵：近い側の端　薄い絵：遠い側の端", fontsize=11)
    a1.axhspan(hi - w, hi, color=BLUE, alpha=.18, lw=0); a1.axhspan(lo, lo + w, color=BLUE, alpha=.18, lw=0); a1.plot(deg, o, color=BLUE, lw=2)
    for k, fc, e, n in ((o >= hi - w, BLUE, near[0], "近い側の端のそば"), (o <= lo + w, "white", far[0], "遠い側の端のそば")):
        i = np.flatnonzero(k)[::6]; a1.plot(deg[i], o[i], "o", ms=6, mfc=fc, mec=BLUE, mew=1.5, ls="", label=f"{n}　{round_half_up(e, 1):.1f}%")
    a1.set_xlim(0, 360); a1.set_xticks(range(0, 361, 60)); a1.set_ylim(lo - 8, hi + 34); a1.set_xlabel("回す棒の角度（度。同じ速さで回すので、時間と同じ）"); a1.set_ylabel("ゆれる棒の角度（度）"); a1.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)
    a1.set_title(f"端のそばにいる時間は、この組では近い側が {round_half_up(near[0] / far[0], 2):.2f}倍", fontsize=12); fig.tight_layout(); save(fig, "a3824_one_turn.png", SRC + "。1組目の仕掛け（全体と同じく、近い側のほうが長い組）。色の帯は端からゆれ幅の5%以内")
    # ---- 図2：散らばり ----
    fig, ax = plt.subplots(figsize=(7, 6)); ax.plot(far, near, "o", ms=2.6, color=LIGHT, alpha=.5, mew=0, rasterized=True); k = far > near; ax.plot(far[k], near[k], "o", ms=4, color=GRAY, mew=0, label=f"遠い側のほうが長い組（20,000組のうち{int(k.sum())}組）")
    ax.plot([0, 40], [0, 40], color=INK, lw=1, ls="--"); ax.text(17.4, 13, "同じ長さの線", fontsize=9.5); v = wave(.05) / 2; ax.plot(v, v, "D", ms=8, mfc="white", mec=INK, label=f"なめらかな波の往復（式）　どちらも{round_half_up(v, 1):.1f}%"); ax.plot(out["main"]["far_mean"], out["main"]["near_mean"], "o", ms=10, color=BLUE, label=f"平均　近い側{round_half_up(out['main']['near_mean'], 1):.1f}%・遠い側{round_half_up(out['main']['far_mean'], 1):.1f}%")
    top = float(np.ceil(near.max() / 5) * 5); ax.set_xlim(0, 22); ax.set_ylim(0, top + 11); ax.set_xlabel("遠い側の端のそばにいる時間（%）"); ax.set_ylabel("近い側の端のそばにいる時間（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("ほとんどの組が線より上（5〜20cmから選ぶこの場）"); save(fig, "a3824_near_far.png", SRC)
    # ---- 図3：置き方 ----
    rows = [("主な場（5〜20cm）", out["main"], BLUE)] + [(n, d, GRAY) for n, d in out["places"].items()]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True); y = np.arange(len(rows)); c = [r[2] for r in rows]
    a0.barh(y, [r[1]["near_mean"] for r in rows], color=c, height=.55); a0.barh(y, [r[1]["far_mean"] for r in rows], left=[r[1]["near_mean"] for r in rows], color="white", edgecolor=c, height=.55, lw=1.8)
    for i, r in enumerate(rows):
        a0.text(r[1]["both"][0] + .7, i, f"計{round_half_up(r[1]['both'][0], 1):.1f}%", va="center", fontsize=10); a0.text(r[1]["near_mean"] / 2, i, f"{round_half_up(r[1]['near_mean'], 1):.1f}", ha="center", va="center", color="white"); a0.text(r[1]["near_mean"] + r[1]["far_mean"] / 2, i, f"{round_half_up(r[1]['far_mean'], 1):.1f}", ha="center", va="center")
        v = r[1]["near_over_far"][0]; a1.plot(r[1]["near_over_far_10_90"], [i, i], color=r[2], lw=3, alpha=.4, solid_capstyle="round", label="10%点から90%点" if i == 0 else None); a1.plot(v, i, "o", ms=10, color=r[2], label="真ん中の値" if i == 0 else None); a1.text(v, i - .28, f"{round_half_up(v, 2):.2f}倍", ha="center", fontsize=10)
    v = wave(.05); a0.axvline(v, color=INK, ls=":", lw=1.3, zorder=.5); a0.text(v + .3, -.62, f"なめらかな波 {round_half_up(v, 1):.1f}%", fontsize=9); a0.set_xlim(0, 50); a0.set_yticks(y); a0.set_yticklabels([r[0] for r in rows]); a0.set_ylim(len(rows) - .5, -.85); a0.set_xlabel("端のそばにいる時間（%。塗りは近い側、白抜きは遠い側）"); a0.set_title("合計は、どの選び方でも波より多い", fontsize=12)
    a1.axvline(1, color=INK, ls=":", lw=1.3); a1.set_xscale("log"); a1.set_xticks([1, 2, 3, 5, 10]); a1.set_xticklabels(["1", "2", "3", "5", "10"]); a1.minorticks_off(); a1.set_xlim(.9, max(12, max(r[1]["near_over_far_10_90"][1] for r in rows) * 1.1)); a1.set_xlabel("近い側÷遠い側（倍、倍率で並べた軸）"); a1.legend(frameon=False, loc="lower right"); a1.set_title("近い側と遠い側の比は、選び方で大きく動く", fontsize=12)
    fig.tight_layout(); save(fig, "a3824_places.png", SRC)


if __name__ == "__main__":
    main()
