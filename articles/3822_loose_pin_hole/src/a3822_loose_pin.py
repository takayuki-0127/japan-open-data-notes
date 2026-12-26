"""3822 ピンの穴に0.5mmのあそびがあると、ゆれる棒の角度のぶれは、いちばんぶれる位置ではふだんの位置の何倍か（四つの棒の仕掛け）

ぶれ＝4つのピンが穴の中でそろって寄ったときの、ゆれる棒の角度の端から端まで（ずれが小さいときの式）。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, tight, turn, by_batch, play, pin_angle_ends, share_band, median_band, median_ratio_band, field_check, rounded, round_half_up, q_inv, FIELD_EXPECTED,
                    FIELD_SEED, DRAWS, SETS, STEPS, RES, DATA, save, BLUE, ORANGE, GREEN, BROWN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3822）。4本の棒の仕掛け20,000組、乱数の種 3813"
GAP = .05                      # 穴の直径がピンより大きい分（cm）
SEED = 3822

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


def scene(q, steps=STEPS, gap=GAP):
    m, u = play(q, gap, steps); x = m / u; t = tight(q)
    r = {"sets": len(q), "ratio": median_band(x), "ratio_10_90": tens(x), "worst_deg": median_band(m), "usual_deg": median_band(u), "worst_over_usual_of_medians": med(m) / med(u), "over3": share_band(x > 3), "to1.5": share_band(x <= 1.5)}
    if t.any() and not t.all():
        r.update({"ratio_tight": med(x[t]), "ratio_not_tight": med(x[~t])})
    return r, m, u


def shake(q, k, times, rng, r=GAP / 2, size=2000):
    """4つのピンを穴の中ででたらめに動かした、ゆれる棒の角度の散らばり（標準偏差、度）。k は組ごとの刻みの番号"""
    s = []
    for h in range(0, len(q), size):
        p = q[h:h + size]; a, b, c, d = p.T; t, _, o = turn(p); i = np.arange(len(p)); kk = k[h:h + size]; base = o[i, kk]; v = []
        for _ in range(times):
            e = r * np.sqrt(rng.random((4, len(p)))) * np.exp(2j * np.pi * rng.random((4, len(p))))
            D = a * np.exp(1j * t[kk]) + e[0] + e[1] - d - e[2] - e[3]; R = np.abs(D); w = (R * R + c * c - b * b) / (2 * R * c)
            v.append(np.where(np.abs(w) <= 1, np.angle(np.exp(1j * (np.angle(D) - np.arccos(np.clip(w, -1, 1)) - base))), np.nan))
        s.append(np.array(v))
    v = np.concatenate(s, 1); return np.degrees(np.nanstd(v, 0)), np.isnan(v).any(0)


def exact(q, k, gap=GAP):
    """式の近似を使わず、4つのあそびがつなぐ棒の向きにそろって寄ったときの、角度の端から端まで（度）。輪が閉じない組は nan"""
    a, b, c, d = q.T; D = a * np.exp(1j * k * 2 * np.pi / STEPS) - d; R = np.abs(D); g = []
    for s in (-1, 1):
        L = b + s * 2 * gap; w = (R * R + c * c - L * L) / (2 * R * c); g.append(np.where(np.abs(w) <= 1, np.arccos(np.clip(w, -1, 1)), np.nan))
    return np.degrees(np.abs(g[1] - g[0]))


def main():
    out = {"field_check": checked()}; q = field(); r, m, u = scene(q); out["main"] = r; x = m / u
    r["worst_over_usual_of_medians"] = median_ratio_band(m, u, SEED)
    lo, hi = pin_angle_ends(q); s0, s1 = np.sin(np.radians(lo)), np.sin(np.radians(hi))
    formula = np.degrees(4 * GAP / (q[:, 2] * np.minimum(s0, s1)))      # いちばんぶれる位置は、2本の間の角度がいちばん小さいか大きい所（式）
    out["worst_place"] = {"formula_max_rel_diff": float(np.abs(formula / m - 1).max()), "at_nearest_pct": pc(s0 < s1), "at_farthest_pct": pc(s0 > s1)}
    def part(p):
        t, l, o = turn(p); w = 1 / np.abs(np.sin(l - o)); s = np.sort(w, 1); v = s[:, (STEPS - 1) // 2]
        return (w > 1.5 * v[:, None]).mean(1) * 100, (w > 2 * v[:, None]).mean(1) * 100, s[:, -1] / s[:, 0], v / s[:, 0], np.abs(np.sin(l - o)).argmin(1), np.argsort(w, 1)[:, (STEPS - 1) // 2]
    t15, t2, wm, vm, kw, ku = by_batch(part, q)
    out["how_long"] = {"over1.5_mean_pct": float(t15.mean()), "over1.5_med_pct": med(t15), "over2_mean_pct": float(t2.mean()), "over2_med_pct": med(t2)}
    out["least_place"] = {"worst_over_least_med": med(wm), "usual_over_least_med": med(vm)}
    out["gap"] = {f"{g}mm": scene(q, gap=g / 10)[0] for g in (.2, .5, 1.)}
    # ---- 式を使わない確かめ ----
    rng = np.random.default_rng([SEED, 1]); n = 2000; A, na = shake(q[:n], kw[:n], 400, rng); B, nb = shake(q[:n], ku[:n], 400, rng)
    out["shake_first2000"] = {"times": 400, "ratio_med": med(A / B), "formula_ratio_med": med(x[:n]), "sd_worst_med": med(A), "sd_usual_med": med(B), "formula_sd_worst_med": med(m[:n]) / 8, "formula_sd_usual_med": med(u[:n]) / 8, "not_closed": int(na.sum() + nb.sum())}
    top = np.argsort(-m)[:SETS // 100]; T, nt = shake(q[top], kw[top], 4000, rng); e = exact(q, kw); ok = np.isfinite(e); f = m[ok] / e[ok]
    out["shake_worst1pct"] = {"sets": len(top), "times": 4000, "worst_deg_from": float(m[top].min()), "worst_deg_to": float(m[top].max()), "sd_over_formula_med": med(T / (m[top] / 8)), "sd_over_formula_10_90": tens(T / (m[top] / 8)), "sd_over_formula_max": float((T / (m[top] / 8)).max()), "not_closed": int(nt.sum())}
    out["exact"] = {"not_closed": int((~ok).sum()), "all_exact_over_formula_med": med(1 / f), "all_over_1pct_diff": pc(np.abs(1 / f - 1) > .01), "exact_ratio_med": med(np.where(ok, e, np.inf) / exact(q, ku)), "exact_ratio_med_closed_only": med((e / exact(q, ku))[ok]),
                    "worst1pct_exact_over_formula_med": med(e[top][np.isfinite(e[top])] / m[top][np.isfinite(e[top])]), "worst1pct_exact_over_formula_max": float(np.nanmax(e[top] / m[top])), "worst1pct_not_closed": int((~np.isfinite(e[top])).sum())}
    out["remake"] = {str(k): scene(field(FIELD_SEED * 100 + k))[0] for k in range(1, 6)}
    out["places"] = {n: scene(place(**kw))[0] for n, kw in PLACES.items()}
    out["steps"] = {str(360 / s): scene(q, s)[0] for s in (360, 720, 1440, 2880)}
    dump(out, "a3822_main.json")
    row = lambda n, v: {"rule": n, "sets": v["sets"], "ratio_median": v["ratio"][0], "ratio_band_low": v["ratio"][1], "ratio_band_high": v["ratio"][2], "ratio_10pct": v["ratio_10_90"][0], "ratio_90pct": v["ratio_10_90"][1], "worst_median_deg": v["worst_deg"][0], "usual_median_deg": v["usual_deg"][0], "over3_pct": v["over3"][0]}
    wcsv(RES / "places.csv", [row("主な場", r)] + [row(n, v) for n, v in out["places"].items()] + [row(f"作り直し{k}", v) for k, v in out["remake"].items()] + [row(f"{k}度おき", v) for k, v in out["steps"].items()] + [row(f"あそび{k}", v) for k, v in out["gap"].items()])
    wcsv(DATA / "per_set.csv", [{"set": i + 1, **{c: float(q[i, j]) for j, c in enumerate("abcd")}, "worst_deg": float(m[i]), "usual_deg": float(u[i]), "ratio": float(x[i])} for i in range(SETS)])
    figures(out, q, x, m, u, kw)


def figures(out, q, x, m, u, kw):
    # ---- 図1：1組目の1回り ----
    t, l, o = turn(q[:1]); w = np.degrees(4 * GAP / (q[0, 2] * np.abs(np.sin(l - o))))[0]; deg = np.degrees(t); k = int(kw[0]); j = int(np.argmin(np.abs(w - u[0])))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.35]}); draw_bars_on(a0, pins(q[0], deg[k])); draw_bars_on(a0, pins(q[0], deg[j]), alpha=.28, names=False)
    a0.set_aspect("equal"); a0.set_ylim(-7.5, 13.5); a0.set_xlabel("横（cm）"); a0.set_ylabel("縦（cm）"); a0.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); a0.set_title("濃い絵：いちばんぶれる位置　薄い絵：ふだんの位置", fontsize=11)
    a1.plot(deg, w, color=BLUE, lw=2); a1.axhline(u[0], color=BLUE, ls="--", lw=1); a1.plot(deg[k], w[k], "o", ms=11, color=BLUE, zorder=5, clip_on=False, label=f"いちばんぶれる位置　{round_half_up(m[0], 2):.2f}度"); a1.plot(deg[j], w[j], "o", ms=11, mfc="white", mec=BLUE, mew=2.2, zorder=5, label=f"ふだん（1回りの真ん中の値）　{round_half_up(u[0], 2):.2f}度")
    a1.set_xlim(0, 360); a1.set_xticks(range(0, 361, 60)); a1.set_ylim(0, 6.2); a1.set_xlabel("回す棒の角度（度）"); a1.set_ylabel("ゆれる棒の角度のぶれ（度）"); a1.legend(frameon=False, loc="upper right"); a1.set_title(f"同じ0.5mmのあそびでも、この組では {round_half_up(x[0], 2):.2f}倍ぶれる位置がある", fontsize=12)
    fig.tight_layout(); save(fig, "a3822_one_turn.png", SRC + "。1組目の仕掛け（全体と同じ向きの組。倍率は真ん中の値2.37倍に近い）")
    # ---- 図2：倍率の分布 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); h, e, _ = ax.hist(np.minimum(x, 10.1), bins=np.arange(1, 10.3, .25), color=LIGHT, edgecolor="white"); v = out["main"]["ratio"][0]; ax.axvline(v, ymax=.9, color=BLUE, lw=2); ax.text(v + .1, h.max() * .93, f"真ん中の値 {round_half_up(v, 2):.2f}倍", color=BLUE)
    for z, n in zip(out["main"]["ratio_10_90"], ("10%点", "90%点")):
        ax.axvline(z, color=INK, ls=":", lw=1.2); ax.text(z + .08, h.max() * (1.05 if n == "10%点" else .4), f"{n} {round_half_up(z, 2):.2f}倍", fontsize=10)
    ax.set_xlim(1, 10.3); ax.set_ylim(0, h.max() * 1.12); ax.set_xticks(range(1, 11)); ax.set_xticklabels([str(i) for i in range(1, 10)] + ["10倍超"]); ax.set_xlabel("いちばんぶれる位置のぶれ÷ふだんのぶれ（倍）"); ax.set_ylabel("仕掛けの数（組）"); ax.set_title("倍率は仕掛けごとに大きく散らばる（5〜20cmから選ぶこの場）"); save(fig, "a3822_ratio_spread.png", SRC)
    # ---- 図3：置き方 ----
    R = out["main"]; rows = [("主な場（5〜20cm）", R["ratio"][0], *R["ratio_10_90"], BLUE)] + [(n, d["ratio"][0], *d["ratio_10_90"], GRAY) for n, d in out["places"].items()]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for i, (n, v, a, b, c) in enumerate(rows):
        ax.plot([a, b], [i, i], color=c, lw=3, alpha=.4, solid_capstyle="round", label="10%点から90%点" if i == 0 else None); ax.plot(v, i, "o", ms=10, color=c, label="真ん中の値" if i == 0 else None); ax.text(v, i - .26, f"{round_half_up(v, 2):.2f}倍", ha="center", fontsize=10)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.7); ax.set_xscale("log"); ax.set_xticks([1, 1.5, 2, 3, 5, 10, 20]); ax.set_xticklabels(["1", "1.5", "2", "3", "5", "10", "20"]); ax.minorticks_off(); ax.set_xlim(1, 27); ax.set_xlabel("いちばんぶれる位置のぶれ÷ふだんのぶれ（倍、倍率で並べた軸）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("長さの範囲（上÷下）がせまいほど、倍率が大きい"); save(fig, "a3822_places.png", SRC)


if __name__ == "__main__":
    main()
