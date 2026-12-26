"""3821 つなぐ棒の真ん中に付けた印と、2倍に延ばした先に付けた印とで、1回りの3分の1の間ほぼまっすぐに動く仕掛けは何%ずつか（四つの棒の仕掛け）

外れ＝回す棒が120度進む間の、始めと終わりを結ぶ線からのいちばん大きい離れ÷その線の長さ。始める位置を全部ためして、いちばん小さい所をとる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, draw_bars, swings, tight, turn, ends, straight_miss, share_band, median_band, field_check, rounded, round_half_up, q_inv, FIELD_EXPECTED,
                    FIELD_SEED, DRAWS, SETS, RES, DATA, save, BLUE, ORANGE, GREEN, BROWN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3821）。4本の棒の仕掛け、乱数の種 3813"
USE = 5_000                    # 計算が重いので、主に見る組の先頭から使う数
LINES = (1, 2, 3, 4, 5)        # 外れの線（%）
MID, FAR = .5, 2.              # つなぐ棒の真ん中と、2倍に延ばした先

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


def pair(q, steps=360, part=3):
    """2つの印の外れと進む長さ、同じ組で比べた値"""
    (x, gx), (y, gy) = straight_miss(q, MID, steps, part), straight_miss(q, FAR, steps, part)
    r = {"sets": len(q), "mid_within3": share_band(x <= 3), "far_within3": share_band(y <= 3), "mid_miss_med": med(x), "far_miss_med": med(y), "mid_straighter": share_band(x < y)}
    return r, x, y, gx, gy


def best_part(q, reach, steps=360):
    """いちばんまっすぐな120度の始めの番号と、その間に線に沿って戻る長さ÷進む長さ（%）"""
    m = steps // 3; first, back = [], []
    for h in range(0, len(q), 500):
        p = q[h:h + 500]; t, l, _ = turn(p, steps); z = p[:, :1] * np.exp(1j * t) + reach * p[:, 1:2] * np.exp(1j * l); z = np.concatenate([z, z[:, :m]], 1)
        s = z[:, :steps]; e = z[:, m:] - s; n = np.maximum(np.abs(e), 1e-12); u = np.conj(e / n); w = np.zeros(n.shape)
        for k in range(1, m):
            np.maximum(w, np.abs(((z[:, k:k + steps] - s) * u).imag), out=w)
        i = (w / n).argmin(1); r = np.arange(len(p)); along = np.array([((z[r, i + k] - z[r, i]) * u[r, i]).real for k in range(m + 1)])
        first.append(i); back.append(-np.minimum(np.diff(along, axis=0), 0).sum(0) / n[r, i] * 100)
    return np.concatenate(first), np.concatenate(back)


def miss_from(p, reach, start, inner):
    """始めの角度 start［組×候補］（度）から120度進む間の外れ（%）。間を inner に分けて読む"""
    a, b, c, d = (p[:, i][:, None, None] for i in range(4)); t = np.radians(start[:, :, None] + np.linspace(0, 120, inner + 1))
    ex, ey = a * np.cos(t) - d, a * np.sin(t); r = np.hypot(ex, ey); o = np.pi + np.arctan2(-ey, -ex) - np.arccos(np.clip((r * r + c * c - b * b) / (2 * r * c), -1, 1))
    A = a * np.exp(1j * t); z = A + reach * (d + c * np.exp(1j * o) - A); e = z[:, :, -1:] - z[:, :, :1]
    return np.abs(((z - z[:, :, :1]) * np.conj(e)).imag).max(2) / np.maximum(np.abs(e[:, :, 0]) ** 2, 1e-24) * 100


NEAR = (2.9, 4.5)              # 1度おきの外れがこの間の組だけ、細かい刻みで数え直す（細かくして動くのは0.2ポイント足らず）


def settle(q, reach, x, keep=4):
    """始める角度を1度の間で細かく探し続けたときの外れ（%）。外れの小さい所4つのまわりを、1度→約0.002度まで狭める"""
    x = x.copy(); near = np.flatnonzero((x > NEAR[0]) & (x < NEAR[1]))
    for h in range(0, len(near), 25):
        j = near[h:h + 25]; p = q[j]; r = miss_from(p, reach, np.broadcast_to(np.arange(360.), (len(p), 360)), 120)
        low = np.where((r <= np.roll(r, 1, 1)) & (r <= np.roll(r, -1, 1)), r, np.inf); s = np.argsort(low, 1)[:, :keep].astype(float); w = 1.
        for m in (17, 9, 9, 9):
            k = np.linspace(-w, w, m); v = miss_from(p, reach, (s[:, :, None] + k).reshape(len(p), -1), 480).reshape(len(p), keep, m); s = s + k[v.argmin(2)]; w = 2 * w / (m - 1)
        x[j] = v.min(2).min(1)
    return x, near


def fine_steps(q, x, y):
    """先頭の1,000組は0.125度おきと、細かく探し続けた値。5,000組は細かく探し続けた値"""
    r = {"near_range_pct": NEAR}
    for n, k, v in (("mid", MID, x), ("far", FAR, y)):
        s, near = settle(q, k, v); one = near[near < 1000]; f = straight_miss(q[one], k, 2880)[0]
        r[n] = {"step0.125_first1000": float(((v[:1000] <= NEAR[0]).sum() + (f <= 3).sum()) / 10), "settled_first1000": pc(s[:1000] <= 3), "settled_all": share_band(s <= 3),
                "near_sets": len(near), "max_drop_pt": float((v - s)[near].max())}
    return r


def zeros():
    """0%と出た所を、別の種（99）の20,000組ずつで数え直す。当てはまる組の数と、いちばん小さい外れ"""
    n = SETS; f = lambda **kw: field(99, draws=400_000, sets=n, **kw); main_sets = f(); c = draw_bars(99, 2_000_000); c = c[swings(c)]; c = c[~tight(c)][:n]
    cells = {"真ん中の印・1%以内": (main_sets, MID, 3, 1), "0.25倍の所・3%以内": (main_sets, .25, 3, 3), "真ん中の印・半回り（180度）・3%以内": (main_sets, MID, 2, 3),
             "10〜20cm・真ん中の印・3%以内": (f(low=10., high=20.), MID, 3, 3), "8〜12cm・真ん中の印・3%以内": (f(low=8., high=12.), MID, 3, 3), "きつい所のない組・真ん中の印・3%以内": (c, MID, 3, 3)}
    out = {}
    for k, (q, reach, part, line) in cells.items():
        v = straight_miss(q, reach, 360, part)[0]; out[k] = {"sets": len(q), "hit_sets": int((v <= line).sum()), "smallest_miss_pct": float(v.min())}
        if part == 3 and line == 3:
            s = settle(q, reach, v)[0]; out[k].update({"settled_hit_sets": int((s <= 3).sum()), "settled_smallest_miss_pct": float(s.min())})
    return out


def pin_arc(q, steps=360):
    """つなぎ目（ゆれる棒の先）は丸い弧の上を動く。弧の式だけで、外れの最小（%）と、その120度の間に動く弧の広さ（度）を出す。
    始めと終わりの角度の真ん中から x 度の所の、線からの離れ÷線の長さ＝|cos x−cos h|÷(2 sin h)（h は始めと終わりの角度の差の半分）"""
    m = steps // 3; o = turn(q, steps)[2]; o = np.concatenate([o, o[:, :m]], 1); s, e = o[:, :steps], o[:, m:]; lo, hi = np.minimum(s, e), np.maximum(s, e)
    for k in range(1, m):
        v = o[:, k:k + steps]; lo = np.minimum(lo, v); hi = np.maximum(hi, v)
    c, h = (s + e) / 2, np.maximum(np.abs(e - s) / 2, 1e-12); far = np.maximum(np.abs(lo - c), np.abs(hi - c))
    w = np.maximum(1 - np.cos(h), np.cos(h) - np.cos(far)) / (2 * np.sin(h)); i = w.argmin(1); r = np.arange(len(q)); return w[r, i] * 100, np.degrees((hi - lo)[r, i])


def main():
    out = {"field_check": checked()}; q = field(); Q = q[:USE]
    r, x, y, gx, gy = pair(Q); out["main"] = r
    r.update({"mid_miss_med_band": median_band(x), "far_miss_med_band": median_band(y), "mid_miss_10_90": tens(x), "far_miss_10_90": tens(y), "mid_go_med": med(gx), "far_go_med": med(gy),
              "mid_min": float(x.min()), "far_min": float(y.min()), "both_within3": pc((x <= 3) & (y <= 3)), "mid_only": pc((x <= 3) & (y > 3)), "far_only": pc((x > 3) & (y <= 3)), "neither": pc((x > 3) & (y > 3))})
    out["lines"] = {str(v): {"mid": share_band(x <= v), "far": share_band(y <= v), "mid_sets": int((x <= v).sum())} for v in LINES}
    # ---- 印を付ける所 ----
    reach = {}
    for k in (.25, .5, .75, 1., 1.25, 1.5, 2., 3.):
        a, g = (x, gx) if k == MID else (y, gy) if k == FAR else straight_miss(Q, k)
        reach[str(k)] = {"within3": share_band(a <= 3), "miss_med": med(a), "go_med": med(g)}
        if k == 1.:
            f, deg = pin_arc(Q); d = np.abs(f - a)
            out["pin_arc"] = {"same_within_0.01pt": pc(d <= .01), "max_diff_pt": float(d.max()), "formula_within3": pc(f <= 3), "arc_deg_med": med(deg), "arc_deg_10_90": tens(deg)}
    out["reach"] = reach
    out["back"] = {n: {"over1pct": pc(v > 1), "over10pct": pc(v > 10), "med": med(v)} for n, v in ((n, best_part(Q, k)[1]) for n, k in (("真ん中の印", MID), ("つなぎ目", 1.), ("2倍の先の印", FAR)))}
    # ---- 確かめ ----
    b = [(x <= 3), (y <= 3)]
    for i in range(1, 4):
        p = q[i * USE:(i + 1) * USE]; b[0] = np.r_[b[0], straight_miss(p, MID)[0] <= 3]; b[1] = np.r_[b[1], straight_miss(p, FAR)[0] <= 3]
    out["all_20000"] = {"mid_within3": share_band(b[0]), "far_within3": share_band(b[1]), "sets": len(b[0])}
    out["remake"] = {str(k): pair(field(FIELD_SEED * 100 + k)[:USE])[0] for k in range(1, 6)}
    out["places"] = {n: pair(place(**kw)[:USE])[0] for n, kw in PLACES.items()}
    out["steps_first1000"] = {str(360 / s): pair(q[:1000], s)[0] for s in (180, 360, 720, 1440)}
    out["fine_steps"] = fine_steps(Q, x, y); out["zeros_other_seed"] = zeros()
    out["part"] = {"4分の1（90度）": pair(Q, 360, 4)[0], "3分の1（120度）": {k: r[k] for k in ("sets", "mid_within3", "far_within3", "mid_miss_med", "far_miss_med", "mid_straighter")}, "半分（180度）": pair(Q, 360, 2)[0]}
    dump(out, "a3821_main.json")
    ks = ("mid_within3", "far_within3", "mid_straighter")
    row = lambda n, v: {"rule": n, "sets": v["sets"], **{f"{k}_pct": float(v[k][0]) for k in ks}, "mid_miss_median_pct": v["mid_miss_med"], "far_miss_median_pct": v["far_miss_med"]}
    wcsv(RES / "places.csv", [row("主な場", r)] + [row(n, v) for n, v in out["places"].items()] + [row(f"作り直し{k}", v) for k, v in out["remake"].items()] + [row(n, v) for n, v in out["part"].items()])
    wcsv(RES / "reach.csv", [{"reach": float(k), "within3_pct": v["within3"][0], "within3_low": v["within3"][1], "within3_high": v["within3"][2], "miss_median_pct": v["miss_med"], "go_median_cm": v["go_med"]} for k, v in reach.items()])
    wcsv(DATA / "per_set.csv", [{"set": i + 1, **{n: float(Q[i, j]) for j, n in enumerate("abcd")}, "mid_miss_pct": float(x[i]), "far_miss_pct": float(y[i])} for i in range(USE)])
    figures(out, q)


def path(bars, reach, steps=720):
    """印の道と、いちばんまっすぐな120度の始めの番号"""
    a, b = bars[0], bars[1]; t, l, _ = turn(np.array([bars]), steps); z = a * np.exp(1j * t) + reach * b * np.exp(1j * l[0]); m = steps // 3; w = np.r_[z, z[:m]]; best = []
    for i in range(steps):
        s = w[i:i + m + 1]; e = s[-1] - s[0]; best.append(np.abs(((s - s[0]) * np.conj(e)).imag).max() / max(abs(e), 1e-12) ** 2)
    i = int(np.argmin(best)); return z, w[i:i + m + 1], best[i] * 100, i * 360 / steps


def figures(out, q):
    # ---- 図1：2組目の印の道 ----
    fig, ax = plt.subplots(figsize=(8.6, 5.6)); B = q[1]; P = pins(B, 60); draw_bars_on(ax, P); far = P[1] + 2 * (P[2] - P[1]); ax.plot([P[2, 0], far[0]], [P[2, 1], far[1]], color=GREEN, lw=5, alpha=.35, solid_capstyle="round", label="つなぐ棒を延ばした所")
    for k, mfc, n in ((MID, GREEN, "真ん中の印"), (FAR, "white", "2倍の先の印")):
        z, s, v, _ = path(B, k); ax.plot(np.r_[z, z[0]].real, np.r_[z, z[0]].imag, color=GREEN, lw=1); ax.plot(s.real, s.imag, color=GREEN, lw=3.5, alpha=.75); ax.plot([s[0].real, s[-1].real], [s[0].imag, s[-1].imag], color=INK, ls=":", lw=1.3, zorder=5)
        c = P[1] + k * (P[2] - P[1]); ax.plot(*c, "o", ms=11, mfc=mfc, mec=GREEN, mew=2.2, zorder=6, label=f"{n}（いちばんまっすぐな所の外れ {round_half_up(v, 1):.1f}%）")
    ax.set_aspect("equal"); ax.set_xlabel("横（cm）"); ax.set_ylabel("縦（cm）"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, .5), fontsize=9.5)
    ax.set_title("印の通る道と、いちばんまっすぐな3分の1（太い線）"); save(fig, "a3821_paths.png", SRC + "。2組目の仕掛け（全体の真ん中の値と同じく、2倍の先のほうがまっすぐな組から選んだ）。点線は始めと終わりを結ぶ線")
    # ---- 図2：線ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, (v, d) in enumerate(out["lines"].items()):
        for s, k, fc, n in ((-.2, "mid", GREEN, "つなぐ棒の真ん中の印"), (.2, "far", "white", "2倍に延ばした先の印")):
            h = d[k]; ax.bar(i + s, h[0], width=.38, color=fc, edgecolor=GREEN, lw=1.8, label=n if i == 0 else None); ax.errorbar(i + s, h[0], yerr=[[h[0] - h[1]], [h[2] - h[0]]], color=INK, lw=1, capsize=3); ax.text(i + s, h[2] + 1.2, f"{round_half_up(h[0], 1):.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{v}%以内" + ("\n（主な線）" if v == 3 else "") for v in LINES]); ax.set_ylim(0, 100); ax.set_xlabel("「ほぼまっすぐ」とする外れの線"); ax.set_ylabel("当てはまる仕掛け（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("何%かは線の決め方で大きく動く（5〜20cmから選ぶこの場）"); save(fig, "a3821_lines.png", SRC + "。先頭の5,000組。細い縦線は割合の幅", y=-.08)
    # ---- 図3：付ける所・置き方 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ks = [float(k) for k in out["reach"]]; v = [d["within3"][0] for d in out["reach"].values()]; a1.plot(ks, v, color=GREEN, lw=1.5)
    for k, h in zip(ks, v):
        a1.plot(k, h, "o", ms=9, mfc="white" if k == FAR else GREEN, mec=GREEN, mew=2); a1.text(k + (-.1 if k == .25 else .06 if k != 1.5 else 0), h + (2.2 if k == .25 else -5.5 if k <= 1.25 else 3), f"{round_half_up(h, 1):.1f}%", fontsize=9.5, ha="left" if k != 1.5 else "center")
    a1.set_xlim(0, 3.4); a1.set_ylim(-3, 80); a1.set_xticks([0, .5, 1, 1.5, 2, 3]); a1.set_xticklabels(["0", "0.5\n真ん中", "1\nつなぎ目", "1.5", "2", "3"]); a1.set_xlabel("回す棒の先から、つなぐ棒の長さの何倍の所か"); a1.set_ylabel("外れ3%以内の仕掛け（%）"); a1.set_title("延ばすほど増え続けるわけではない", fontsize=12)
    rows = [("主な場（5〜20cm）", out["main"], GREEN)] + [(n, d, GRAY) for n, d in out["places"].items()]
    for i, (n, d, c) in enumerate(rows):
        s, e = d["mid_within3"][0], d["far_within3"][0]; a2.plot([s, e], [i, i], color=c, lw=1.2, zorder=1); a2.plot(s, i, "o", ms=9, color=c, label="真ん中の印" if i == 0 else None); a2.plot(e, i, "o", ms=9, mfc="white", mec=c, mew=2, label="2倍の先の印" if i == 0 else None)
        a2.text(s, i - .24, f"{round_half_up(s, 1):.1f}", ha="center", fontsize=9); a2.text(e, i - .24, f"{round_half_up(e, 1):.1f}", ha="center", fontsize=9)
    a2.set_yticks(range(len(rows))); a2.set_yticklabels([r[0] for r in rows]); a2.set_ylim(len(rows) - .5, -.7); a2.set_xlim(-3, 80); a2.set_xlabel("外れ3%以内の仕掛け（%）"); a2.legend(frameon=False, loc="lower right"); a2.set_title("棒の選び方を変えても、2倍の先のほうが多い", fontsize=12)
    fig.tight_layout(); save(fig, "a3821_reach_places.png", SRC + "。先頭の5,000組（きつい所のない組だけは2,700組あまり）")


if __name__ == "__main__":
    main()
