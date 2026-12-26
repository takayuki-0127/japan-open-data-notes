"""3817 回す棒を同じ速さで回しても、ゆれる棒の行きと帰りの時間は何倍違い、1.5倍より大きく違う仕掛けは何%あるのか？（四つの棒の仕掛け）

行きと帰りの時間は、回す棒とつなぐ棒が一直線に重なる2つの位置の間の、回す棒の角度で決まる（式どおり）。
その長い方÷短い方が、でたらめな組でどう散らばるかを数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, field_check, rounded, round_half_up, q_inv, tight, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS,
                    RES, DATA, save, ends, swing, go_back_ratio, turn, speed, share_band, median_band,
                    BLUE, ORANGE, GREEN, BROWN, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3817）。架空の四つの棒の仕掛け20,000組、乱数の種 3813"
CHANGES = {"10〜20cmの棒だけ": dict(low=10., high=20.), "2〜20cmの棒": dict(low=2., high=20.), "短い棒ほど出やすい": dict(how="short"),
           "1cmおきの長さだけ": dict(how="whole"), "きつい所のない組だけ": dict(only=True), "8〜12cmの棒だけ": dict(low=8., high=12.)}


def place(seed=FIELD_SEED, only=False, **kw):
    """決まりを1つ変えた場の組。400,000組から選び直す（先頭の200,000組は主な場と同じ乱数）"""
    q = field(seed, draws=DRAWS * 2, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def med(x):
    return float(q_inv(x, 0.5))


def pct(h):
    return float(np.mean(h) * 100)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def draw(ax, bars, pin_a, pin_c, alpha=1.0, names=False):
    """仕掛けの絵：台の棒の左の端を原点に置き、回す棒の先 pin_a と、ゆれる棒の先 pin_c（どちらも複素数）を結ぶ"""
    d = bars[3]
    for p, r, col, n in [(0, d, BROWN, "台の棒"), (0, pin_a, ORANGE, "回す棒"), (pin_a, pin_c, GREEN, "つなぐ棒"), (d, pin_c, BLUE, "ゆれる棒")]:
        p, r = complex(p), complex(r)
        ax.plot([p.real, r.real], [p.imag, r.imag], color=col, lw=5, alpha=alpha, solid_capstyle="round", label=n if names else None)
    for p in (0, d, pin_a, pin_c):
        ax.plot(complex(p).real, complex(p).imag, "o", color="white", mec=INK, ms=6, alpha=alpha, zorder=5)
    ax.set_aspect("equal"); ax.axis("off")


def summary(q):
    x = go_back_ratio(q)
    return {"median": med(x), "over15": pct(x > 1.5), "p10": float(q_inv(x, .1)), "p90": float(q_inv(x, .9)), "sets": len(q)}


def main():
    out = {"field_check": checked()}
    q = field(); x = go_back_ratio(q); s = swing(q)
    out["main"] = {**summary(q), "median_band": median_band(x), "over15_band": share_band(x > 1.5), "within11": pct(x <= 1.1),
                   "over2": pct(x > 2), "over3": pct(x > 3), "max": float(x.max()), "long_part_pct": med(100 * x / (1 + x))}
    out["by_line"] = {str(v): pct(x > v) for v in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0)}
    out["by_swing"] = [{"swing_from": a, "swing_to": b, "sets": int(m.sum()), "median": med(x[m]), "p10": float(q_inv(x[m], .1)), "p90": float(q_inv(x[m], .9)), "over15": pct(x[m] > 1.5)}
                       for a, b in ((20, 40), (40, 60), (60, 80), (80, 100), (100, 180)) for m in [(s >= a) & (s < b)]]
    out["below20_sets"] = int((s < 20).sum())
    out["remake"] = {str(k): summary(field(FIELD_SEED * 100 + k)) for k in range(1, 6)}
    out["places"] = {n: summary(place(**kw)) for n, kw in CHANGES.items()}
    # ---- 行きと帰りが同じになる長さ（式どおり）：回す棒と台の棒の2乗の和＝つなぐ棒とゆれる棒の2乗の和 ----
    e = np.array([[5., 10., 11., 14.], [5., 10., 11., 11.], [5., 10., 11., 15.5]])
    out["equal_example"] = [{"bars": b.tolist(), "ratio": float(r), "swing": float(w)} for b, r, w in zip(e, go_back_ratio(e), swing(e))]
    # ---- 別の数え方：1回りを7,200に刻み、一方へ動いている時間を数える ----
    p = q[:2000]; up = np.concatenate([(speed(p[i:i + 200], *turn(p[i:i + 200], 7200)) > 0).mean(1) for i in range(0, 2000, 200)])
    r = np.maximum(up, 1 - up) / np.minimum(up, 1 - up)
    out["step_check"] = {"sets": 2000, "steps": 7200, "median_step": med(r), "median_formula": med(x[:2000]), "max_diff_part_pct": float(np.abs(np.maximum(up, 1 - up) - x[:2000] / (1 + x[:2000])).max() * 100)}
    dump(out, "a3817_main.json")
    wcsv(RES / "by_swing.csv", out["by_swing"])
    wcsv(RES / "places.csv", [{"rule": n, **r} for n, r in [("主な場", summary(q))] + list(out["places"].items()) + [("作り直し" + k, r) for k, r in out["remake"].items()]])
    h, edge = np.histogram(x, bins=np.arange(1, 5.01, .1))
    wcsv(DATA / "ratio_counts.csv", [{"ratio_from": float(a), "ratio_to": float(a + .1), "sets": int(n)} for a, n in zip(edge, h)] + [{"ratio_from": 5.0, "ratio_to": float(x.max()), "sets": int((x > edge[-1]).sum())}])
    # ---- 図1：2組目の仕掛け ----
    b = q[1]; lo, hi = (float(v[0]) for v in ends(q[1:2])); c1, c2 = (b[3] + b[2] * np.exp(1j * np.radians(v)) for v in (lo, hi))
    a1, a2 = b[0] * c1 / abs(c1), -b[0] * c2 / abs(c2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    draw(axes[0], b, a1, c1, names=True); draw(axes[0], b, a2, c2, alpha=.4)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=4, fontsize=9, columnspacing=1.0, handlelength=1.4); axes[0].set_title("ゆれる棒が両端にいる所\n（濃い絵：遠い側の端、うすい絵：近い側の端）", fontsize=11)
    t, _, o = turn(q[1:2], 7200); o = np.degrees(o[0]); k = int(o.argmin()); o = np.append(np.roll(o, -k), o[k]); tm = np.linspace(0, 100, 7201); j = int(o.argmax()) / 72
    ax = axes[1]; ax.plot(tm, o, color=BLUE, lw=2.4); ax.axvline(j, color=INK, ls=":", lw=1); top = hi + 14
    for u, v, n in ((0, j, "近い側へ"), (j, 100, "遠い側へ")):
        ax.annotate("", (v, top - 5), (u, top - 5), arrowprops=dict(arrowstyle="<->", color=INK)); ax.text((u + v) / 2, top - 3.5, f"{n} {show(v - u)}%", ha="center", fontsize=10)
    ax.set_ylim(lo - 6, top + 4); ax.set_xlim(0, 100); ax.set_xlabel("回す棒を1回りさせる時間（%）"); ax.set_ylabel("ゆれる棒の向き（度）")
    ax.set_title(f"行きと帰りの時間は{show(x[1])}倍違う（2組目）", fontsize=12)
    out["figure_set"] = {"long_pct": float(max(j, 100 - j)), "short_pct": float(min(j, 100 - j)), "ratio": float(x[1]), "swing": float(s[1])}; dump(out, "a3817_main.json")
    fig.tight_layout(); save(fig, "a3817_go_and_back.png", SRC + "。絵は2組目（1組目は1.11倍と差が小さいため、差の見える組を選んだ）")
    # ---- 図2：散らばり ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); ax.bar(edge[:-1] + .05, h, width=.092, color=LIGHT, label="仕掛けの数")
    ax.axvline(1.5, color=INK, ls=":", lw=1.4, label="1.5倍の線"); ax.axvline(med(x), color=BLUE, lw=2, label=f"真ん中の値 {show(med(x))}倍")
    ax.text(4.98, h.max() * .16, f"5倍より大きい組が\nほかに{int((x > edge[-1]).sum()):,}組", ha="right", fontsize=9.5)
    ax.set_xlim(1, 5); ax.set_xlabel("行きと帰りの時間の、長い方÷短い方（倍）"); ax.set_ylabel("仕掛けの数（20,000組のうち）"); ax.legend(frameon=False)
    ax.set_title("5〜20cmから選ぶこの場では、1.5倍の線の両側に半分ほどずつ"); save(fig, "a3817_spread.png", SRC)
    # ---- 図3：置き方 ----
    rows = [("主な場（5〜20cm）", out["main"], BLUE)] + [(n, r, GRAY) for n, r in out["places"].items()]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    for ax, key, u, line in ((axes[0], "median", "倍", 1), (axes[1], "over15", "%", 0)):
        for i, (n, r, c) in enumerate(rows):
            ax.barh(i, r[key], color=c, height=.6); ax.text(r[key] + (.03 if line else 1.2) * (1 if i else 2), i, show(r[key], 2 if line else 1) + u, va="center", fontsize=9.5)
        for r in out["remake"].values():
            ax.plot(r[key], 0, "o", color="white", mec=INK, ms=4, zorder=5)
    axes[0].set_xlim(0, 2.4); axes[1].set_xlim(0, 100); axes[0].axvline(1, color=INK, ls=":", lw=1); axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows]); axes[0].invert_yaxis()
    axes[0].set_xlabel("長い方÷短い方の真ん中の値（倍）"); axes[1].set_xlabel("1.5倍より大きく違う仕掛け（%）")
    fig.suptitle("長さの近い棒だけで作ると、行きと帰りの違いは大きくなる", fontsize=13); fig.tight_layout()
    save(fig, "a3817_places.png", SRC + "。白い丸は場を作り直した5通り。点線は、行きと帰りが同じになる1倍")


if __name__ == "__main__":
    main()
