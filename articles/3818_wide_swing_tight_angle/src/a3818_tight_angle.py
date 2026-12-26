"""3818 ゆれ幅が40〜60度・60〜80度・80〜100度の仕掛けで、棒どうしの角度が30度よりきつくなる所のある仕掛けは、何%ずつなのか？（四つの棒の仕掛け）

つなぐ棒とゆれる棒の間の角度が、1回りの中で30度より小さくなるか150度より大きくなる組を、ゆれ幅の範囲ごとに数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field, draw_bars, swings, field_check, rounded, round_half_up, q_inv, tight, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS,
                    RES, DATA, save, swing, pin_angle_ends, turn, share_band,
                    BLUE, ORANGE, GREEN, BROWN, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3818）。架空の四つの棒の仕掛け20,000組、乱数の種 3813"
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


RANGES = ((20, 40), (40, 60), (60, 80), (80, 100), (100, 180))
MAIN = RANGES[1:4]
MARKS = ("o", "s", "^")


def name(a, b):
    return f"{a}〜{b}度" if b < 180 else f"{a}度以上"


def by_range(q, line=30.0, ranges=RANGES):
    s, t = swing(q), tight(q, line); r = {}
    for a, b in ranges:
        m = (s >= a) & (s < b); r[name(a, b)] = {"sets": int(m.sum()), "tight": pct(t[m]) if m.any() else None}
    return r


def main():
    out = {"field_check": checked()}
    q = field(); s = swing(q); t = tight(q); lo, hi = pin_angle_ends(q)
    r = by_range(q)
    for a, b in RANGES:
        r[name(a, b)]["band"] = share_band(t[(s >= a) & (s < b)])
    out["main"] = {"ranges": r, "all": pct(t), "below20_sets": int((s < 20).sum()), "small_only": pct((lo < 30) & (hi <= 150)), "large_only": pct((lo >= 30) & (hi > 150)), "both": pct((lo < 30) & (hi > 150))}
    out["sides"] = {name(a, b): {"small": pct(lo[m] < 30), "large": pct(hi[m] > 150), "smallest_angle_median": med(lo[m]), "largest_angle_median": med(hi[m])} for a, b in RANGES for m in [(s >= a) & (s < b)]}
    out["lines"] = {str(v): {**{k: x["tight"] for k, x in by_range(q, v).items()}, "all": pct(tight(q, v))} for v in (20, 25, 30, 35, 40)}
    step = [(a, a + 5) for a in range(30, 140, 5)]
    fine = [{"swing_from": a, "swing_to": b, "sets": int(m.sum()), **{f"tight_line{v}_pct": pct(tight(q[m], v)) for v in (20, 30, 40)}} for a, b in step for m in [(s >= a) & (s < b)]]
    out["remake"] = {str(k): {n: x["tight"] for n, x in by_range(field(FIELD_SEED * 100 + k)).items()} for k in range(1, 6)}
    out["places"] = {n: {"ranges": by_range(p, ranges=MAIN), "all": pct(tight(p)), "min_swing": float(swing(p).min())} for n, kw in CHANGES.items() if "only" not in kw for p in [place(**kw)]}
    # ---- ゆれ幅の下限（式どおり）：回す棒÷ゆれる棒の逆の正弦の2倍 ----
    # 8〜12cmの棒だけの80〜100度で、きつい所のない組がないかを、別の種（99）の2,000,000回から数え直す
    z = draw_bars(99, 2_000_000, 8., 12.); z = z[swings(z)]; zs = swing(z); m = (zs >= 80) & (zs < 100)
    out["other_seed_8_12"] = {"seed": 99, "sets": int(m.sum()), "tight_sets": int(tight(z)[m].sum()), "all_sets": len(z)}
    f = 2 * np.degrees(np.arcsin(q[:, 0] / q[:, 2])); out["swing_floor"] = {"min_gap_deg": float((s - f).min()), "range10_20": float(2 * np.degrees(np.arcsin(.5))), "range8_12": float(2 * np.degrees(np.arcsin(8 / 12)))}
    # ---- 別の数え方：1回りを7,200に刻み、角度を読む ----
    p = q[:2000]; got = []
    for i in range(0, 2000, 200):
        _, link, o = turn(p[i:i + 200], 7200); z = np.degrees(np.arccos(np.cos(link - o))); got.append((z.min(1), z.max(1)))
    a, b = (np.concatenate(v) for v in zip(*got))
    out["step_check"] = {"sets": 2000, "steps": 7200, "max_diff_deg": float(max(np.abs(a - lo[:2000]).max(), np.abs(b - hi[:2000]).max())), "different_judgement": int((((a < 30) | (b > 150)) != t[:2000]).sum())}
    # ---- 図1 ----
    b = q[0]; a = b[0]; d = b[3]; e = d - a      # 回す棒が台の棒の上に重なる所
    g = np.arccos((e * e + b[2] ** 2 - b[1] ** 2) / (2 * e * b[2])); c = d + b[2] * np.exp(1j * (np.pi - g)); ang = float(lo[0])
    out["figure_set"] = {"bars": b.tolist(), "swing": float(s[0]), "smallest_angle": float(lo[0]), "largest_angle": float(hi[0])}
    dump(out, "a3818_main.json")
    wcsv(RES / "by_range.csv", [{"swing": n, "sets": x["sets"], "tight_pct": x["tight"], "low_95": x["band"][1], "high_95": x["band"][2], **{f"tight_line{v}_pct": out["lines"][v][n] for v in ("20", "25", "35", "40")}} for n, x in r.items()])
    wcsv(RES / "places.csv", [{"rule": n, **{f"{k}_{y}": ("" if x[y] is None else x[y]) for k, x in z.items() for y in ("sets", "tight")}}
                              for n, z in [("主な場", {k: r[k] for k in (name(*v) for v in MAIN)})] + [(n, z["ranges"]) for n, z in out["places"].items()]])
    wcsv(DATA / "by_5deg.csv", fine)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    draw(axes[0], b, a, c, names=True); axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2, fontsize=9.5)
    u = np.angle(a - c); v = np.angle(d - c); w = np.linspace(u, v, 40); w0 = c + 2.2 * np.exp(1j * w); axes[0].plot(w0.real, w0.imag, color=INK, lw=1.3)
    axes[0].text(c.real + .9, c.imag, f"{show(ang, 1)}度", va="center", fontsize=11)
    axes[0].set_title("つなぐ棒とゆれる棒の間の角度が\n1回りの中でいちばん小さくなる所（1組目）", fontsize=11)
    ax = axes[1]
    for j, k in enumerate(MAIN):
        x = r[name(*k)]; ax.bar(j, x["tight"], color=BLUE, width=.58); ax.errorbar(j, x["tight"], yerr=err(x["band"]), color=INK, capsize=4, lw=1.2)
        ax.text(j, x["tight"] + 3.5, show(x["tight"], 1) + "%", ha="center", fontsize=11); ax.text(j, 3, f"{x['sets']:,}組", ha="center", color="white", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([name(*k) for k in MAIN]); ax.set_ylim(0, 105); ax.set_xlabel("ゆれ幅"); ax.set_ylabel("きつい所のある仕掛け（%）"); ax.set_title("5〜20cmから選ぶこの場では、広くゆれるほど多い", fontsize=12)
    fig.tight_layout(); save(fig, "a3818_by_range.png", SRC + "。細い縦線は割合の幅")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); mid = [x["swing_from"] + 2.5 for x in fine]
    for v, mk, ls, col in ((40, "^", "--", GRAY), (30, "o", "-", BLUE), (20, "s", "--", GRAY)):
        ax.plot(mid, [x[f"tight_line{v}_pct"] for x in fine], marker=mk, ls=ls, color=col, lw=1.8, ms=5, label=f"{v}度の線（{v}度より小さいか{180 - v}度より大きい）")
    ax.set_ylim(0, 104); ax.set_xlabel("ゆれ幅（度。5度ずつに分けた真ん中）"); ax.set_ylabel("きつい所のある仕掛け（%）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("ゆれ幅40度より上では、どの線でも広くゆれるほど多い（この場）"); save(fig, "a3818_lines.png", SRC)
    # ---- 図3 ----
    rows = [("主な場（5〜20cm）", {k: r[k] for k in (name(*v) for v in MAIN)}, BLUE)] + [(n, x["ranges"], GRAY) for n, x in out["places"].items()]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for i, (n, x, col) in enumerate(rows):
        for (k, y), mk in zip(x.items(), MARKS):
            if y["sets"]:
                ax.plot(y["tight"], i, mk, color=col, ms=9); ax.text(y["tight"], i - .27, show(y["tight"], 1), ha="center", fontsize=9)
        miss = [k for k, y in x.items() if not y["sets"]]
        if miss: ax.text(2, i, "・".join(miss) + "の組はない", va="center", fontsize=9)
    for k, mk in zip(MAIN, MARKS): ax.plot([], [], mk, color=INK, label="ゆれ幅" + name(*k))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([x[0] for x in rows]); ax.set_ylim(len(rows) - .5, -.7); ax.set_xlim(0, 104); ax.set_xlabel("きつい所のある仕掛け（%）")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=9.5); ax.set_title("棒の長さの決まりを変えると、同じゆれ幅でも割合は動く"); save(fig, "a3818_places.png", SRC, y=-.09)


if __name__ == "__main__":
    main()
