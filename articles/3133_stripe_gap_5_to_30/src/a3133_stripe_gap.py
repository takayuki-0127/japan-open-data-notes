"""3133 2枚の版の角度の差を5度から30度に広げると、大きな縞の間隔は何画素から何画素になるのか？（網点の重なり）

式（点の間隔÷（2×sin（角度の差÷2）））で大きな縞の間隔を出し、塗られた画素の図から読んだ間隔と比べる。
場面の乱数は使わない（共通の場の版のずれの、初めの5組だけを使う）。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from common import *

NO = 3133
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"
TURNS = (2, 3, 5, 10, 15, 20, 30, 40)     # 数えて確かめる角度の差
FOLD = (60, 75, 85)                       # 45度より大きい角度の差
SETS = 5
LONG, SHORT, PAD = 400, 1 / .06, 4096     # 探す縞の間隔の範囲（画素）と、波の細かさの刻み（4,096分の1）


def peak_gap(m):
    """塗られた画素の図を波に分け、間隔 SHORT〜LONG 画素の波でいちばん強いものの間隔（画素）。図のふちは弱めて数える"""
    w = np.hanning(m.shape[0]); w = w[:, None] * w[None]; F = np.abs(np.fft.rfft2((m - (m * w).sum() / w.sum()) * w, (PAD, PAD))) ** 2
    f = np.hypot(np.fft.fftfreq(PAD)[:, None], np.fft.rfftfreq(PAD)[None]); F[(f < 1 / LONG) | (f > .06)] = 0
    return float(1 / f.ravel()[F.argmax()])


def folded(turn, gap=GAP):
    """四角い並びは90度回すと元に重なるので、45度より大きい差は90−差で見る"""
    return float(stripe_gap(min(turn, 90 - turn), gap))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def main():
    t0 = time.time(); got = rounded(field_check()); P = make_phase()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows = []
    for t in TURNS + FOLD:
        v = [peak_gap(plate(0, p[0]) | plate(t, p[1])) for p in P[:SETS]]; g = folded(t)
        rows.append({"turn": t, "formula": g, "counted": v, "counted_min": min(v), "counted_max": max(v), "times_dot_gap": g / GAP, "stripes_in_600": SIZE / g,
                     "off_pct": [100 * (min(v) / g - 1), 100 * (max(v) / g - 1)]})
    out["by_turn"] = rows
    G = lambda t, g=GAP: float(stripe_gap(t, g))
    out["ratio"] = {"turn_times": 6.0, "gap_30_over_5": G(30) / G(5), "gap_10_over_5": G(10) / G(5), "gap_30_over_15": G(30) / G(15)}
    out["other_dot_gap"] = {str(g): {str(t): G(t, g) for t in (5, 15, 30)} for g in (6, 12, 24)}
    out["formula_45"] = G(45); out["search_range"] = [float(SHORT), float(LONG)]
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_turn.csv", ["turn_deg", "formula_px", "counted_min_px", "counted_max_px", "stripes_in_600px"], [[r["turn"], r["formula"], r["counted_min"], r["counted_max"], r["stripes_in_600"]] for r in rows])
    wcsv(DATA / "counted_sets.csv", ["turn_deg", "set", "counted_px"], [[r["turn"], k + 1, x] for r in rows for k, x in enumerate(r["counted"])])

    # ---- 図1：塗った画素（1画素を図の1点で描く） ----
    W, H = 1290, 700; fig = plt.figure(figsize=(W / 150, H / 150)); s = lambda x, n=1: f"{round_half_up(x, n):.{n}f}"
    for i, t in enumerate((5, 30)):
        a, b = plate(0, P[0, 0]), plate(t, P[0, 1]); ax = fig.add_axes([(15 + i * 645) / W, 40 / H, 600 / W, 600 / H])
        ax.imshow(a.astype(int) + b, cmap=ListedColormap(["white", ORANGE, INK]), vmin=0, vmax=2, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(True); ax.set_title(f"角度の差 {t}度（式の縞の間隔 {s(G(t))}画素）", fontsize=12)
    fig.legend(handles=[Patch(color=ORANGE, label="どちらか1枚で塗られた所"), Patch(color=INK, label="2枚が重なった所")], ncol=2, frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, .045))
    save(fig, f"a{NO}_two_turns.png", SRC + "600×600画素、1組目の版の置き方", y=-.05)

    # ---- 図2：角度の差と縞の間隔 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.linspace(1.9, 45, 400); ax.plot(x, stripe_gap(x), color=GRAY, lw=2.2, label="式の値", zorder=1)
    m = [r for r in rows if r["turn"] <= 45]
    for r in m: ax.plot([r["turn"]] * SETS, r["counted"], "o", color=ORANGE, ms=7, mec="white", mew=.8, label="塗られた画素の図から読んだ値（5組）" if r is m[0] else None, zorder=3)
    for r in m:
        if r["turn"] in (5, 10, 30): ax.annotate(f"{r['turn']}度：式 {s(r['formula'])}画素", (r["turn"], r["formula"]), xytext=(4, 9 if r["turn"] < 15 else 20), textcoords="offset points", fontsize=10.5)
    ax.set_xlim(0, 46); ax.set_ylim(0, 370); ax.set_xticks(range(0, 46, 5)); ax.set_xlabel("2枚の版の角度の差（度）"); ax.set_ylabel("大きな縞の間隔（画素）"); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("大きな縞の間隔は、角度の差にほぼ反比例して縮む"); save(fig, f"a{NO}_gap_by_turn.png", SRC + "点の間隔12画素")

    # ---- 図3：45度での折り返し ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.linspace(4, 86, 500); ax.plot(x, stripe_gap(np.minimum(x, 90 - x)), color=GRAY, lw=2.2, label="式の値（45度より先は90−差で計算）", zorder=1)
    m = [r for r in rows if r["turn"] >= 5]
    for r in m: ax.plot([r["turn"]] * SETS, r["counted"], "o", color=ORANGE, ms=7, mec="white", mew=.8, label="塗られた画素の図から読んだ値（5組）" if r is m[0] else None, zorder=3)
    ax.plot([45, 45], [0, 122], color=INK, ls=":", lw=1.2); ax.text(45, 128, "45度で折り返す", ha="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=2))
    for t, dx, ha in ((5, 9, "left"), (85, -9, "right"), (30, 0, "center"), (60, 0, "center")): ax.annotate(f"{t}度：式 {s(folded(t))}画素", (t, folded(t)), xytext=(dx, -20 if dx == 0 else 2), textcoords="offset points", ha=ha, fontsize=10.5)
    ax.set_xlim(0, 90); ax.set_ylim(0, 185); ax.set_xticks(range(0, 91, 15)); ax.set_xlabel("2枚の版の角度の差（度）"); ax.set_ylabel("大きな縞の間隔（画素）"); ax.legend(frameon=False, fontsize=10.5, loc="upper center")
    ax.set_title("四角い並びでは、85度の差は5度の差と同じ間隔になる"); save(fig, f"a{NO}_fold_at_45.png", SRC + "点の間隔12画素。45度は数えていない")
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
