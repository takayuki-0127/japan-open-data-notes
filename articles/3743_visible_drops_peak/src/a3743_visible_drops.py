"""3743 半径1mm以上の目に見えるしずくの数は、いちばん多い時に始めの800個の何%で、80分後にはその何%まで減るのか？

共通の場の400枚で、半径が0.5・1・2mm以上のしずくを0.5分ごとに数える。
場面だけの乱数は使わない（しずくの並びは共通の場の種3741から引く）。
"""
import csv, json
from matplotlib.patches import Circle
from common import *

NO = 3743
SRC = "出典：作成者が置いた架空のデータ（記事3743。架空の窓のしずく、乱数の種 3741）"
SEEDS = [FIELD_SEED * 100 + k for k in range(1, 6)]          # 場の作り直し5通り
SQUARE = dict(law="square", grow=SQUARE_GROW)                  # 大きいしずくほど半径の伸びが遅い育ち方


def still(watch, times, runs, seed=FIELD_SEED, drops=DROPS, **kw):
    """合わさるだけの窓を runs 枚進める。返り値は［窓, 時刻, 値］"""
    end = max(times)
    return np.array([grow_window(*first_drops(k, seed, drops), end, watch, times, **kw)[0] for k in range(runs)], float)


def picture(ax, x, y, r, color, title, fill=None, edge=INK):
    """窓の絵。円は半径どおり、縦横は1対1。fill は塗るしずく（None なら全部）"""
    fill = np.ones(len(r), bool) if fill is None else fill
    for a, b, c, f in zip(x, y, r, fill):
        ax.add_patch(Circle((a, b), c, fc=color if f else "white", ec=edge if f else color, lw=.3 if f else .7))
    ax.set_xlim(0, WIDTH); ax.set_ylim(0, HEIGHT); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK)
    ax.set_title(title, fontsize=10.5)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for q in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in q.values()])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(q) for q in csv.reader(f)}) == 1


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

T = np.arange(0, 80.01, .5)
LINES = (.5, 1, 2)
RULES = [("大きいしずくの組から合わせる", dict(first="largest")),
         ("合わさる場所を大きい方の場所にする", dict(place="larger")),
         ("大きいしずくほど半径の伸びが遅い", SQUARE),
         ("時間を0.5分刻みで進める", dict(step=.5)),
         ("時間を0.25分刻みで進める", dict(step=.25)),
         ("時間を0.125分刻みで進める", dict(step=.125))]


def visible(t, x, y, r, joined):
    return (r >= .5).sum(), (r >= 1).sum(), (r >= 2).sum(), len(r)


def peaks(a, drops=DROPS):
    """線ごとに、平均がいちばん多い時刻・その数・始めに対する%・80分後の数と、いちばん多い時に対する%"""
    out = {"windows": len(a)}
    for i, l in enumerate(LINES):
        i_top = int(a[:, :, i].mean(0).argmax()); top, last = a[:, i_top, i], a[:, -1, i]
        out[str(l)] = {"peak_minute": float(T[i_top]), "peak_count": mean_band(top), "peak_pct_of_first": [100 * v / drops for v in mean_band(top)],
                       "all_drops_at_peak": float(a[:, i_top, 3].mean()), "count_80min": mean_band(last), "left_pct_of_peak": [100 * v for v in ratio_band(last, top)]}
    return out


def main():
    out = {"field_check": checked()}
    a = still(visible, T, RUNS)
    out["main"] = peaks(a)
    at = T[a[:, :, 1].argmax(1)]
    out["window_peak_minutes"] = {f"{v:.1f}": int((at == v).sum()) for v in np.unique(at)}
    i = list(T).index(22.5)
    out["around_peak_1mm"] = {f"{T[k]:.1f}": [float(a[:, k, 1].mean()), float(a[:, k, 3].mean())] for k in range(i - 5, i + 6)}
    out["count_1mm_by_minute"] = {str(t): mean_band(a[:, 2 * t, 1]) for t in range(0, 81, 10)}
    out["remake"] = {str(s): peaks(still(visible, T, 200, s)) for s in SEEDS}
    out["remake_range"] = {k: [min(v["1"][k][0] for v in out["remake"].values()), max(v["1"][k][0] for v in out["remake"].values())]
                           for k in ("peak_count", "peak_pct_of_first", "left_pct_of_peak")}
    out["rules"] = {m: peaks(still(visible, T, 100, **kw)) for m, kw in RULES}
    more = {d: still(visible, T, w, drops=d) for d, w in ((400, 100), (1600, 100), (3200, 40))}
    out["first_drops"] = {str(d): peaks(v, d) for d, v in more.items()}
    write_json(out)

    # ---- 書き出し ----
    write_csv(DATA / "visible_by_minute.csv", [{"minute": float(t), "at_least_0.5mm": float(a[:, k, 0].mean()), "at_least_1mm": float(a[:, k, 1].mean()),
                                               "at_least_2mm": float(a[:, k, 2].mean()), "all_drops": float(a[:, k, 3].mean())} for k, t in enumerate(T)])
    write_csv(DATA / "visible_by_window.csv", [{"window": k + 1, "at_least_1mm_22.5min": int(a[k, i, 1]), "at_least_1mm_80min": int(a[k, -1, 1])} for k in range(RUNS)])
    rows = [("主な場（400枚）", out["main"])] + [(f"場の作り直し {s}", v) for s, v in out["remake"].items()] + list(out["rules"].items()) \
        + [(f"始め{int(d):,}個", v) for d, v in out["first_drops"].items()]
    write_csv(RES / "variants.csv", [{"variant": m, "line_mm": float(l), "peak_minute": v[str(l)]["peak_minute"], "peak_count": v[str(l)]["peak_count"][0],
                                      "peak_pct_of_first": v[str(l)]["peak_pct_of_first"][0], "count_80min": v[str(l)]["count_80min"][0],
                                      "left_pct_of_peak": v[str(l)]["left_pct_of_peak"][0]} for m, v in rows for l in LINES])

    # ---- 図1：1枚目の窓 ----
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.75))
    see, _ = grow_window(*first_drops(0), 80, lambda *q: q, (20, 22.5, 80))
    for ax, (t, x, y, r, _) in zip(axes, see):
        picture(ax, x, y, r, BLUE, f"{t:g}分後：1mm以上 {int((r >= 1).sum())}個／全部 {len(r)}個", fill=r >= 1, edge="white")
    fig.suptitle("塗ったしずくが半径1mm以上、白抜きは1mm未満（1枚目の窓）", y=1.0, fontsize=12.5)
    fig.tight_layout()
    save(fig, "a3743_windows.png", SRC, y=.0)

    # ---- 図2：線ごとの数 ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, k, l in zip(axes, range(3), LINES):
        q = out["main"][str(l)]
        ax.plot(T, a[:, :, 3].mean(0), color=INK, ls=":", lw=1.4, label="全部のしずく"); ax.plot(T, a[:, :, k].mean(0), color=BLUE, lw=2.4, label=f"半径{l}mm以上")
        ax.plot(q["peak_minute"], q["peak_count"][0], "o", color=BLUE)
        ax.annotate(f"{q['peak_minute']:g}分に{round_half_up(q['peak_count'][0], 1)}個", (q["peak_minute"], q["peak_count"][0]), xytext=(8, 4), textcoords="offset points", fontsize=9.5)
        ax.plot(80, q["count_80min"][0], "o", color=BLUE, clip_on=False)
        ax.annotate(f"80分後 {round_half_up(q['count_80min'][0], 1)}個", (80, q["count_80min"][0]), xytext=(78, 12), ha="right", fontsize=9.5)
        ax.set_xlim(0, 80); ax.set_ylim(0, 840); ax.set_xticks(range(0, 81, 20)); ax.set_xlabel("時刻（分）"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title(f"線を{l}mmに置く")
    axes[0].set_ylabel("しずくの数（400枚の平均）")
    fig.tight_layout()
    save(fig, "a3743_count_by_line.png", SRC + "。0.5分ごとに数えた", y=.0)

    # ---- 図3：置き方を変えた2つの割合 ----
    show = [("主な場", out["main"], BLUE)] + [(m, v, GRAY) for m, v in list(out["rules"].items())[:3]] + \
        [(f"始め{int(d):,}個", v, {"400": GREEN, "1600": "white", "3200": ORANGE}[d]) for d, v in out["first_drops"].items()]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True)
    for ax, key, title, top in ((axes[0], "peak_pct_of_first", "いちばん多い時（始めの数に対する%）", 100), (axes[1], "left_pct_of_peak", "80分後（いちばん多い時に対する%）", 40)):
        for j, (m, v, col) in enumerate(show):
            q, lo, hi = v["1"][key]
            ax.barh(j, q, color=col, ec=BLUE if col == "white" else col, height=.62); ax.plot([lo, hi], [j, j], color=INK, lw=1.3)
            ax.text(hi + top * .015, j, f"{round_half_up(q, 1)}%", va="center", fontsize=9.5)
        ax.set_xlim(0, top); ax.set_title(title, fontsize=11.5); ax.set_xlabel("半径1mm以上のしずくの割合（%）")
    axes[0].set_yticks(range(len(show))); axes[0].set_yticklabels([m for m, _, _ in show], fontsize=9.5); axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "a3743_variants.png", SRC + "。黒い横線は平均の幅。主な場は400枚、始め3,200個は40枚、ほかは100枚", y=.0)


if __name__ == "__main__":
    main()
