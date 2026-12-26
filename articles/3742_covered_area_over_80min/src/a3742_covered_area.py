"""3742 しずくが800個から約57個に減っていく80分の間に、窓を覆う広さは、20分後・40分後・80分後で何%ずつになるのか？

共通の場の400枚で、しずくの数と、円が窓を覆う割合を時刻ごとに出す。80分より後の様子は120分まで延ばして見る。
場面だけの乱数は使わない（しずくの並びは共通の場の種3741から引く）。
"""
import csv, json
from matplotlib.patches import Circle
from common import *

NO = 3742
SRC = "出典：作成者が置いた架空のデータ（記事3742。架空の窓のしずく、乱数の種 3741）"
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

T = np.arange(0, 121, 5)
KEY = (20, 40, 80)
RULES = [("大きいしずくの組から合わせる", dict(first="largest")),
         ("合わさる場所を大きい方の場所にする", dict(place="larger")),
         ("大きいしずくほど半径の伸びが遅い", SQUARE),
         ("時間を0.5分刻みで進める", dict(step=.5)),
         ("時間を0.25分刻みで進める", dict(step=.25)),
         ("時間を0.125分刻みで進める", dict(step=.125))]


def spread(t, x, y, r, joined):
    """しずくの数、覆う広さ（%）、窓からはみ出した分も入れた広さ（%）"""
    return len(r), covered(x, y, r) / 100, float((np.pi * r * r).sum()) / 100


def key_values(a, times):
    return {str(t): {"cover_pct": mean_band(a[:, list(times).index(t), 1]), "count": mean_band(a[:, list(times).index(t), 0])} for t in KEY}


def main():
    out = {"field_check": checked()}
    a = still(spread, T, RUNS)
    n, c = a[:, :, 0], a[:, :, 1]
    out["main"] = {}
    for i, t in enumerate(T):
        out["main"][str(t)] = {"cover_pct": mean_band(c[:, i]), "count": mean_band(n[:, i]),
                               "count_pct_of_800": float(100 * n[:, i].mean() / DROPS),
                               "mean_area_mm2": [100 * v for v in ratio_band(c[:, i], n[:, i])],
                               "cover_with_overhang_pct": float(a[:, i, 2].mean()),
                               "window_q10_q90": [float(q_inv(c[:, i], .1)), float(q_inv(c[:, i], .9))]}
    at = lambda t: c[:, list(T).index(t)]
    out["gain_per_20min_points"] = {f"{t}-{t + 20}": mean_band(at(t + 20) - at(t)) for t in range(0, 120, 20)}
    up = np.diff(c[:, list(T).index(0):list(T).index(80) + 1], axis=1)
    out["windows_with_a_5min_drop_until_80"] = int((up < 0).any(1).sum())
    out["windows_20_lt_40_lt_80"] = int(((at(20) < at(40)) & (at(40) < at(80))).sum())

    # 比べる式：1つも合わさらず、動かないと見込んだ広さ
    r0 = np.array([first_drops(k)[2] for k in range(RUNS)])
    total = lambda t: (np.pi * (r0 + GROW * t) ** 2).sum(1) / (WIDTH * HEIGHT)
    out["formula"] = {str(t): {"overlap_once_pct": float((100 * (1 - np.exp(-total(t)))).mean()), "simple_sum_pct": float(100 * total(t).mean())} for t in T}

    keyT = (0,) + KEY
    out["remake"] = {str(s): key_values(still(spread, keyT, 200, s), keyT) for s in SEEDS}
    out["remake_range"] = {str(t): [min(v[str(t)]["cover_pct"][0] for v in out["remake"].values()),
                                    max(v[str(t)]["cover_pct"][0] for v in out["remake"].values())] for t in KEY}
    longT = (0, 20, 40, 80, 120)
    out["rules"] = {}
    for name, kw in RULES:
        b = still(spread, longT, 100, **kw); out["rules"][name] = key_values(b, longT)
        out["rules"][name]["120"] = {"cover_pct": mean_band(b[:, 4, 1]), "count": mean_band(b[:, 4, 0])}
    out["first_drops"] = {str(d): key_values(still(spread, keyT, w, drops=d), keyT) for d, w in ((400, 100), (1600, 100), (3200, 40))}
    write_json(out)

    # ---- 書き出し ----
    write_csv(DATA / "cover_by_minute.csv", [
        {"minute": int(t), "count_mean": float(n[:, i].mean()), "cover_pct": float(c[:, i].mean()), "cover_low": mean_band(c[:, i])[1],
         "cover_high": mean_band(c[:, i])[2], "formula_overlap_once_pct": out["formula"][str(t)]["overlap_once_pct"],
         "formula_simple_sum_pct": out["formula"][str(t)]["simple_sum_pct"]} for i, t in enumerate(T)])
    write_csv(DATA / "cover_by_window.csv", [{"window": k + 1, **{f"cover_pct_{t}min": float(at(t)[k]) for t in KEY}} for k in range(RUNS)])
    rows = [("主な場（400枚）", out["main"])] + [(f"場の作り直し {s}", v) for s, v in out["remake"].items()] + list(out["rules"].items()) \
        + [(f"始め{int(d):,}個", v) for d, v in out["first_drops"].items()]
    write_csv(RES / "variants.csv", [{"variant": m, "minute": t, "cover_pct": v[str(t)]["cover_pct"][0], "cover_low": v[str(t)]["cover_pct"][1],
                                      "cover_high": v[str(t)]["cover_pct"][2], "count": v[str(t)]["count"][0]} for m, v in rows for t in KEY])

    # ---- 図1：1枚目の窓 ----
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.7))
    see, _ = grow_window(*first_drops(0), 80, lambda *q: q, KEY)
    for ax, (t, x, y, r, _) in zip(axes, see):
        picture(ax, x, y, r, BLUE, f"{t:g}分後：{len(r)}個、{round_half_up(covered(x, y, r) / 100, 1)}%を覆う", edge="white")
    fig.suptitle("数は減り、覆う広さは増える（1枚目の窓）", y=1.0, fontsize=13)
    fig.tight_layout()
    save(fig, "a3742_windows.png", SRC, y=.0)

    # ---- 図2：数と広さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    axes[0].plot(T, 100 * n.mean(0) / DROPS, color=BLUE, lw=2.4); axes[0].set_ylim(0, 105); axes[0].set_ylabel("しずくの数（始めの800個に対する%）"); axes[0].set_title("数")
    ax = axes[1]
    ax.plot(T, [out["formula"][str(t)]["overlap_once_pct"] for t in T], color=INK, ls=":", lw=1.8, label="合わさらない見込み（式）")
    ax.plot(T, c.mean(0), color=BLUE, lw=2.4, label="合わさる窓（400枚の平均）"); ax.set_ylim(0, 105); ax.set_ylabel("覆う広さ（窓に対する%）"); ax.set_title("覆う広さ")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    for ax, v in ((axes[0], 100 * n.mean(0) / DROPS), (axes[1], c.mean(0))):
        for t in KEY:
            i = list(T).index(t); ax.plot(t, v[i], "o", color=BLUE, ms=6)
            ax.annotate(f"{round_half_up(v[i], 1)}%", (t, v[i]), xytext=(6, 8) if ax is axes[0] else (6, -14), textcoords="offset points", fontsize=9.5)
        ax.set_xlim(0, 120); ax.set_xticks(range(0, 121, 20)); ax.set_xlabel("時刻（分）")
    fig.tight_layout()
    save(fig, "a3742_count_and_cover.png", SRC, y=.0)

    # ---- 図3：置き方を変えた広さ ----
    show = [("主な場", out["main"], BLUE)] + [(m, v, GRAY) for m, v in list(out["rules"].items())[:3]] + \
        [(f"始め{int(d):,}個", v, {"400": GREEN, "1600": "white", "3200": ORANGE}[d]) for d, v in out["first_drops"].items()]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, t in zip(axes, KEY):
        for i, (m, v, col) in enumerate(show):
            q, lo, hi = v[str(t)]["cover_pct"]
            ax.barh(i, q, color=col, ec=BLUE if col == "white" else col, height=.62); ax.plot([lo, hi], [i, i], color=INK, lw=1.3)
            ax.text(q + 1.2, i, f"{round_half_up(q, 1)}%", va="center", fontsize=9.5)
        ax.set_xlim(0, 72); ax.set_title(f"{t}分後"); ax.set_xlabel("覆う広さ（%）")
    axes[0].set_yticks(range(len(show))); axes[0].set_yticklabels([m for m, _, _ in show], fontsize=9.5); axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "a3742_variants.png", SRC + "。黒い横線は平均の幅。主な場は400枚、始め3,200個は40枚、ほかは100枚", y=.0)


if __name__ == "__main__":
    main()
