"""3741 始めのしずくが400個の窓と3,200個の窓とでは、10分後・40分後・80分後のしずくの数はどちらが何倍多いのか？

共通の場の決まりのまま、始めのしずくの数だけを変え、1分ごとに窓のしずくを数える。
場面だけの乱数は使わない（しずくの並びは共通の場の種3741から引く）。
"""
import csv, json
from matplotlib.patches import Circle
from common import *

NO = 3741
SRC = "出典：作成者が置いた架空のデータ（記事3741。架空の窓のしずく、乱数の種 3741）"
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

RUNS_MAIN, RUNS_REMAKE, RUNS_RULE = 200, 40, 25
T = np.arange(0, 81)
KEY = (10, 20, 40, 60, 80)
RULES = [("主な場の決まり", {}),
         ("大きいしずくの組から合わせる", dict(first="largest")),
         ("合わさる場所を大きい方の場所にする", dict(place="larger")),
         ("時間を0.5分刻みで進める", dict(step=.5)),
         ("時間を0.25分刻みで進める", dict(step=.25)),
         ("時間を0.125分刻みで進める", dict(step=.125))]


def count(t, x, y, r, joined):
    return (len(r),)


def counts(drops, times, runs, seed=FIELD_SEED, **kw):
    return still(count, times, runs, seed, drops, **kw)[:, :, 0]


def crossing(few, many, times):
    """平均で、400個から始めた窓のほうが初めて多くなる分"""
    k = np.flatnonzero(few.mean(0) > many.mean(0))
    return int(times[k[0]]) if len(k) else None


def compare(few, many, times, keys):
    out = {"windows": len(few), "crossing_minute": crossing(few, many, times)}
    for t in keys:
        i = int(np.flatnonzero(times == t)[0]); a, b = few[:, i], many[:, i]
        out[str(t)] = {"from400": mean_band(a), "from3200": mean_band(b), "ratio_3200_over_400": ratio_band(b, a),
                       "ratio_400_over_3200": ratio_band(a, b), "windows_400_more": int((a > b).sum()),
                       "windows_equal": int((a == b).sum()), "windows_3200_more": int((a < b).sum())}
    return out


def main():
    out = {"field_check": checked()}
    few, many = counts(400, T, RUNS_MAIN), counts(3200, T, RUNS_MAIN)
    out["main"] = compare(few, many, T, (0,) + KEY)
    out["near_crossing"] = {str(t): [float(few[:, t].mean()), float(many[:, t].mean())] for t in range(36, 42)}
    mid = {n: counts(n, T, 100) for n in (800, 1600)}
    out["between"] = {str(n): {str(t): mean_band(v[:, t]) for t in KEY} for n, v in mid.items()}

    out["remake"] = {}
    for s in SEEDS:
        out["remake"][str(s)] = compare(counts(400, T, RUNS_REMAKE, s), counts(3200, T, RUNS_REMAKE, s), T, (10, 40, 80))
    out["remake_range"] = {str(t): [min(v[str(t)]["ratio_3200_over_400"][0] for v in out["remake"].values()),
                                    max(v[str(t)]["ratio_3200_over_400"][0] for v in out["remake"].values())] for t in (10, 40, 80)}

    # 育ち方を変える：半径の2乗が同じ速さで増える
    T2 = np.arange(0, 161)
    few2, many2 = counts(400, T2, 40, **SQUARE), counts(3200, T2, 40, **SQUARE)
    out["square"] = compare(few2, many2, T2, (10, 20, 40, 60, 80, 120, 160))
    out["rules"] = {}
    for name, kw in RULES:
        a, b = (few[:RUNS_RULE], many[:RUNS_RULE]) if not kw else (counts(400, T, RUNS_RULE, **kw), counts(3200, T, RUNS_RULE, **kw))
        out["rules"][name] = compare(a, b, T, (10, 40, 80))
    # 育つ速さを半分にすると、同じ窓が2倍の時刻に来る（作りどおり）
    slow = [counts(n, 2 * T[:41], 5, grow=GROW / 2) for n in (400, 3200)]
    out["half_speed_same_at_double_time"] = bool((slow[0] == few[:5, :41]).all() and (slow[1] == many[:5, :41]).all())
    write_json(out)

    # ---- 書き出し ----
    write_csv(DATA / "count_by_minute.csv", [
        {"minute": int(t), "from400_mean": float(few[:, i].mean()), "from3200_mean": float(many[:, i].mean()),
         "from800_mean": float(mid[800][:, i].mean()), "from1600_mean": float(mid[1600][:, i].mean())} for i, t in enumerate(T)])
    write_csv(DATA / "count_by_window.csv", [
        {"window": k + 1, **{f"from{n}_{t}min": int(v[k, t]) for t in (10, 40, 80) for n, v in ((400, few), (3200, many))}} for k in range(RUNS_MAIN)])
    rows = []
    for name, v in [("主な場（200枚）", out["main"])] + [(f"場の作り直し {s}", v) for s, v in out["remake"].items()] \
            + [(n, v) for n, v in out["rules"].items()] + [("大きいしずくほど半径の伸びが遅い", out["square"])]:
        for t in (10, 40, 80):
            q = v[str(t)]
            rows.append({"variant": name, "windows": v["windows"], "crossing_minute": v["crossing_minute"], "minute": t, "from400": q["from400"][0],
                         "from3200": q["from3200"][0], "ratio_3200_over_400": q["ratio_3200_over_400"][0],
                         "ratio_low": q["ratio_3200_over_400"][1], "ratio_high": q["ratio_3200_over_400"][2]})
    write_csv(RES / "variants.csv", rows)

    # ---- 図1：窓の絵 ----
    ok = (few[:, 10] < many[:, 10]) & (few[:, 40] > many[:, 40]) & (few[:, 80] > many[:, 80])
    k = int(np.flatnonzero(ok)[0]); out["picture_window"] = k + 1; write_json(out)
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 7.1))
    for row, n, c in ((0, 400, GREEN), (1, 3200, ORANGE)):
        see, _ = grow_window(*first_drops(k, drops=n), 80, lambda *q: q, (10, 40, 80))
        for ax, (t, x, y, r, _) in zip(axes[row], see):
            picture(ax, x, y, r, c, f"始め{n:,}個から　{t:.0f}分後：{len(r):,}個", edge="white")
    fig.suptitle(f"始めに8倍あったしずくが、80分後には少なくなった窓（{k + 1}枚目）", y=.99, fontsize=13)
    fig.tight_layout(h_pad=2.2)
    save(fig, "a3741_windows.png", SRC + "。大小が3つの時刻とも平均と同じ向きになる、最初の番号の窓", y=.0)

    # ---- 図2：時刻ごとの数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, t, a, b, cross, title in ((axes[0], T, few, many, out["main"]["crossing_minute"], "主な場：半径が1分に0.04mmずつ育つ"),
                                      (axes[1], T2, few2, many2, out["square"]["crossing_minute"], "大きいしずくほど、半径の伸びが遅い")):
        ax.plot(t, b.mean(0), color=ORANGE, lw=2.4, label="始め3,200個"); ax.plot(t, a.mean(0), color=GREEN, lw=2.4, label="始め400個")
        ax.axvline(cross, color=INK, ls=":", lw=1); ax.text(cross + .045 * t[-1], 2300, f"平均が入れかわる\n{cross}分", fontsize=9.5)
        ax.axvline(40, color=GRAY, lw=.8); ax.text(40 + .01 * t[-1], 24, "40分", color=INK, fontsize=9)
        ax.set_yscale("log"); ax.set_ylim(20, 4000); ax.set_yticks([20, 50, 100, 200, 500, 1000, 3000]); ax.set_yticklabels(["20", "50", "100", "200", "500", "1,000", "3,000"])
        ax.minorticks_off(); ax.set_xlim(0, t[-1]); ax.set_xticks(np.arange(0, t[-1] + 1, 20)); ax.set_xlabel("時刻（分）"); ax.set_title(title, fontsize=11.5)
    axes[0].set_ylabel("窓のしずくの数（平均、対数の目盛り）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.tight_layout()
    save(fig, "a3741_count_by_minute.png", SRC + "。左は200枚ずつ、右は40枚ずつの平均", y=.0)

    # ---- 図3：決まりを変えたときの比 ----
    show = [("主な場（200枚）", out["main"])] + [(f"場の作り直し {i + 1}", v) for i, v in enumerate(out["remake"].values())] \
        + [(n, out["rules"][n]) for n, kw in RULES[1:]] + [("大きいしずくほど半径の伸びが遅い", out["square"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True)
    for ax, t in zip(axes, ("40", "80")):
        for i, (n, v) in enumerate(show):
            m, lo, hi = v[t]["ratio_3200_over_400"]
            ax.plot([lo, hi], [i, i], color=INK, lw=1.2); ax.plot(m, i, "o", color=ORANGE if i == 0 else GRAY, ms=8)
            ax.text(min(lo, m - .025) - .025, i, f"{round_half_up(m, 2):.2f}", va="center", ha="right", fontsize=9)
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 1.6); ax.set_xlabel("始め3,200個の窓の数 ÷ 始め400個の窓の数"); ax.set_title(f"{t}分後")
        ax.text(.98, -.75, "400個からが多い", ha="right", fontsize=9); ax.text(1.02, -.75, "3,200個からが多い", fontsize=9)
    axes[0].set_yticks(range(len(show))); axes[0].set_yticklabels([n for n, _ in show], fontsize=9.5); axes[0].set_ylim(len(show) - .5, -1.2)
    fig.tight_layout()
    save(fig, "a3741_variants.png", SRC + "。横線は平均の幅。作り直しと最後の行は40枚ずつ、ほかの決まりは25枚ずつ", y=.0)


if __name__ == "__main__":
    main()
