"""3749 流れ始めたあとの窓では、上の半分と下の半分のどちらに水が多く残り、上の半分が全体の何%を持つのか？（窓のしずく）

流れる場（半径4mm で真下へ流れ、空いた所に新しいしずくが付く）を1分ごとに見て、
しずくの真ん中が窓の縦の半分より上にあるしずくの水と、窓全体の水を数える。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の窓（記事3749。乱数の種 3741）"
REMAKE = [374101, 374102, 374103, 374104, 374105]
SQUARE = dict(law="square", grow=SQUARE_GROW)

def r4(v):
    """結果の書き出し用：四捨五入で小数4桁（入れ子もそのまま）"""
    if isinstance(v, dict):
        return {str(k): r4(q) for k, q in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [r4(q) for q in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([r4(list(q)) for q in rows])


def write_main(name, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **r4(out)}
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("field_check", out["field_check"]["all_equal"])


def draw_window(ax, x, y, r, color=BLUE, width=WIDTH, height=HEIGHT):
    """窓の絵。円は半径どおり、縦横の比は1対1"""
    from matplotlib.collections import EllipseCollection
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.set_aspect("equal")
    ax.add_collection(EllipseCollection(2 * r, 2 * r, np.zeros(len(r)), units="xy", offsets=np.c_[x, y],
                                        transOffset=ax.transData, facecolors=color, edgecolors="none"))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK)


def halves(height):
    def see(t, x, y, r, j):
        v = WATER * r ** 3; up = y > height / 2
        return (v.sum(), v[up].sum(), len(r), up.sum(), v[y > height * 2 / 3].sum(), v[y < height / 3].sum())
    return see


def flow(runs, minutes=MINUTES_FLOW, seed=FIELD_SEED, height=HEIGHT, rate=NEW_RATE, **kw):
    """流れる場。返り値：[窓, 分, 値] と、流れの記録の並び"""
    a, f = [], []
    n = int(round(DROPS * height / HEIGHT))
    for k in range(runs):
        o, g = grow_window(*first_drops(k, seed, n, height=height), minutes, halves(height), np.arange(1, minutes + 1),
                           later=later_drops(k, minutes, seed, rate, height=height), run_off=RUN_OFF, **kw)
        a.append(o); f.append(np.array(g, float).reshape(-1, 7))
    return np.array(a, float), f


def span(a, first=90, last=180):
    """first〜last 分（1分ごと、両端を入れる）を窓ごとに平均して、上の半分の割合などを出す"""
    b = a[:, first - 1:last]; m = b.mean(1)
    return {"upper_pct": [100 * q for q in ratio_band(m[:, 1], m[:, 0])],
            "upper_drops_pct": 100 * m[:, 3].mean() / m[:, 2].mean(),
            "top_third_pct": 100 * m[:, 4].mean() / m[:, 0].mean(), "bottom_third_pct": 100 * m[:, 5].mean() / m[:, 0].mean(),
            "minutes_upper_more_pct": 100 * (b[:, :, 1] > b[:, :, 0] / 2).mean(),
            "windows": len(a), "windows_upper_more": int((m[:, 1] > m[:, 0] / 2).sum()),
            "window_upper_pct_min": 100 * (m[:, 1] / m[:, 0]).min(), "window_upper_pct_max": 100 * (m[:, 1] / m[:, 0]).max(),
            "upper_water": m[:, 1].mean(), "lower_water": (m[:, 0] - m[:, 1]).mean(), "all_water": m[:, 0].mean(),
            "upper_one_drop": m[:, 1].mean() / m[:, 3].mean(),
            "lower_one_drop": (m[:, 0] - m[:, 1]).mean() / (m[:, 2] - m[:, 3]).mean()}


def main():
    t0 = time.time(); say = lambda *q: print(*q, round(time.time() - t0, 1), flush=True)
    a, f = flow(RUNS_FLOW, 360)                       # 180分までは、180分で止めた窓と同じ（下で確かめる）
    b, g = flow(20)
    out = {"same_until_180": bool(np.array_equal(a[:20, :180], b))}
    out["main"] = span(a)
    late = np.concatenate([q[(q[:, 0] > 90) & (q[:, 0] <= 180)] for q in f])
    out["main"]["start_height_after_90"] = late[:, 1].mean()
    out["main"]["start_upper_half_pct"] = 100 * (late[:, 1] > 50).mean()
    first = np.array([q[0, 0] for q in f])
    out["main"]["first_run_minute"] = first.mean()
    out["other_spans"] = {"181-360": span(a, 181, 360), "181-270": span(a, 181, 270), "271-360": span(a, 271, 360), "90-360": span(a, 90, 360)}
    m = a.mean(0); share = 100 * m[:, 1] / m[:, 0]
    out["by_minute_upper_pct"] = {t: share[t - 1] for t in range(20, 361, 20)}
    s = share[89:180]
    out["lowest_90_180"] = [int(90 + s.argmin()), s.min()]; out["highest_90_180"] = [int(90 + s.argmax()), s.max()]
    s = share[180:360]
    out["lowest_181_360"] = [int(181 + s.argmin()), s.min()]; out["highest_181_360"] = [int(181 + s.argmax()), s.max()]
    say("主")
    out["remake"] = {}
    for v in REMAKE:
        out["remake"][v] = span(flow(40, seed=v)[0])
    u = [q["upper_pct"][0] for q in out["remake"].values()]
    out["remake_range"] = [min(u), max(u)]
    out["remake_windows_upper_more"] = [sum(q["windows_upper_more"] for q in out["remake"].values()), sum(q["windows"] for q in out["remake"].values())]
    say("作り直し")
    rules = {}
    for name, kw in (("いちばん大きいしずくの組から先に合わせる", dict(first="largest")), ("合わさった場所を大きい方の場所にする", dict(place="larger")),
                     ("流れが、飲み込んだしずくの側へ横にずれる", dict(run_x="middle")), ("新しく付くしずくを3分の1にする", dict(rate=NEW_RATE / 3)),
                     ("新しく付くしずくを3倍にする", dict(rate=NEW_RATE * 3)), ("時間を0.5分ずつ刻む", dict(step=.5)), ("時間を0.25分ずつ刻む", dict(step=.25)),
                     ("時間を0.125分ずつ刻む", dict(step=.125))):
        rules[name] = {"minutes": "90〜180", **span(flow(40, **kw)[0])}
    q, g = flow(40, 360, **SQUARE)
    rules["大きいしずくほど半径の伸びが遅い"] = {"minutes": "181〜360", **span(q, 181, 360), "first_run_minute": np.mean([v[0, 0] for v in g])}
    out["rules"] = rules; say("決まり")
    out["height"] = {}
    for h, n in ((50., 100), (200., 50)):
        q, g = flow(n, 360, height=h)
        out["height"][int(h)] = {"90-180": span(q), "181-360": span(q, 181, 360),
                                 "runs_to_180": np.mean([(v[:, 0] <= 180).sum() for v in g])}
    say("縦の長さ")

    # ---- 書き出し ----
    write_csv(DATA / "by_minute.csv", ["minute", "upper_water_mm3", "lower_water_mm3", "upper_pct", "upper_drops", "lower_drops"],
              [(t + 1, m[t, 1], m[t, 0] - m[t, 1], share[t], m[t, 3], m[t, 2] - m[t, 3]) for t in range(360)])
    rows = [("主な置き方", "90〜180", out["main"])] + [(k, v["minutes"], v) for k, v in rules.items()]
    rows += [(f"窓の縦{h // 10}cm", s.replace("-", "〜"), v) for h, w in out["height"].items() for s, v in w.items() if s in ("90-180", "181-360")]
    write_csv(RES / "places.csv", ["place", "minutes", "windows", "upper_pct", "upper_pct_band_low", "upper_pct_band_high", "minutes_upper_more_pct"],
              [(k, s, v["windows"], *v["upper_pct"], v["minutes_upper_more_pct"]) for k, s, v in rows])
    write_csv(DATA / "each_window.csv", ["window", "upper_pct_90_180", "upper_pct_181_360"],
              [(k + 1, 100 * a[k, 89:180, 1].sum() / a[k, 89:180, 0].sum(), 100 * a[k, 180:, 1].sum() / a[k, 180:, 0].sum()) for k in range(len(a))])
    write_main("a3749_main.json", out)

    # ---- 図1：窓の絵（3つの時刻で上が多い最初の窓） ----
    at = (60, 100, 160)
    for k in range(RUNS_FLOW):
        o, _ = grow_window(*first_drops(k), 180, lambda t, x, y, r, j: (x, y, r), at, later=later_drops(k, 180), run_off=RUN_OFF)
        up = [100 * (r[y > 50] ** 3).sum() / (r ** 3).sum() for x, y, r in o]
        if min(up) > 50 and abs(up[1] - share[99]) < 5 and abs(up[2] - share[159]) < 10:
            break
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1))
    for ax, t, (x, y, r), u in zip(axes, at, o, up):
        draw_window(ax, x, y, r); ax.axhline(50, color=INK, lw=1, ls=":")
        ax.set_title(f"{t}分：上の半分が{round_half_up(u, 1):.1f}%", fontsize=11.5)
    fig.suptitle("流れ始めたあとの窓。点線より上に水が多いが、割合は時刻で動く", y=0.93, fontsize=13)
    save(fig, "a3749_windows.png", SRC + f"。{k + 1}枚目の窓（3つの時刻とも上が多く、割合が100枚の平均に近い最初の窓）", y=0.12)
    # ---- 図2：時刻ごと ----
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True)
    T = np.arange(1, 361); ax = axes[0]
    ax.axvspan(90, 180, color="#f1f0ec", lw=0)
    ax.plot(T, share, color=BLUE, lw=2); ax.axhline(50, color=INK, lw=1, ls=":")
    ax.text(355, 47, "半々（50%）", ha="right", va="top", fontsize=9.5)
    ax.text(135, 103, "90〜180分：合わせて61.3%" if round_half_up(out["main"]["upper_pct"][0], 1) == 61.3 else "", ha="center", va="top", fontsize=10)
    ax.set_ylim(0, 105); ax.set_ylabel("上の半分が持つ水（%）"); ax.set_title("流れる前は半々。流れ始めたあとの割合は、時刻で大きく動く")
    ax = axes[1]; ax.axvspan(90, 180, color="#f1f0ec", lw=0)
    lo = m[:, 0] - m[:, 1]
    ax.fill_between(T, 0, lo, facecolor="white", edgecolor=BLUE, hatch="///", lw=.6, label="下の半分")
    ax.fill_between(T, lo, m[:, 0], facecolor=BLUE, lw=0, label="上の半分")
    ax.set_ylabel("窓に残る水（立方mm）"); ax.set_xlabel("始めからの時間（分）"); ax.set_xlim(0, 360); ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.legend(frameon=False, loc="upper right")
    ax.set_title("水の量そのものも波を打つ")
    fig.tight_layout(); save(fig, "a3749_by_minute.png", SRC + "。100枚の平均。1分ごと")
    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    bars = [("主な置き方（90〜180分）", out["main"], BLUE), ("同（181〜360分）", out["other_spans"]["181-360"], BLUE),
            ("窓の縦5cm（90〜180分）", out["height"][50]["90-180"], GREEN), ("窓の縦20cm（90〜180分）", out["height"][200]["90-180"], ORANGE)]
    bars += [(k + ("（181〜360分）" if v["minutes"] != "90〜180" else ""), v, GRAY) for k, v in rules.items() if "刻む" not in k]
    for i, (k, v, c) in enumerate(bars):
        p = v["upper_pct"]; ax.barh(i, p[0], color=c, height=.62); ax.plot(p[1:], [i, i], color=INK, lw=1.4)
        ax.text(p[2] + 1, i, f"{round_half_up(p[0], 1):.1f}%", va="center", fontsize=9.5)
    ax.axvline(50, color=INK, lw=1, ls=":"); ax.set_yticks(range(len(bars))); ax.set_yticklabels([q[0] for q in bars], fontsize=9.5)
    ax.invert_yaxis(); ax.set_xlim(0, 85); ax.set_xlabel("上の半分が持つ水（%）。点線は半々、黒い線は幅")
    ax.set_title("数えた置き方では、どれも上の半分が多い")
    save(fig, "a3749_places.png", SRC, y=-0.01)
    say("終わり")


if __name__ == "__main__":
    main()
