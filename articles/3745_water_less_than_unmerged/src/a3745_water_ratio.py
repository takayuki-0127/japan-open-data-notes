"""3745 触れても合わさらずに育つと見込んだ水の量に比べて、合わさる窓の水の量は何%か（窓のしずく）

合わさるだけの場（80分・400枚）。合わさらない見込みは、始めの半径＋育ち×分 の3乗を足した式の値。
"""
import csv, json, time
from matplotlib.patches import Circle, Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3745）。場の乱数の種 3741"
REMAKE = [374101, 374102, 374103, 374104, 374105]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for q in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in q])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(q) for q in csv.reader(f)}) == 1


def pct(t):
    return [100 * v for v in t]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def say(*a):
    print(f"{time.process_time():7.1f}秒", *a, flush=True)
T = list(range(0, 81, 5))
MAIN = (20, 40, 80)


def run(runs, times, seed=FIELD_SEED, drops=DROPS, **kw):
    """窓ごと・時刻ごとの 合わさる窓の水・合わさらない見込みの水・半径の2乗の合計（両方）"""
    square = kw.get("law") == "square"; g = kw.get("grow", GROW); out = []
    see = lambda t, x, y, r, j: (water(r), float((r * r).sum()), len(r))
    for k in range(runs):
        d = first_drops(k, seed, drops)
        a = np.array(grow_window(*d, max(times), see, times, **kw)[0], float)
        alone = [np.sqrt(d[2] ** 2 + g * t) if square else d[2] + g * t for t in times]
        out.append(np.column_stack([a[:, 0], [water(q) for q in alone], a[:, 1], [(q * q).sum() for q in alone], a[:, 2]]))
    return np.array(out)


def bands(a, times, want):
    return {str(t): pct(ratio_band(a[:, times.index(t), 0], a[:, times.index(t), 1])) for t in want}


def window_picture():
    """1枚目の窓の40分後。合わさらない見込みと、合わさる窓を同じ大きさで並べる"""
    x, y, r = first_drops(0); u = r + GROW * 40
    keep = grow_window(x, y, r, 40.001, lambda t, x, y, r, j: (x, y, r), [40])[0][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    for ax, (a, b, c), color, title in ((axes[0], (x, y, u), "none", "触れても合わさらない見込み"), (axes[1], keep, BLUE, "合わさる窓")):
        for p, q, s in zip(a, b, c):
            m = Circle((p, q), s, facecolor=color, edgecolor=INK if color == "none" else BLUE, lw=.7, alpha=.75 if color != "none" else 1)
            ax.add_patch(m); m.set_clip_path(Rectangle((0, 0), 100, 100, transform=ax.transData))
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
        for s in ax.spines.values(): s.set_visible(True)
        ax.set_xlabel("横（mm）"); ax.set_ylabel("縦（mm）")
        ax.set_title(f"{title}\n{len(c)}個・{round_half_up(water(np.asarray(c)), 0):,.0f}立方mm", fontsize=12)
    fig.suptitle("この場の40分後（1枚目の窓）", y=1.0); fig.tight_layout()
    save(fig, "a3745_window_40min.png", SRC + "。円はしずくの半径どおり。窓からはみ出た円は端で切って描いた")
    return {"count": len(keep[2]), "water": water(keep[2]), "water_alone": water(u), "pct": 100 * water(keep[2]) / water(u)}


def main():
    out = {"field_check": check()}; say("場の確かめ", out["field_check"]["all_equal"])
    a = run(RUNS, T); say("主")
    out["main"] = {"windows": RUNS, "pct": bands(a, T, T[1:]),
                   "water": {str(t): float(a[:, i, 0].mean()) for i, t in enumerate(T)},
                   "water_alone": {str(t): float(a[:, i, 1].mean()) for i, t in enumerate(T)},
                   "count": {str(t): float(a[:, i, 4].mean()) for i, t in enumerate(T)},
                   # 1分に集まる水は、半径の2乗の合計（表の広さ）に比例する
                   "intake_pct": {str(t): pct(ratio_band(a[:, i, 2], a[:, i, 3])) for i, t in enumerate(T)},
                   "window_pct_min_max": {str(t): [float(v) for v in ((100 * a[:, T.index(t), 0] / a[:, T.index(t), 1]).min(), (100 * a[:, T.index(t), 0] / a[:, T.index(t), 1]).max())] for t in MAIN}}
    s = [0, *MAIN]
    out["remake"] = {str(q): bands(run(200, s, q), s, MAIN) for q in REMAKE}; say("作り直し")
    sq = dict(law="square", grow=SQUARE_GROW)
    rules = {"同時にふれたら大きいしずくの組から合わせる": dict(first="largest"), "合わさる場所を大きい方の場所にする": dict(place="larger"),
             "半径の2乗が同じ速さで増える育ち方": sq, "半径の育ちを半分（1分0.02mm）に": dict(grow=.02), "半径の育ちを2倍（1分0.08mm）に": dict(grow=.08),
             "時間を0.5分ずつ刻む": dict(step=.5), "時間を0.25分ずつ刻む": dict(step=.25), "時間を0.125分ずつ刻む": dict(step=.125)}
    out["rules"] = {"主な場（始めの100枚）": bands(a[:100], T, MAIN)}
    for n, kw in rules.items():
        out["rules"][n] = bands(run(100, s, **kw), s, MAIN)
    say("決まりを変える")
    out["drops"] = {}
    for n, runs in ((100, 200), (400, 100), (1600, 100), (3200, 25)):
        q = run(runs, s, drops=n)
        out["drops"][str(n)] = {"windows": runs, "pct": bands(q, s, MAIN), "water": {str(t): float(q[:, s.index(t), 0].mean()) for t in MAIN}}
    out["drops"]["800"] = {"windows": RUNS, "pct": {str(t): out["main"]["pct"][str(t)] for t in MAIN}, "water": {str(t): out["main"]["water"][str(t)] for t in MAIN}}
    say("始めの数")
    out["picture_window1_40min"] = window_picture()

    m = out["main"]
    write_csv(RES / "by_minute.csv", ["minute", "water_mm3", "water_if_not_merged_mm3", "pct", "pct_low", "pct_high", "intake_pct", "drops"],
              [[t, m["water"][str(t)], m["water_alone"][str(t)], *(m["pct"][str(t)] if t else pct(ratio_band(a[:, 0, 0], a[:, 0, 1]))), m["intake_pct"][str(t)][0], m["count"][str(t)]] for t in T])
    rows = [[k, *[v for t in MAIN for v in p[str(t)]]] for g in ("rules", "remake") for k, p in out[g].items()]
    rows += [[f"始めのしずく{n}個", *[v for t in MAIN for v in q["pct"][str(t)]]] for n, q in out["drops"].items()]
    write_csv(RES / "variants.csv", ["variant", *[f"pct_{t}min{e}" for t in MAIN for e in ("", "_low", "_high")]], rows)
    write_csv(DATA / "per_window.csv", ["window", *[f"{n}_{t}min" for t in MAIN for n in ("water_mm3", "water_if_not_merged_mm3")]],
              [[k + 1, *[float(a[k, T.index(t), i]) for t in MAIN for i in (0, 1)]] for k in range(RUNS)])

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax[0].plot(T, a[:, :, 1].mean(0) / 1000, color=INK, ls=":", lw=2, label="合わさらない見込み（式）")
    ax[0].plot(T, a[:, :, 0].mean(0) / 1000, color=BLUE, lw=2.4, label="合わさる窓（400枚の平均）")
    ax[0].set_ylabel("窓の水の量（1,000立方mm）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[0].set_title("水の量", fontsize=12)
    p = [m["pct"][str(t)][0] for t in T[1:]]
    ax[1].plot(T[1:], p, color=BLUE, lw=2.4, marker="o", ms=4)
    for t in MAIN:
        v = m["pct"][str(t)][0]; ax[1].annotate(f"{t}分後\n{round_half_up(v, 1)}%", (t, v), xytext=(-6, -10), textcoords="offset points", ha="right", va="top", fontsize=10)
    ax[1].axhline(100, color=INK, ls=":", lw=1.2); ax[1].set_ylim(0, 108); ax[1].set_ylabel("合わさらない見込みに対する割合（%）"); ax[1].set_title("見込みの何%か", fontsize=12)
    for q in ax: q.set_xlabel("始めからの時間（分）"); q.set_xlim(0, 82); q.set_ylim(bottom=0)
    fig.suptitle("この場では、水は増え続けるが、見込みとの開きは後ほど大きい", y=1.0); fig.tight_layout()
    save(fig, "a3745_water_by_minute.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1, 1.15]})
    color = {"100": GRAY, "400": GREEN, "800": BLUE, "1600": GRAY, "3200": ORANGE}; mark = dict(zip(color, "vsoD^"))
    for n in color:
        v = [out["drops"][n]["pct"][str(t)][0] for t in MAIN]
        ax[0].plot(MAIN, v, color=color[n], marker=mark[n], lw=2, ls="--" if n == "1600" else "-", label=f"始め{int(n):,}個")
    ax[0].set_ylim(0, 105); ax[0].set_xlim(15, 85); ax[0].set_xticks(MAIN); ax[0].set_xlabel("始めからの時間（分）"); ax[0].set_ylabel("合わさらない見込みに対する割合（%）")
    ax[0].legend(frameon=False, fontsize=9, loc="lower left"); ax[0].set_title("始めのしずくの数を変える", fontsize=12)
    names = list(out["rules"])[1:6]; lab = ["大きい組から\n合わせる", "合わさる場所を\n大きい方に", "半径の2乗が\n同じ速さ", "育ちを半分に\n（1分0.02mm）", "育ちを2倍に\n（1分0.08mm）"]
    pos = np.arange(len(names) + 2)[::-1]
    for t, mk in zip(MAIN, "osD"):
        ax[1].plot(m["pct"][str(t)][0], pos[0], mk, color=BLUE, ms=8)
        ax[1].plot([out["remake"][str(q)][str(t)][0] for q in REMAKE], [pos[1]] * 5, mk, color=GRAY, ms=6, alpha=.7)
        ax[1].plot([out["rules"][n][str(t)][0] for n in names], pos[2:], mk, color=GRAY, ms=7, label=f"{t}分後")
        ax[1].axvline(m["pct"][str(t)][0], color=LIGHT, lw=1, zorder=0)
    ax[1].set_yticks(pos); ax[1].set_yticklabels(["主な場", "場の作り直し\n5通り", *lab], fontsize=9); ax[1].set_xlim(0, 100); ax[1].set_xlabel("合わさらない見込みに対する割合（%）")
    ax[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3); ax[1].set_title("決まりを1つ変える", fontsize=12)
    fig.suptitle("何%になるかは、始めの数と育ち方で動く", y=1.0); fig.tight_layout()
    save(fig, "a3745_variants.png", SRC)
    json.dump(out, open(RES / "a3745_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); say("終わり")


if __name__ == "__main__":
    main()
