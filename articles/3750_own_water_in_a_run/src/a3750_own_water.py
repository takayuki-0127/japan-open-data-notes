"""3750 180分に窓から流れ落ちた水のうち、流れ始めたしずくが初めから持っていた分は合わせて何%で、残りは1回に何個のしずくから集めるのか？（窓のしずく）

流れる場の流れを1回ずつ書き出し、流れ始めた瞬間の水と、下の端までに飲み込んだ水・しずくの数を数える。
割合は、水の合計どうしの割り算（主）と、1回ごとの割合の平均の2通りで出す。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の窓（記事3750。乱数の種 3741）"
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


def flow(runs, minutes=MINUTES_FLOW, seed=FIELD_SEED, rate=NEW_RATE, **kw):
    """流れる場の、流れの記録を窓ごとに返す"""
    return [np.array(grow_window(*first_drops(k, seed), minutes, later=later_drops(k, minutes, seed, rate),
                                 run_off=RUN_OFF, **kw)[1], float).reshape(-1, 7) for k in range(runs)]


def cut(f, lo, hi):
    return [q[(q[:, 0] > lo) & (q[:, 0] <= hi)] for q in f]


def tell(f):
    """流れの記録の並びから、2通りの割合と、飲み込んだ数を出す"""
    own = np.array([q[:, 2].sum() for q in f]); fell = np.array([(q[:, 2] + q[:, 3]).sum() for q in f])
    n = np.array([len(q) for q in f], float); eat = np.array([q[:, 4].sum() for q in f])
    A = np.concatenate(f); s = 100 * A[:, 2] / (A[:, 2] + A[:, 3])
    each = np.array([(100 * q[:, 2] / (q[:, 2] + q[:, 3])).sum() for q in f])
    return {"windows": len(f), "runs": len(A), "runs_per_window": n.mean(),
            "own_pct_of_total": [100 * q for q in ratio_band(own, fell)], "eaten_drops": list(ratio_band(eat, n)),
            "own_pct_each_run_mean": list(ratio_band(each, n)), "fell_per_window": fell.mean(), "own_per_window": own.mean(),
            "eaten_q10_50_90": [int(q_inv(A[:, 4], v)) for v in (.1, .5, .9)], "own_pct_q10_50_90": [q_inv(s, v) for v in (.1, .5, .9)],
            "eaten_none_pct": 100 * (A[:, 4] == 0).mean(), "own_water_mean": A[:, 2].mean(), "fell_water_mean": (A[:, 2] + A[:, 3]).mean(),
            "one_eaten_drop_water": A[:, 3].sum() / A[:, 4].sum(), "radius_at_bottom": A[:, 5].mean(),
            "start_over_4mm_pct": 100 * (np.cbrt(A[:, 2] / WATER) > RUN_OFF + 1e-4).mean()}


def part(A, k):
    q = A[k]; w = q[:, 2] + q[:, 3]; a = A[:, 2] + A[:, 3]
    return {"runs_pct": 100 * len(q) / len(A), "fell_water_pct": 100 * w.sum() / a.sum(), "own_pct_of_total": 100 * q[:, 2].sum() / w.sum(),
            "own_pct_each_run_mean": (100 * q[:, 2] / w).mean(), "eaten_drops": q[:, 4].mean(), "fell_water_mean": w.mean()}


def main():
    t0 = time.time(); say = lambda *q: print(*q, round(time.time() - t0, 1), flush=True)
    f360 = flow(RUNS_FLOW, 360); f = cut(f360, -1, 180)
    b = flow(20)
    out = {"same_until_180": all(np.array_equal(p, q) for p, q in zip(f[:20], b)), "main": tell(f)}
    A = np.concatenate(f)
    out["water_of_4mm"] = WATER * RUN_OFF ** 3
    out["first_run"] = tell([q[:1] for q in f])
    out["spans"] = {"0-90": tell(cut(f360, -1, 90)), "90-180": tell(cut(f360, 90, 180)), "180-360": tell(cut(f360, 180, 360)), "0-360": tell(f360)}
    out["by_start_height"] = {f"{a}-{c}": part(A, (A[:, 1] >= a) & (A[:, 1] < c + (c == 100))) for a, c in ((0, 25), (25, 50), (50, 75), (75, 100))}
    out["by_eaten"] = {k: part(A, (A[:, 4] >= a) & (A[:, 4] <= c)) for k, a, c in (("0-4", 0, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20-29", 20, 29), ("30-", 30, 1e9))}
    say("主")
    out["remake"] = {v: tell(flow(40, seed=v)) for v in REMAKE}
    out["remake_range"] = {k: [min(q[k][0] for q in out["remake"].values()), max(q[k][0] for q in out["remake"].values())]
                           for k in ("own_pct_of_total", "eaten_drops", "own_pct_each_run_mean")}
    say("作り直し")
    rules = {}
    for name, kw in (("いちばん大きいしずくの組から先に合わせる", dict(first="largest")), ("合わさった場所を大きい方の場所にする", dict(place="larger")),
                     ("流れが、飲み込んだしずくの側へ横にずれる", dict(run_x="middle")), ("新しく付くしずくを3分の1にする", dict(rate=NEW_RATE / 3)),
                     ("新しく付くしずくを3倍にする", dict(rate=NEW_RATE * 3)), ("時間を0.5分ずつ刻む", dict(step=.5)), ("時間を0.25分ずつ刻む", dict(step=.25)),
                     ("時間を0.125分ずつ刻む", dict(step=.125))):
        rules[name] = {"minutes": "0〜180", **tell(flow(40, **kw))}
    rules["大きいしずくほど半径の伸びが遅い"] = {"minutes": "0〜360", **tell(flow(40, 360, **SQUARE))}
    out["rules"] = rules; say("決まり")

    # ---- 書き出し ----
    head = ["runs", "own_pct_of_total", "own_pct_band_low", "own_pct_band_high", "own_pct_each_run_mean", "eaten_drops", "eaten_band_low", "eaten_band_high"]
    pick = lambda v: (v["runs"], *v["own_pct_of_total"], v["own_pct_each_run_mean"][0], *v["eaten_drops"])
    write_csv(RES / "places.csv", ["place", "minutes"] + head,
              [("主な置き方", "0〜180", *pick(out["main"]))] + [("主な置き方", k.replace("-", "〜"), *pick(v)) for k, v in out["spans"].items()]
              + [(k, v["minutes"], *pick(v)) for k, v in rules.items()])
    ph = list(out["by_eaten"]["0-4"])
    write_csv(RES / "by_group.csv", ["group", "range"] + ph, [("始めの高さ（mm）", k.replace("-", "〜"), *v.values()) for k, v in out["by_start_height"].items()]
              + [("飲み込んだ数（個）", k.replace("-", "〜"), *v.values()) for k, v in out["by_eaten"].items()])
    write_csv(DATA / "each_run.csv", ["window", "minute", "start_height_mm", "own_water_mm3", "eaten_water_mm3", "eaten_drops", "radius_at_bottom_mm"],
              [(k + 1, *q[:4], int(q[4]), q[5]) for k, w in enumerate(f) for q in w])
    write_main("a3750_main.json", out)

    r1 = lambda v: f"{round_half_up(v, 1):.1f}"
    # ---- 図1：割り方で変わる ----
    M = out["main"]; s = 100 * A[:, 2] / (A[:, 2] + A[:, 3]); w = A[:, 2] + A[:, 3]; edge = np.arange(0, 101, 5)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for ax, wt, v, t in ((axes[0], None, M["own_pct_each_run_mean"][0], "1回を1つと数える"), (axes[1], w, M["own_pct_of_total"][0], "落ちた水の量で重みを付ける")):
        h = np.histogram(s, edge, weights=wt)[0]; h = 100 * h / h.sum()
        ax.bar(edge[:-1] + 2.5, h, width=4.6, color=LIGHT); ax.axvline(v, color=BLUE, lw=2)
        ax.text(v + 1.5, 23.5, f"平均 {r1(v)}%", color=INK, fontsize=10.5); ax.set_title(t, fontsize=12); ax.set_xlim(0, 100); ax.set_ylim(0, 25)
        ax.set_xlabel("1回の流れで、流れ始めたしずくが\n初めから持っていた分（%）")
    axes[0].set_ylabel("割合（%）")
    fig.suptitle(f"同じ{len(A):,}回の流れでも、割り方で平均が変わる", y=1.01, fontsize=13)
    save(fig, "a3750_two_averages.png", SRC + "。180分・窓100枚", y=-0.06)
    # ---- 図2：始めの高さごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); g = out["by_start_height"]; lab = ["0〜25", "25〜50", "50〜75", "75〜100"]; X = np.arange(4)
    own = [v["own_pct_of_total"] for v in g.values()]; ax = axes[0]
    ax.bar(X, own, color=BLUE, width=.6, label="初めから持っていた分"); ax.bar(X, 100 - np.array(own), bottom=own, color=BROWN, width=.6, label="途中で飲み込んだ分")
    for i, v in enumerate(own):
        ax.text(i, v / 2, r1(v) + "%", ha="center", va="center", color="white", fontsize=10.5)
    ax.set_ylim(0, 100); ax.set_ylabel("落ちた水の中身（%）"); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=9.5)
    ax = axes[1]; e = [v["eaten_drops"] for v in g.values()]; ax.bar(X, e, color=BROWN, width=.6)
    for i, v in enumerate(e):
        ax.text(i, v + .3, r1(v) + "個", ha="center", fontsize=10.5)
    ax.set_ylim(0, 20); ax.set_ylabel("1回に飲み込む数（個）"); ax.set_title("飲み込む数", fontsize=12)
    for ax in axes:
        ax.set_xticks(X); ax.set_xticklabels(lab); ax.set_xlabel("流れ始めた高さ（下の端から、mm）")
    fig.tight_layout(); save(fig, "a3750_by_height.png", SRC + "。180分・窓100枚")
    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    bars = [("主な置き方", M, BLUE)] + [(k + ("（360分）" if v["minutes"] == "0〜360" else ""), v, GRAY) for k, v in rules.items() if "刻む" not in k]
    for ax, key, unit, lim, t in ((axes[0], "own_pct_of_total", "%", 45, "初めから持っていた分（合わせて、%）"), (axes[1], "eaten_drops", "個", 39, "1回に飲み込む数（個）")):
        for i, (k, v, c) in enumerate(bars):
            p = v[key]; ax.barh(i, p[0], color=c if key[0] == "o" or i else BROWN, height=.62); ax.plot(p[1:], [i, i], color=INK, lw=1.4)
            ax.text(p[2] + .6, i, r1(p[0]) + unit, va="center", fontsize=9.5)
        ax.set_xlim(0, lim); ax.set_xlabel(t + "。黒い線は幅")
    axes[0].set_yticks(range(len(bars))); axes[0].set_yticklabels([q[0] for q in bars], fontsize=9.5); axes[0].invert_yaxis()
    fig.suptitle("新しく付くしずくの数で、飲み込む数は大きく動く", fontsize=13); fig.tight_layout()
    save(fig, "a3750_places.png", SRC)
    say("終わり")


if __name__ == "__main__":
    main()
