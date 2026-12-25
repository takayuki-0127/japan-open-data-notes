"""最初の300人だけが違う2つの芝生で、踏み跡がどれだけ重なるか
使い方：python a3614_first_steps.py（主な値と図）、python a3614_first_steps.py check（作り直しと置き方を変えた確かめ。主な値のあとに流す）"""
import copy, csv, json, sys, time
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from common import *

NO = 3614
REMAKE = (360901, 360902, 360903, 360904, 360905)          # 作り直しの場の種（30通りずつ）
VARIANTS = {"別の6か所": dict(gates=GATES_B), "感じ方のぶれ5%": dict(feel=0.05), "草の歩きにくさ1.6倍": dict(hard=1.6), "16方向に動く": dict(ways=16)}
SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）。記事3614"


def r4(v):
    """入れ物の中の小数を、四捨五入で小数4桁にそろえる"""
    if isinstance(v, dict):
        return {str(k): r4(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [r4(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 4) + 0.0
    return int(v) if isinstance(v, np.integer) else v


def write_json(name, d):
    (RES / name).write_text(json.dumps(r4(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([r4(list(r)) for r in rows])
    back = list(csv.reader(open(path, encoding="utf-8"))); assert all(len(r) == len(head) for r in back)


def change(a, b):
    """平均どうしの割り算 a÷b−1 を%で。幅つき"""
    return [100 * (v - 1) for v in ratio_band(a, b)]


def checked(s):
    got = rounded(field_check(s)); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def lawn(ax, gates=GATES):
    """芝生1枚の下地：ふちの舗装路と出入り口"""
    ax.set_xlim(-2.6, 32.6); ax.set_ylim(-2.6, 32.6); ax.set_aspect("equal")
    for x, y, w, h in ((-.5, -.5, 31, 1), (-.5, 29.5, 31, 1), (-.5, .5, 1, 29), (29.5, .5, 1, 29)):
        ax.add_patch(Rectangle((x, y), w, h, color=GRAY, alpha=.45, lw=0))
    for n, (x, y) in zip("ABCDEF", gates):
        ax.plot(x, y, "o", color=INK, ms=5, zorder=5)
        ax.text(x + (1.5 if x == 30 else -1.5 if x == 0 else 0), y + (1.5 if y == 30 else -1.6 if y == 0 else 0), n, ha="center", va="center", fontsize=11, zorder=6)
    ax.set_xlabel("右へ（m）"); ax.set_ylabel("上へ（m）"); ax.set_xticks(range(0, 31, 10)); ax.set_yticks(range(0, 31, 10))


def paint(ax, mask, **k):
    for y, x in np.argwhere(mask):
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, **k))
FIRST = (10, 50, 100, 300, 600, 3000)                      # 行き先と感じ方の違う、最初の人数


def nan_band(v):
    v = np.asarray(v, float); return mean_band(v[~np.isnan(v)])


def near(a, b):
    """a の踏み跡のマスのうち、b の踏み跡が同じマスか隣（斜めも入れて1マス先）にある割合。a と b を入れかえた値との平均"""
    def wide(m):
        p = np.pad(m, ((0, 0), (1, 1), (1, 1))); return np.any([p[:, 1 + y:SIDE + 1 + y, 1 + x:SIDE + 1 + x] for y in (-1, 0, 1) for x in (-1, 0, 1)], 0)
    ca, cb = (np.where(cells(m) > 0, cells(m), np.nan) for m in (a, b)); return (cells(a & wide(b)) / ca + cells(b & wide(a)) / cb) / 2


def two_lawns(runs, seed, other_seed, firsts, **kw):
    """最初の人だけ行き先と感じ方の違う2つの芝生。残りの人は同じ人・同じ感じ方"""
    a = simulate(runs, seed=seed, keep_at=(30, 100, 270), **kw); ca, o, per = cells(trail(a["trod"])), {}, {}
    for n in firsts:
        b = simulate(runs, seed=seed, swap_first=(n // 10, generators(runs, other_seed)), **kw); v = overlap(trail(a["trod"]), trail(b["trod"])); cb = cells(trail(b["trod"]))
        gap = np.abs(a["length"][:, -30:].mean((1, 2)) - b["length"][:, -30:].mean((1, 2)))
        o[n] = {"near_pct": [100 * x for x in nan_band(near(trail(a["trod"]), trail(b["trod"])))], "overlap_pct": [100 * x for x in nan_band(v)], "overlap_pct_line3": [100 * x for x in nan_band(overlap(trail(a["trod"], .3), trail(b["trod"], .3)))], "overlap_pct_line7": [100 * x for x in nan_band(overlap(trail(a["trod"], .7), trail(b["trod"], .7)))],
                "min_p10_p90_max_pct": [100 * float(q_inv(v[~np.isnan(v)], q)) for q in (0, .1, .9, 1)], "undefined_runs": int(np.isnan(v).sum()), "trail_cells": [ca.mean(), cb.mean()],
                "trail_cells_gap_abs": float(np.abs(ca - cb).mean()), "length_last300": [a["length"][:, -30:].mean(), b["length"][:, -30:].mean()], "length_gap_abs_m": float(gap.mean())}
        per[n] = (v, ca, cb, gap, b)
    m = ca.mean(); o["chance_pct"] = 100 * float(m * m / 841 / (2 * m - m * m / 841)); o["same_lawn_2700_vs_3000_pct"] = [100 * x for x in nan_band(overlap(trail(a["keep"][270]), trail(a["trod"])))]
    return o, per, a


def main():
    o, per, a = two_lawns(RUNS, FIELD_SEED, NO, FIRST); fc = checked(a)
    write_json("a3614_main.json", {"field_check": fc, "runs": RUNS, "result": o}); print(fc["all_equal"], json.dumps(r4(o), ensure_ascii=False))
    write_csv(RES / "by_first_people.csv", ["first_people_different", "overlap_pct", "low", "high", "near_pct", "line3_pct", "line7_pct", "trail_cells_other", "length_gap_abs_m"], [[n, *o[n]["overlap_pct"], o[n]["near_pct"][0], o[n]["overlap_pct_line3"][0], o[n]["overlap_pct_line7"][0], o[n]["trail_cells"][1], o[n]["length_gap_abs_m"]] for n in FIRST])
    v, ca, cb, gap, b = per[300]; write_csv(DATA / "by_lawn.csv", ["lawn", "overlap_pct", "trail_cells_base", "trail_cells_other", "length_gap_abs_m"], [[i, 100 * w[0], *w[1:]] for i, w in enumerate(zip(v, ca, cb, gap))])
    # 図1：1つ目の芝生
    m0, m1 = trail(a["trod"])[0], trail(b["trod"])[0]; fig, ax = plt.subplots(figsize=(7.9, 6)); lawn(ax)
    paint(ax, m0 & ~m1, color=BLUE, lw=0); paint(ax, m1 & ~m0, color=ORANGE, lw=0); paint(ax, m0 & m1, color=INK, lw=0)
    ax.legend(handles=[Patch(color=BLUE, label="もとの芝生だけ"), Patch(color=ORANGE, label="最初の300人が\n違う芝生だけ"), Patch(color=INK, label="両方"), Patch(color=GRAY, alpha=.45, label="ふちの舗装路")], loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    ax.set_title(f"3,000人のあとの踏み跡の重なり（1つ目の芝生、{round_half_up(100 * v[0], 1)}%）"); save(fig, "a3614_map.png", SOURCE + "。違う側の最初の300人は種 3614")
    # 図2：違う人数ごと
    fig, ax = plt.subplots(figsize=(7.6, 4.5)); xs = np.arange(len(FIRST)); w = np.array([o[n]["overlap_pct"] for n in FIRST])
    ax.bar(xs, w[:, 0], .6, color=ORANGE); ax.errorbar(xs, w[:, 0], [w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt="none", ecolor=INK, capsize=4, lw=1.1)
    for x, q in zip(xs, w):
        ax.text(x, q[2] + 1, f"{round_half_up(q[0], 1)}%", ha="center", fontsize=10)
    ax.axhline(o["chance_pct"], color=INK, ls=":", lw=1.3, label="同じ数のマスをでたらめに選ぶとき（式）")
    ax.set_xticks(xs, [f"{n:,}人" for n in FIRST]); ax.set_xlabel("行き先と感じ方の違う、最初の人数"); ax.set_ylabel("踏み跡の重なり（%）"); ax.set_ylim(0, 100); ax.legend(frameon=False)
    ax.set_title("最初の何人が違うと、踏み跡はどれだけ重なるか（60通りの平均と幅）"); save(fig, "a3614_by_first_people.png", SOURCE)
    # 図3：芝生ごと
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); ax.hist(100 * v, np.arange(0, 101, 5), color=LIGHT, ec="white"); ax.axvline(o[300]["overlap_pct"][0], color=ORANGE, lw=2, label="60通りの平均")
    ax.set_xlim(0, 100); ax.set_xlabel("踏み跡の重なり（%）"); ax.set_ylabel("芝生の数"); ax.legend(frameon=False); ax.set_title("最初の300人だけが違う2つの芝生の重なり（60通り）"); save(fig, "a3614_by_lawn.png", SOURCE)


def check():
    big = json.loads((RES / "a3614_main.json").read_text(encoding="utf-8"))["result"]["300"]; o = {"remake": {}, "variant": {}}
    for i, sd in enumerate(REMAKE):
        o["remake"][sd] = two_lawns(30, sd, 361401 + i, (300,))[0]; print(sd, r4(o["remake"][sd][300]["overlap_pct"]), flush=True)
    for name, kw in VARIANTS.items():
        o["variant"][name] = two_lawns(20, FIELD_SEED, NO, (300,), **kw)[0]; print(name, r4(o["variant"][name][300]["overlap_pct"]), flush=True)
    write_json("a3614_check.json", o); rows = [("共通の場（60通り）", big), *((f"作り直し{i + 1}（30通り）", v[300]) for i, v in enumerate(o["remake"].values())), *((f"{k}（20通り）", v[300]) for k, v in o["variant"].items())]
    write_csv(RES / "robust.csv", ["case", "overlap_pct", "low", "high", "near_pct", "trail_cells_base", "trail_cells_other", "length_gap_abs_m", "undefined_runs"], [[k, *v["overlap_pct"], v["near_pct"][0], *v["trail_cells"], v["length_gap_abs_m"], v["undefined_runs"]] for k, v in rows])


if __name__ == "__main__":
    t = time.process_time(); {"main": main, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
    print("CPU", round(time.process_time() - t, 1), "秒")
