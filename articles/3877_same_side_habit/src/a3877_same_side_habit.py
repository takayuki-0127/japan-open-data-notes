"""3877：いつも同じ向きへずれる癖があると、30段までに崩れる割合は何%になるか"""
import csv, json
from common import *

S = SPREAD
NO = int(Path(__file__).name[1:5])
REMAKE = [(i, FIELD_SEED * 100 + i, NO * 100 + i) for i in range(1, 6)]     # 作り直し5通りの種


def other_draws(kind, seed=FIELD_SEED):
    """ずれの形を変えたもと（標準偏差1）。flat：平らな散らばり、far：10段に1段ほどだけ3倍ずれる"""
    rng = np.random.default_rng([seed, 2 if kind == "flat" else 3])
    def f(shape):
        if kind == "flat":
            return rng.uniform(-3 ** .5, 3 ** .5, shape)
        g = rng.standard_normal(shape); far = rng.random(shape[:2] + (1,)) < 0.1
        return g * np.where(far, 3, 1) / 1.8 ** .5
    z = f((TOWERS, 19, 2)); return z, np.concatenate([z[:HIGH_TOWERS], f((HIGH_TOWERS, 130, 2))], 1)


def changed_fields(z, zh):
    """決まりを1つ変えた8通り：（名前、20段のもと、150段のもと、1辺の半分に掛ける前の引き分mm、積み終わりだけで見るか）"""
    up = lambda a: a * (0.8 + 0.02 * np.arange(2, a.shape[1] + 2))[None, :, None]
    hand = np.where(np.arange(TOWERS) % 2 == 0, 2 / 3, 4 / 3)[:, None, None]
    yield "ずれを全部0.8倍", z * .8, zh * .8, 0, False
    yield "ずれを全部1.25倍", z * 1.25, zh * 1.25, 0, False
    yield "平らな散らばり", *other_draws("flat"), 0, False
    yield "10段に1段ほどだけ3倍ずれる", *other_draws("far"), 0, False
    yield "上の段ほど大きくずれる", up(z), up(zh), 0, False
    yield "手元の確かさが塔で違う", z * hand, zh * hand[:HIGH_TOWERS], 0, False
    yield "ふちから1mmは支えない", z, zh, 1, False
    yield "積み終わった形だけで見る", z, zh, 0, True


def r4(v):
    """四捨五入で小数4桁（入れ子も）"""
    if isinstance(v, dict): return {str(k): r4(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)): return [r4(a) for a in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([r4(list(r)) for r in rows])


def low_high(main, vals):
    """作り直し5通りの最小〜最大と、主な値がその外に出るか"""
    a, b = r4(float(min(vals))), r4(float(max(vals))); return {"min": a, "max": b, "main_outside": not a <= r4(float(main)) <= b}


def check():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def ended_out(p, half):
    """積み終わった形だけで見て、どこかの境目が外へ出ているか"""
    return (room(p, half=half) < 0).any(1)


def habit(z, bias, sd, levels):
    """横の片側へ1段ごとに bias mm、そのほかに標準偏差 sd mm のでたらめなずれ"""
    return place_on_last(sd * z[:, :levels - 1] + np.array([bias, 0.]))


def share30(z, bias, sd, half=HALF, end=False):
    p = habit(z, bias, sd, 30)
    return ended_out(p, half) if end else collapse(p, half=half)[0] <= 30


BIAS, SDS = (0, 0.5, 1, 1.5, 2), (1, 2, 3, 4)
MAIN = [(b, s) for b in (0, 1, 2) for s in (1, 3)]
LV = list(range(5, 61))


def cross(small, big):
    """でたらめなずれ1mm（small）の崩れた割合が、3mm（big）を初めて上回る段"""
    return next(n for n in range(2, 151) if (small <= n).mean() > (big <= n).mean())


def main():
    out = {"field_check": check()}
    z, zh = draws()
    # 癖だけ（でたらめなずれ0）で崩れる段。式：いちばん下の境目で、上に k 個あると真ん中は 癖×(k＋1)÷2 寄る
    only = []
    for b in (0.5, 1, 1.5, 2, 3):
        n = int(collapse(place_on_last(np.tile(np.array([b, 0.]), (1, 149, 1))))[0][0])
        k = 1
        while b * (k + 1) / 2 <= HALF: k += 1
        only.append((b, n, k + 1))
    out["habit_only"] = [{"habit_mm": b, "level_counted": n, "level_formula": f} for b, n, f in only]
    level, grid = {}, {}
    for b in BIAS:
        for s in SDS:
            lv = collapse(habit(zh, b, s, 150))[0]; level[b, s] = lv
            grid[b, s] = {"share30": share_band(lv <= 30), "count30": int((lv <= 30).sum()), "half_level": median_band(lv),
                          "p10_p90": [float(q_inv(lv, .1)), float(q_inv(lv, .9))], "stand150": share_band(lv > 150)}
    out["main"] = {f"habit{b}_random{s}": grid[b, s] for b, s in MAIN}
    out["grid"] = {f"habit{b}_random{s}": v for (b, s), v in grid.items()}
    out["towers"] = len(zh)
    # 線を置く段を変える
    curve = {(b, s): [float((level[b, s] <= n).mean() * 100) for n in LV] for b in BIAS for s in SDS}
    out["gap_habit2_random1_minus_random3"] = {str(n): gap_band(level[2, 1] <= n, level[2, 3] <= n) for n in (15, 18, 19, 20, 21, 22, 25, 30)}
    out["gap_habit1_random1_minus_random3"] = {str(n): gap_band(level[1, 1] <= n, level[1, 3] <= n) for n in (30, 35, 40, 41, 42, 45, 50, 60)}
    out["share_habit2"] = {str(n): [share_band(level[2, s] <= n) for s in (1, 3)] for n in (15, 18, 19, 20, 21, 22, 25, 30)}
    out["share_habit1"] = {str(n): [share_band(level[1, s] <= n) for s in (1, 3)] for n in (20, 30, 35, 40, 41, 42, 45, 50, 60)}
    out["first_level_random1_above_random3"] = {f"habit{b}": cross(level[b, 1], level[b, 3]) for b in (1, 2)}
    # 作り直し
    cr = {1: [], 2: []}
    re = {m: [] for m in MAIN}; re_half = {m: [] for m in MAIN}
    for _, seed, _ in REMAKE:
        _, h = draws(seed); got = {}
        for m in MAIN:
            lv = got[m] = collapse(habit(h, *m, 150))[0]; re[m].append(float((lv <= 30).mean() * 100)); re_half[m].append(float(q_inv(lv, .5)))
        for b in cr: cr[b].append(cross(got[b, 1], got[b, 3]))
    out["remake_first_level_random1_above_random3"] = {f"habit{b}": low_high(out["first_level_random1_above_random3"][f"habit{b}"], v) for b, v in cr.items()}
    out["remake_share30"] = {f"habit{b}_random{s}": low_high(grid[b, s]["share30"][0], re[b, s]) for b, s in MAIN}
    out["remake_half_level"] = {f"habit{b}_random{s}": low_high(grid[b, s]["half_level"][0], re_half[b, s]) for b, s in MAIN}
    out["remake_none1_count_of_100000"] = int(round(sum(re[0, 1]) / 100 * len(zh)))
    # 決まりを1つ変える（癖の大きさはそのまま）
    ch = [("共通の場", *[grid[m]["share30"] for m in MAIN])]
    for nm, _, h, cut, end in changed_fields(z, zh):
        ch.append((nm, *[share_band(share30(h, *m, half=HALF - cut, end=end)) for m in MAIN]))
    out["changed"] = {c[0]: {f"habit{b}_random{s}": v for (b, s), v in zip(MAIN, c[1:])} for c in ch}
    # 書き出し
    write_csv(RES / "habit_by_random.csv", ["habit_mm", "random_sd_mm", "fallen_by_30_pct", "fallen_low95", "fallen_high95", "half_level", "half_level_low95", "half_level_high95", "level_10pct", "level_90pct", "standing_at_150_pct"],
              [(b, s, *v["share30"], *v["half_level"], *v["p10_p90"], v["stand150"][0]) for (b, s), v in grid.items()])
    write_csv(RES / "changed_rules.csv", ["rule"] + [f"habit{b}_random{s}_pct" for b, s in MAIN], [(c[0], *[v[0] for v in c[1:]]) for c in ch])
    write_csv(DATA / "fallen_by_level.csv", ["level"] + [f"habit{b}_random{s}_pct" for b in BIAS for s in SDS], [(n, *[curve[b, s][i] for b in BIAS for s in SDS]) for i, n in enumerate(LV)])
    finish(out); figures(zh, level, grid, curve, out)


def figures(zh, level, grid, curve, out):
    src = "出典：作成者が置いた架空の積み木の塔（乱数の種 3873、20,000本）"
    # 図1：30段までに崩れた割合
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for j, (s, c, nm) in enumerate(((1, GREEN, "でたらめなずれ1mm"), (3, BLUE, "でたらめなずれ3mm"))):
        v = [grid[b, s]["share30"][0] for b in (0, 1, 2)]; x = np.arange(3) + (j - .5) * .36
        ax.bar(x, v, .34, color=c, label=nm)
        for a, b_, y in zip(x, (0, 1, 2), v):
            ax.text(a, y + 1.5, "0本" if grid[b_, s]["count30"] == 0 else f"{round_half_up(r4(y), 1)}%", ha="center", fontsize=11)
    ax.set_xticks(range(3), ["癖なし", "同じ向きへ1mm", "同じ向きへ2mm"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("30段までに崩れた塔（%）")
    ax.set_title("いつも同じ向きへずれる癖と、30段までに崩れる割合", loc="left"); ax.legend(frameon=False, loc="upper left"); save(fig, "a3877_share_by_30.png", src)
    # 図2：段ごとの割合
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, b, f in zip(axs, (1, 2), (41, 21)):
        for s, c in ((1, GREEN), (3, BLUE)):
            ax.plot(LV, curve[b, s], color=c, lw=2.2, label=f"でたらめなずれ{s}mm")
        ax.axvline(f, color=INK, ls=":", lw=1.2); ax.text(f + .6, 3, f"癖だけなら\n{f}段目（式）", fontsize=8, va="bottom")
        ax.axvline(30, color=GRAY, lw=1); ax.text(29.4, 101.5, "30段", fontsize=9, color=GRAY, ha="right")
        ax.set_title(f"同じ向きへ{b}mmの癖", loc="left"); ax.set_xlabel("積んだ段"); ax.set_ylim(0, 108); ax.set_xlim(5, 60)
    axs[0].set_ylabel("その段までに崩れた塔（%）"); axs[1].legend(frameon=False, loc="center right"); fig.tight_layout(); save(fig, "a3877_by_level.png", src)
    # 図3：塔の絵（崩れた段が真ん中の値と同じ、いちばん番号の若い塔）
    fig, axs = plt.subplots(1, 4, figsize=(10.5, 7), sharey=True)
    for ax, (b, s) in zip(axs, ((0, 3), (1, 3), (1, 1), (2, 1))):
        m = int(grid[b, s]["half_level"][0]); i = int(np.flatnonzero(level[b, s] == m)[0]); x = habit(zh[i:i + 1], b, s, 150)[0, :m, 0]
        for n, a in enumerate(x): ax.add_patch(plt.Rectangle((a - 20, n), 40, 1, fc="white", ec=BROWN, lw=.9))
        ax.set_xlim(-60, 85); ax.set_ylim(0, 54); ax.set_title(f"癖{b}mm・でたらめ{s}mm\n{m}段目で崩れる" if b else f"癖なし・でたらめ{s}mm\n{m}段目で崩れる", fontsize=11); ax.set_xlabel("横の場所（mm）")
    axs[0].set_ylabel("段")
    fig.suptitle("崩れる時に置いた段までの形（半分が崩れる段でちょうど崩れた塔のうち、番号がいちばん若い塔。高さは縮めて描いた）", fontsize=11, y=1.0); fig.tight_layout(); save(fig, "a3877_towers.png", src)


if __name__ == "__main__":
    main()
