"""3874 すぐ下の積み木に合わせて置くのと、いちばん下の積み木に合わせて置くのとでは、ずれ4mm・6mmで60段までに崩れる割合は何%ずつ違うのか？（積み木の塔のずれ）

共通の場（乱数の種3873）の、150段まで積む20,000本を使う。2つの合わせ方に、同じ乱数のずれを当てる。
"""
import csv
import json
import math
import time
from common import *

SRC = "出典：作成者が置いた架空の塔（乱数の種 3873）。1辺4cmの積み木、20,000本"
SIZES, STOPS, TOP = (4, 5, 6), (20, 30, 60), 60
WAYS = [("last", "すぐ下に合わせる", place_on_last, ORANGE), ("first", "いちばん下に合わせる", place_on_first, PURPLE)]


# ---- この場面で足した道具 ----
RULES = [("base", "共通の場"), ("smaller", "①ずれを全部0.8倍"), ("larger", "②ずれを全部1.25倍"), ("flat", "③平らな散らばり"),
         ("far", "④10段に1段ほど3倍ずれる"), ("upper", "⑤上の段ほど大きくずれる"), ("hands", "⑥手つきが塔で違う"),
         ("edge", "⑦ふちから1mmは支えない"), ("finished", "⑧積み終わった形だけで見る")]
REDO = [387301, 387302, 387303, 387304, 387305]


def upper_factor(levels):
    """2〜levels 段目の倍率（上の段ほど大きくずれる塔）：0.8＋0.02×段"""
    return (0.8 + 0.02 * np.arange(2, levels + 1))[None, :, None]


def hand_factor(n):
    """手つきの倍率（塔の番号の順に、3分の2倍と3分の4倍が交互）"""
    return np.where(np.arange(n) % 2 == 0, 2 / 3, 4 / 3)[:, None, None]


def other_draws(kind):
    """形を変えたずれのもと（標準偏差1）。flat：平ら、far：10段に1段ほどだけ3倍"""
    rng = np.random.default_rng([FIELD_SEED, 2 if kind == "flat" else 3])

    def pull(shape):
        if kind == "flat":
            return rng.uniform(-3 ** .5, 3 ** .5, shape)
        g = rng.standard_normal(shape); far = rng.random(shape[:2] + (1,)) < 0.1
        return g * np.where(far, 3, 1) / 1.8 ** .5
    z = pull((TOWERS, LEVELS - 1, 2))
    return z, np.concatenate([z[:HIGH_TOWERS], pull((HIGH_TOWERS, HIGH_LEVELS - LEVELS, 2))], 1)


def rule_draws(key, z, zh):
    """決まりを1つ変えた、ずれのもと（20段の塔・150段の塔）と、1辺の半分、積み終わった形だけで見るか"""
    if key in ("flat", "far"):
        z, zh = other_draws(key)
    k = {"smaller": 0.8, "larger": 1.25}.get(key, 1.0)
    if key == "upper":
        z, zh = z * upper_factor(LEVELS), zh * upper_factor(HIGH_LEVELS)
    elif key == "hands":
        z, zh = z * hand_factor(TOWERS), zh * hand_factor(HIGH_TOWERS)
    elif k != 1.0:
        z, zh = z * k, zh * k
    return z, zh, HALF - 1 if key == "edge" else HALF, key == "finished"


def r4(v):
    """四捨五入で小数4桁（入れ子のまま）"""
    if isinstance(v, dict):
        return {k: r4(a) for k, a in v.items()}
    if isinstance(v, (list, tuple)):
        return [r4(a) for a in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v


def r1(v):
    """図に書く数：小数4桁にしてから、四捨五入で小数1桁"""
    return round_half_up(round_half_up(v, 4), 1)


def span(vals):
    """作り直し5通りの最小と最大"""
    return [min(vals), max(vals)]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([r4(v) for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw_tower(ax, x, color=BROWN, mark=None):
    """塔を正面から描く（縦横の長さの比はそのまま）。x：横の場所（mm）。mark：印を付ける境目（下から1、2…）"""
    for i, v in enumerate(x):
        ax.add_patch(plt.Rectangle((v - 20, i * 20), 40, 20, fc="white", ec=color, lw=0.8))
    if mark:
        lo, hi = max(x[mark - 1], x[mark]) - 20, min(x[mark - 1], x[mark]) + 20
        ax.plot([lo, hi], [mark * 20] * 2, color=INK, lw=3, solid_capstyle="butt")
        ax.plot([np.mean(x[mark:])], [mark * 20], "v", color=ORANGE, ms=8, mec="white", mew=0.8, zorder=5)
    ax.axhline(0, color=INK, lw=1); ax.set_aspect("equal"); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)


def both(zh, sizes=(4, 6), half=HALF, finished=False):
    """2つの合わせ方の、60段までに崩れたか"""
    o = {}
    for s in sizes:
        for w, _, put, _ in WAYS:
            p = put(s * zh[:, :TOP - 1])
            o[s, w] = (room(p, half=half) < 0).any(1) if finished else collapse(p, half=half)[0] <= TOP
    return o


def levels(zh, sizes):
    return {(s, w): collapse(put(s * zh[:, :TOP - 1]))[0] for s in sizes for w, _, put, _ in WAYS}


def tail(x):
    """左右対称の山の形で、標準偏差の x 倍より外に出る割合（両側）"""
    return math.erfc(x / 2 ** .5)


def slip_formula(s, n=TOP):
    """式：いちばん下に合わせる塔で、置いた1個がすぐ下から20mmより外れる割合を、となりどうしが別々として n 段分まとめる"""
    q = 1 - (1 - tail(20 / s)) ** 2; r = 1 - (1 - tail(20 / (s * 2 ** .5))) ** 2
    return (1 - (1 - q) * (1 - r) ** (n - 2)) * 100


def main():
    t0 = time.time(); out = {"field_check": checked_field()}
    z, zh = draws(); lv, wh, pp = {}, {}, {}
    for s in SIZES:
        for w, _, put, _ in WAYS:
            pp[s, w] = put(s * zh[:, :TOP - 1]); lv[s, w], wh[s, w] = collapse(pp[s, w])
    out["main"] = {f"{s}mm": {w: {f"by{n}": share_band(lv[s, w] <= n) for n in STOPS} for w, *_ in WAYS} for s in SIZES}
    out["gap_last_minus_first_pt"] = {f"{s}mm": {f"by{n}": gap_band(lv[s, "last"] <= n, lv[s, "first"] <= n) for n in STOPS} for s in SIZES}
    out["fallen_towers_by60"] = {f"{s}mm": {w: int((lv[s, w] <= TOP).sum()) for w, *_ in WAYS} for s in SIZES}
    # 低い段では、いちばん下に合わせるほうが多く崩れる
    more = lambda s, n: gap_band(lv[s, "first"] <= n, lv[s, "last"] <= n)
    out["low_levels_first_minus_last_pt"] = {f"{s}mm": {f"by{n}": more(s, n) for n in range(3, 13)} for s in SIZES}
    out["low_levels_pct"] = {f"{s}mm": {w: {f"by{n}": float((lv[s, w] <= n).mean() * 100) for n in range(3, 13)} for w, *_ in WAYS} for s in SIZES}
    last_more = lambda v, s: max([n for n in range(3, TOP + 1) if (v[s, "first"] <= n).mean() > (v[s, "last"] <= n).mean()], default=0)
    out["first_falls_more_up_to_level"] = {f"{s}mm": last_more(lv, s) for s in SIZES}
    out["median_level_last"] = {f"{s}mm": median_band(lv[s, "last"]) for s in SIZES}
    out["median_level_first"] = {"6mm": median_band(lv[6, "first"])}
    hi = collapse(place_on_first(4 * zh))[0]
    out["first_4mm_higher"] = {f"by{n}": share_band(hi <= n) for n in (60, 100, 150)}
    # いちばん下に合わせる塔は、どう崩れたか
    out["first_just_slipped_off"] = {}
    for s in SIZES:
        a = lv[s, "first"] <= TOP; slip = wh[s, "first"][a] == lv[s, "first"][a] - 1
        out["first_just_slipped_off"][f"{s}mm"] = {"share_pct": share_band(slip), "formula_by60_pct": slip_formula(s), "counted_by60_pct": float(a.mean() * 100)}
    # となりとのずれ（√2倍）と、60段目のいちばん下からのずれ（√59倍）
    out["step_between_neighbours_4mm"] = {w: {"sd_mm": float(np.diff(pp[4, w], axis=1)[:, 1:].std()), "formula_mm": f} for w, f in (("last", 4.0), ("first", 4 * 2 ** .5))}
    out["top60_from_bottom_4mm"] = {w: {"sd_mm": float(pp[4, w][:, -1].std()), "formula_mm": f} for w, f in (("last", 4 * 59 ** .5), ("first", 4.0))}
    # 作り直し
    redo, low = [], {s: [] for s in SIZES}
    for sd in REDO:
        v = levels(draws(sd)[1], SIZES); d = {k: float((a <= TOP).mean() * 100) for k, a in v.items()}
        for s in SIZES:
            d[s, "gap"] = d[s, "last"] - d[s, "first"]
            low[s].append((float(((v[s, "first"] <= 5).mean() - (v[s, "last"] <= 5).mean()) * 100), last_more(v, s)))
        redo.append(d)
    out["redo_low_levels"] = {f"{s}mm": {"first_minus_last_by5_pt": span([x[0] for x in low[s]]), "first_falls_more_up_to_level": span([x[1] for x in low[s]])} for s in SIZES}
    out["redo"] = {f"{s}mm": {w: span([r[s, w] for r in redo]) for w in ("last", "first", "gap")} for s in SIZES}
    # 決まりを1つ変える
    rules, counts = {}, {}
    for key, _ in RULES:
        _, a, half, fin = rule_draws(key, z, zh)
        f = both(a, (4, 6), half, fin); rules[key] = {k: float(v.mean() * 100) for k, v in f.items()}
        counts[key] = {f"{s}mm_{w}": int(v.sum()) for (s, w), v in f.items()}
        for s in (4, 6):
            rules[key][s, "gap"] = rules[key][s, "last"] - rules[key][s, "first"]
    out["rules"] = {k: {f"{s}mm_{w}": v for (s, w), v in d.items()} for k, d in rules.items()}
    out["rules_fallen_towers"] = counts
    out["flat_widest_mm"] = {f"{s}mm": {"one_step": s * 3 ** .5, "neighbours": 2 * s * 3 ** .5} for s in (4, 6)}
    curve = {k: [float((v <= n).mean() * 100) for n in range(2, TOP + 1)] for k, v in lv.items()}

    # 図1に描く塔：いちばん多い組み合わせ（4mmで、すぐ下に合わせると崩れ、いちばん下に合わせると60段まで立つ）の最初の1本
    kind = (lv[4, "last"] <= TOP) & (lv[4, "first"] > TOP); no = int(np.flatnonzero(kind)[0])
    out["picture"] = {"tower_no": no + 1, "last_falls_at": int(lv[4, "last"][no]), "share_of_this_kind_pct": float(kind.mean() * 100)}

    (RES / "a3874_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "fallen_share.csv", ["shift_mm", "aligned_to", "up_to_level", "fallen_pct", "band_low", "band_high"],
              [[s, w, n, *out["main"][f"{s}mm"][w][f"by{n}"]] for s in SIZES for w, *_ in WAYS for n in STOPS])
    ks = [(s, w) for s in (4, 6) for w in ("last", "first", "gap")]
    write_csv(RES / "rules.csv", ["rule"] + [f"{s}mm_{w}" for s, w in ks], [[nm] + [rules[k][q] for q in ks] for k, nm in RULES])
    write_csv(DATA / "fallen_by_level.csv", ["up_to_level"] + [f"fallen_pct_{s}mm_{w}" for s in SIZES for w, *_ in WAYS],
              [[n] + [curve[s, w][n - 2] for s in SIZES for w, *_ in WAYS] for n in range(2, TOP + 1)])

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 8.6), sharey=True)
    for ax, (w, nm, _, c) in zip(axes, WAYS):
        n = min(TOP, int(lv[4, w][no])); draw_tower(ax, pp[4, w][no, :n, 0], c); ax.set_xlim(-110, 110); ax.set_ylim(-10, 1230)
        ax.set_title(nm, fontsize=12); ax.set_xlabel(f"{n}段目で崩れた所" if lv[4, w][no] <= TOP else "60段まで立っている")
    axes[0].set_yticks([k * 200 for k in range(7)]); axes[0].set_yticklabels(["机"] + [f"{k}0段" for k in range(1, 7)])
    fig.suptitle("同じ乱数・ずれ4mmで、合わせる相手だけを変えた塔（正面から）", y=0.95, fontsize=12)
    save(fig, "a3874_two_towers.png", SRC + f"の{no + 1}本目\n（片方だけ崩れる、いちばん多い組み合わせのうち最初の1本）。長さの比はそのまま", y=0.04)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True); x = np.arange(2, TOP + 1)
    for ax, s in zip(axes, SIZES):
        for w, nm, _, c in WAYS:
            v = curve[s, w]; ax.plot(x, v, color=c, lw=2.2, label=nm); t = f"{round_half_up(v[-1], 2)}%" if v[-1] > 99.9 else f"{r1(v[-1])}%"
            ax.annotate(t, (60, v[-1]), xytext=(0, -24 if (w == "first" and s == 6) else 6), textcoords="offset points", ha="right", fontsize=9.5, color=INK)
        ax.set_title(f"ずれ{s}mm"); ax.set_xlim(0, 61); ax.set_ylim(0, 108); ax.set_xlabel("積んだ段")
    axes[0].set_ylabel("それまでに崩れた塔（%）")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center"); fig.subplots_adjust(top=0.82)
    save(fig, "a3874_by_level.png", SRC)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True); y = np.arange(len(RULES))[::-1]
    for ax, s in zip(axes, (4, 6)):
        for w, nm, _, c in WAYS:
            v = [rules[k][s, w] for k, _ in RULES]; ax.plot(v, y, "o", color=c, ms=11 if w == "last" else 7, mec="white", label=nm, clip_on=False, zorder=4)
        ax.hlines(y, [rules[k][s, "first"] for k, _ in RULES], [rules[k][s, "last"] for k, _ in RULES], color=GRAY, lw=1.2)
        ax.axhline(7.5, color=GRAY, lw=0.8, ls=":"); ax.set_xlim(0, 100); ax.set_xlabel("60段までに崩れた塔（%）"); ax.set_title(f"ずれ{s}mm")
    axes[0].set_yticks(y); axes[0].set_yticklabels([nm for _, nm in RULES]); axes[1].tick_params(labelleft=False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.0)); fig.subplots_adjust(top=0.84, wspace=0.12)
    save(fig, "a3874_rules.png", SRC)
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
