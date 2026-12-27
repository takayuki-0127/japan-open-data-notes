"""3880：ずれ3mmのまま1辺を2〜6cmと変えると、半分の塔が崩れる段は何段か"""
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


SIDES, SDS = (2, 3, 4, 5, 6), (2, 3, 4)
MAIN = (2, 3, 4, 6)


def end_half_level(p, half):
    """積み終わった形だけで見て、外へ出ている塔が半分以上になる、いちばん低い段（二分して探す。150段でも届かなければ151）"""
    f = lambda n: ended_out(p[:, :n], half).mean() >= .5
    lo, hi = 1, p.shape[1]
    if not f(hi): return hi + 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if f(m): hi = m
        else: lo = m
    return hi


def main():
    out = {"field_check": check()}
    z, zh = draws(); out["towers"] = len(zh); P = place_on_last(S * zh); grid, level = {}, {}
    for s in SDS:
        p = place_on_last(s * zh)
        for c in SIDES:
            lv = level[c, s] = collapse(p, half=5. * c)[0]
            grid[c, s] = {"side_over_sd": 10 * c / s, "half_level": median_band(lv), "p10_p90": [float(q_inv(lv, .1)), float(q_inv(lv, .9))], "stand150": share_band(lv > 150), "half_level_over_square": float(q_inv(lv, .5)) / (10 * c / s) ** 2 if q_inv(lv, .5) <= 150 else None}
    out["main"] = {f"{c}cm": grid[c, 3] for c in SIDES}; out["grid"] = {f"{c}cm_sd{s}mm": v for (c, s), v in grid.items()}
    # 式どおり：ずれ÷1辺が同じなら、塔1本ずつ同じ段
    out["same_ratio_same_level"] = {"6cm3mm_and_4cm2mm": bool((level[6, 3] == level[4, 2]).all()), "3cm3mm_and_4cm4mm": bool((level[3, 3] == level[4, 4]).all()), "3cm2mm_and_6cm4mm": bool((level[3, 2] == level[6, 4]).all())}
    prop = {c: collapse(P * c / 4, half=5. * c)[0] for c in (2, 3, 5, 6)}
    out["shift_in_proportion"] = {f"{c}cm": {"sd_mm": 3 * c / 4, "half_level": median_band(v), "same_as_4cm_every_tower": bool((v == level[4, 3]).all())} for c, v in prop.items()}
    med = {c: float(q_inv(level[c, 3], .5)) for c in SIDES}
    ex = lambda a, b: float(np.log(med[b] / med[a]) / np.log(b / a))
    out["times"] = {"level_6cm_over_2cm": med[6] / med[2], "square_law_6cm_over_2cm": 9, "level_4cm_over_2cm": med[4] / med[2], "level_6cm_over_3cm": med[6] / med[3], "square_law_double": 4, "power_2_to_6": ex(2, 6), "power_2_to_3": ex(2, 3), "power_4_to_6": ex(4, 6)}
    # 式：いちばん下の境目の振れ（上に k 個）と、その k の平方根に比例する形との比
    g = lambda k: ((k + 1) * (2 * k + 1) / (6 * k)) ** .5
    out["swing_formula"] = {str(int(med[c])) + "段の塔（上に" + str(int(med[c]) - 1) + "個）": {"side_cm": c, "swing_mm": 3 * g(med[c] - 1), "swing_over_half_side": 3 * g(med[c] - 1) / (5 * c), "over_sqrt_k_over_3": g(med[c] - 1) / ((med[c] - 1) / 3) ** .5} for c in SIDES}
    # 作り直し
    re = {c: [] for c in SIDES}; r6 = []; pw = []
    for _, seed, _ in REMAKE:
        _, h = draws(seed); p = place_on_last(S * h)
        for c in SIDES: re[c].append(float(q_inv(collapse(p, half=5. * c)[0], .5)))
        r6.append(re[6][-1] / re[2][-1])
    out["remake_half_level"] = {f"{c}cm": low_high(med[c], v) for c, v in re.items()}; out["remake_times_6_over_2"] = low_high(med[6] / med[2], r6)
    # 決まりを1つ変える
    ch = {"共通の場": {f"{c}cm": med[c] for c in MAIN}}
    for n_, _, h, cut, end in changed_fields(z, zh):
        p = place_on_last(S * h); ch[n_] = {f"{c}cm": float(end_half_level(p, 5. * c - cut)) if end else float(q_inv(collapse(p, half=5. * c - cut)[0], .5)) for c in MAIN}
    out["changed"] = ch
    write_csv(RES / "half_level.csv", ["side_cm", "sd_mm", "side_over_sd", "half_level", "half_level_low95", "half_level_high95", "level_10pct", "level_90pct", "standing_at_150_pct"],
              [(c, s, v["side_over_sd"], *v["half_level"], *v["p10_p90"], v["stand150"][0]) for (c, s), v in grid.items()])
    write_csv(RES / "changed_rules.csv", ["rule"] + [f"side{c}cm_half_level" for c in MAIN], [(n_, *v.values()) for n_, v in ch.items()])
    write_csv(DATA / "fallen_by_level.csv", ["level"] + [f"side{c}cm_pct" for c in SIDES], [(n, *[float((level[c, 3] <= n).mean() * 100) for c in SIDES]) for n in range(2, 151)])
    finish(out); figures(zh, level, grid, med)


def figures(zh, level, grid, med):
    src = "出典：作成者が置いた架空の積み木の塔（乱数の種 3873、20,000本）"; COL = {2: GREEN, 3: BLUE, 4: ORANGE}
    # 図1：1辺と、半分が崩れる段
    fig, ax = plt.subplots(figsize=(8.4, 4.9)); y = [med[c] for c in SIDES]
    ax.plot(SIDES, y, "-o", color=BLUE, lw=2, ms=7, label="数えた値（ずれ3mm）"); x = np.linspace(2, 6, 60); ax.plot(x, med[2] * (x / 2) ** 2, ":", color=INK, lw=1.4, label="1辺の2乗に比例するなら（2cmの14段から）")
    ax.plot([2, 6], [50, 50], color=GRAY, lw=1.5, label="ずれも1辺に比例するなら（式どおり同じ段）")
    for c, v in zip(SIDES, y): ax.annotate(f"{int(v)}段", (c, v), xytext=(8, -13), textcoords="offset points")
    ax.set_xticks(SIDES, [f"{c}cm" for c in SIDES]); ax.set_xlim(1.8, 6.5); ax.set_ylim(0, 135); ax.set_xlabel("積み木の1辺"); ax.set_ylabel("半分の塔が崩れる段"); ax.legend(frameon=False, loc="upper left"); ax.set_title("ずれが3mmのままなら、1辺が大きいほど高い段まで立つ", loc="left"); save(fig, "a3880_by_side.png", src)
    # 図2：1辺÷ずれで並べると1本の線
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    pts = sorted((v["side_over_sd"], v["half_level"][0]) for v in grid.values() if v["half_level"][0] <= 150); ax.plot(*zip(*pts), color=LIGHT, lw=5, zorder=1)
    for s, mk, off in ((2, "o", 0), (3, "s", 0), (4, "D", 0)):
        q = [(v["side_over_sd"], v["half_level"][0]) for (c, t), v in grid.items() if t == s and v["half_level"][0] <= 150]; ax.plot(*zip(*q), mk, color=COL[s], ms={2: 11, 3: 8, 4: 5}[s], label=f"ずれ{s}mm", zorder={2: 2, 3: 3, 4: 4}[s])
    ax.set_xlabel("1辺が、1段のずれの何倍か"); ax.set_ylabel("半分の塔が崩れる段"); ax.set_xlim(0, 22); ax.set_ylim(0, 120); ax.legend(frameon=False, loc="upper left"); ax.set_title("「1辺÷ずれ」で並べると、どの点も同じ線に乗る（式どおり）", loc="left"); save(fig, "a3880_one_line.png", src)
    # 図3：同じずれで積んだ1本目の塔を、1辺だけ変えて、崩れた段まで描く
    fig, axs = plt.subplots(1, 4, figsize=(10.5, 6.6), sharey=True); x = place_on_last(S * zh[:1])[0, :, 0]; top = max(min(int(level[c, 3][0]), 150) for c in MAIN)
    for ax, c in zip(axs, MAIN):
        n = int(level[c, 3][0]); m = min(n, 150)
        for k in range(m): ax.add_patch(plt.Rectangle((x[k] - 5 * c, k), 10 * c, 1, fc="white", ec=BROWN, lw=.7))
        ax.set_xlim(-60, 60); ax.set_ylim(0, top * 1.04); ax.set_title(f"1辺{c}cm\n" + (f"{n}段目で崩れる" if n <= 150 else "150段で立っている"), fontsize=11); ax.set_xlabel("横の場所（mm）")
    axs[0].set_ylabel("段"); fig.suptitle("同じずれ（ずれ3mm）で積んだ1本目の塔（高さは縮めて描いた）", fontsize=11, y=1.0); fig.tight_layout(); save(fig, "a3880_one_tower.png", src)


if __name__ == "__main__":
    main()
