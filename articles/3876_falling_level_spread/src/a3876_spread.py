"""3876 同じ決まりで積んだ塔でも、崩れる段は回ごとに何段から何段まで散らばり、ずれが3mmのときと4mmのときで、散らばりは平均の何%ずつなのか？（積み木の塔のずれ）

共通の場（乱数の種3873）の、150段まで積む20,000本を使う。立ったままの塔は151段として数える。
確かめに、150段で立っている塔だけを300段まで積み足す（151段目からの乱数の種3876）。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の塔（乱数の種 3873）。1辺4cmの積み木、20,000本"
SIZES, CAPS, FAR = (2.5, 3, 4), (40, 60, 80, 100, 150), 300
QS = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)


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


def spread_band(level, cap):
    """崩れた段（cap 段で立っていれば cap＋1段とする）の、標準偏差÷平均（%）と幅（20の組に分けた値の散らばりから）"""
    t = np.minimum(level, cap + 1).astype(float); v = t.std() / t.mean() * 100
    b = [u.std() / u.mean() * 100 for u in (t[i] for i in np.array_split(np.arange(len(t)), 20))]
    e = 1.96 * np.std(b, ddof=1) / 20 ** .5
    return [float(v), float(v - e), float(v + e)]


def summary(level, cap=HIGH_LEVELS):
    t = np.minimum(level, cap + 1).astype(float)
    return {"mean": float(t.mean()), "sd": float(t.std()), "sd_over_mean_pct": spread_band(level, cap),
            "levels_at_1_10_25_50_75_90_99pct": [int(q_inv(t, q)) for q in QS], "still_standing_pct": share_band(level > cap), "still_standing_towers": int((level > cap).sum())}


def go_on(e, more, level):
    """150段で立っている塔だけを、300段まで積み足す。e：1〜150段のずれ、more：151〜300段のずれ"""
    i = np.flatnonzero(level > HIGH_LEVELS); o = level.copy()
    if len(i):
        o[i] = collapse(place_on_last(np.concatenate([e[i], more[i]], 1)))[0]
    return o


def main():
    t0 = time.time(); out = {"field_check": checked_field()}
    z, zh = draws(); more = np.random.default_rng([3876, 1]).standard_normal((HIGH_TOWERS, FAR - HIGH_LEVELS, 2)); lv = {}
    for s in SIZES:
        lv[s] = collapse(place_on_last(s * zh))[0]; far = go_on(s * zh, s * more, lv[s])
        out[f"{s}mm"] = {**summary(lv[s]), "earliest_of_20000": int(lv[s].min()), "carried_on_to_300": summary(far, FAR),
                         "cut_at": {str(c): {"mean": float(np.minimum(lv[s], c + 1).mean()), "sd_over_mean_pct": spread_band(lv[s], c), "still_standing_pct": float((lv[s] > c).mean() * 100)} for c in CAPS}}
    out["mean_3_over_4"] = out["3mm"]["mean"] / out["4mm"]["mean"]
    # 作り直し
    redo = {k: {s: [] for s in SIZES} for k in ("base", "upper", "hands")}; up, hand, left = upper_factor(HIGH_LEVELS), hand_factor(HIGH_TOWERS), []
    for sd in REDO:
        a = draws(sd)[1]
        for s in SIZES:
            v = collapse(place_on_last(s * a))[0]; redo["base"][s].append((spread_band(v, HIGH_LEVELS)[0], *(int(q_inv(v, q)) for q in (0.1, 0.9)), int((v > HIGH_LEVELS).sum()), int(v.min())))
        for s in (3, 4):
            for k, m in (("upper", up), ("hands", hand)):
                redo[k][s].append(spread_band(collapse(place_on_last(s * a * m))[0], HIGH_LEVELS)[0])
    out["redo"] = {f"{s}mm": {"sd_over_mean_pct": span([r[0] for r in redo["base"][s]]), "level_10pct": span([r[1] for r in redo["base"][s]]), "level_90pct": span([r[2] for r in redo["base"][s]]),
                              "still_standing_towers": [r[3] for r in redo["base"][s]], "earliest": [r[4] for r in redo["base"][s]]} for s in SIZES}
    out["redo_rules"] = {k: {f"{s}mm": span(redo[k][s]) for s in (3, 4)} for k in ("upper", "hands")}
    # 決まりを1つ変える（⑧は崩れた段を数えられないので、ない）
    rules = {}; show = {}
    for key, _ in RULES[:-1]:
        _, a, half, _ = rule_draws(key, z, zh); rules[key] = {}
        for s in (3, 4):
            v = lv[s] if key == "base" else collapse(place_on_last(s * a), half=half)[0]; d = summary(v); rules[key][s] = d
            if key in ("base", "upper", "hands"):
                show[key, s] = v
            if key == "hands":
                far = go_on(s * a, s * more * hand, v); d["carried_on_to_300"] = summary(far, FAR)
                d["by_hand"] = {nm: summary(v[k::2]) for k, nm in ((0, "two_thirds"), (1, "four_thirds"))}
    out["rules"] = {k: {f"{s}mm": v for s, v in d.items()} for k, d in rules.items()}

    (RES / "a3876_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "spread_by_size.csv", ["shift_mm", "mean_level", "sd_level", "sd_over_mean_pct", "band_low", "band_high", "redo_min", "redo_max"] + [f"level_at_{round(q * 100)}pct" for q in QS] + ["still_standing_pct"],
              [[s, out[f"{s}mm"]["mean"], out[f"{s}mm"]["sd"], *out[f"{s}mm"]["sd_over_mean_pct"], *out["redo"][f"{s}mm"]["sd_over_mean_pct"], *out[f"{s}mm"]["levels_at_1_10_25_50_75_90_99pct"], out[f"{s}mm"]["still_standing_pct"][0]] for s in SIZES])
    write_csv(RES / "cut_off.csv", ["cut_at_level"] + [f"{n}_{s}mm" for s in SIZES for n in ("sd_over_mean_pct", "still_standing_pct")],
              [[c] + [out[f"{s}mm"]["cut_at"][str(c)][n] if n != "sd_over_mean_pct" else out[f"{s}mm"]["cut_at"][str(c)][n][0] for s in SIZES for n in ("sd_over_mean_pct", "still_standing_pct")] for c in CAPS]
              + [[FAR] + [v for s in SIZES for v in (out[f"{s}mm"]["carried_on_to_300"]["sd_over_mean_pct"][0], out[f"{s}mm"]["carried_on_to_300"]["still_standing_pct"][0])]])
    write_csv(RES / "rules.csv", ["rule"] + [f"{n}_{s}mm" for s in (3, 4) for n in ("mean_level", "sd_over_mean_pct", "still_standing_pct")],
              [[nm] + [v for s in (3, 4) for v in (rules[k][s]["mean"], rules[k][s]["sd_over_mean_pct"][0], rules[k][s]["still_standing_pct"][0])] for k, nm in RULES[:-1]])
    write_csv(DATA / "towers_by_fall_level.csv", ["fall_level_151_is_standing"] + [f"towers_{s}mm" for s in SIZES],
              [[n] + [int((lv[s] == n).sum()) for s in SIZES] for n in range(2, HIGH_LEVELS + 2)])

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True); bins = np.arange(0.5, 156, 5)
    for ax, s, c in ((axes[0], 3, BLUE), (axes[1], 4, ORANGE)):
        d = out[f"{s}mm"]; q = d["levels_at_1_10_25_50_75_90_99pct"]; h = np.histogram(lv[s][lv[s] <= 150], bins=bins)[0]
        ax.axvspan(q[1], q[5], color="#f1efe8", zorder=0); ax.bar(bins[:-1] + 2.5, h, width=4.4, color=LIGHT, edgecolor=c, lw=0.8, zorder=3)
        ax.axvline(d["mean"], color=INK, lw=1.2, zorder=4); top = h.max() * 1.3; ax.set_ylim(0, top)
        ax.text(d["mean"] + 1.5, top * 0.97, f"平均 {r1(d['mean'])}段", fontsize=9.5, va="top")
        ax.text(150, top * 0.72, f"真ん中の8割：{q[1]}〜{q[5]}段（色の付いた所）\n標準偏差÷平均：{r1(d['sd_over_mean_pct'][0])}%\n150段で立っている：{d['still_standing_towers']}本", ha="right", va="top", fontsize=9.5)
        ax.set_title(f"ずれ{s}mm", loc="left", fontsize=12); ax.set_ylabel("塔の数（5段ごと）")
    axes[1].set_xlabel("崩れた段"); axes[1].set_xlim(0, 151); fig.subplots_adjust(hspace=0.3)
    save(fig, "a3876_fall_levels.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.4)); caps = list(range(20, 151, 5))
    for s, c in ((3, BLUE), (4, ORANGE)):
        ax.plot(caps, [spread_band(lv[s], k)[0] for k in caps], color=c, lw=2.2, label=f"ずれ{s}mm")
        for k in (60, 150):
            v = out[f"{s}mm"]["cut_at"][str(k)]["sd_over_mean_pct"][0]; ax.plot(k, v, "o", color=c, ms=7, mec="white", clip_on=False, zorder=5)
            ax.annotate(f"{r1(v)}%", (k, v), xytext=(22 if (s == 3 and k == 60) else 0, 8 if s == 4 else -16), textcoords="offset points", ha="center", fontsize=9.5)
    ax.axvline(60, color=GRAY, ls=":", lw=1); ax.set_xlim(20, 156); ax.set_ylim(0, 60); ax.set_xlabel("積むのをやめて数えた段（立っている塔は、その次の段として数える）"); ax.set_ylabel("崩れる段の標準偏差÷平均（%）")
    ax.set_title("低い段でやめると、3mmの塔のほうが散らばらないように見える"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a3876_cut_off.png", SRC)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); x = np.arange(2, 151)
    for ax, s in zip(axes, (3, 4)):
        c = BLUE if s == 3 else ORANGE
        for key, nm, col, ls in (("base", "どの塔・どの段も同じ", c, "-"), ("upper", "上の段ほど大きくずれる", GRAY, "--"), ("hands", "手つきが塔で違う", INK, ":")):
            v = show[key, s]; ax.plot(x, [(v <= n).mean() * 100 for n in x], color=col, ls=ls, lw=2, label=f"{nm}（{r1(rules[key][s]['sd_over_mean_pct'][0])}%）")
        ax.set_title(f"ずれ{s}mm", fontsize=12); ax.set_xlabel("積んだ段"); ax.set_xlim(0, 150); ax.set_ylim(0, 102); ax.legend(frameon=False, loc="lower right", fontsize=9, title="（　）は標準偏差÷平均", title_fontsize=9)
    axes[0].set_ylabel("それまでに崩れた塔（%）"); fig.subplots_adjust(wspace=0.08)
    save(fig, "a3876_rules.png", SRC)
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
