"""3873 1段のずれが標準偏差2mm・3mm・4mmの塔を30段・40段まで積むと、途中で崩れるのは何%ずつなのか？（積み木の塔のずれ）

共通の場（乱数の種3873）の、150段まで積む20,000本を使う。同じ乱数で、ずれの大きさだけを変える。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の塔（乱数の種 3873）。1辺4cmの積み木、20,000本"
SIZES, STOPS = (2, 3, 4), (20, 30, 40, 50)
COL = {2: GREEN, 3: BLUE, 4: ORANGE}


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


def fallen(zh, half=HALF, finished=False, stops=STOPS):
    """ずれの大きさ×段ごとの、崩れたか［塔］"""
    o = {}
    for s in SIZES:
        p = place_on_last(s * zh[:, :max(stops) - 1])
        lv = None if finished else collapse(p, half=half)[0]
        for n in stops:
            o[s, n] = (room(p[:, :n], half=half) < 0).any(1) if finished else lv <= n
    return o


def main():
    t0 = time.time(); out = {"field_check": checked_field()}
    z, zh = draws()
    p = {s: place_on_last(s * zh[:, :59]) for s in SIZES}
    lv = {s: collapse(p[s])[0] for s in SIZES}
    base = {(s, n): lv[s] <= n for s in SIZES for n in STOPS}
    out["main"] = {f"{s}mm": {f"by{n}": share_band(base[s, n]) for n in STOPS} for s in SIZES}
    out["fallen_towers"] = {f"{s}mm": {f"by{n}": int(base[s, n].sum()) for n in STOPS} for s in SIZES}
    out["median_level_up_to_60"] = {f"{s}mm": median_band(lv[s]) for s in (3, 4)}
    out["by20_100000_towers"] = {f"{s}mm": share_band(collapse(place_on_last(s * z))[0] <= 20) for s in SIZES}
    out["step_30_to_40_pt"] = {f"{s}mm": gap_band(base[s, 40], base[s, 30]) for s in SIZES}
    out["size_steps_pt"] = {f"{a}to{b}mm_by{n}": gap_band(base[b, n], base[a, n]) for a, b in ((2, 3), (3, 4)) for n in (30, 40)}
    for n in (30, 40):
        out[f"times_4_over_2_by{n}"] = ratio_band(base[4, n], base[2, n])
    # 20,000本を作り直した5通り
    redo = []
    for sd in REDO:
        f = fallen(draws(sd)[1]); redo.append({k: float(v.mean() * 100) for k, v in f.items()})
    out["redo"] = {f"{s}mm": {f"by{n}": span([r[s, n] for r in redo]) for n in STOPS} for s in SIZES}
    out["redo_pooled_100000"] = {f"{s}mm": {f"by{n}": float(np.mean([r[s, n] for r in redo])) for n in STOPS} for s in SIZES}
    # 決まりを1つ変える
    rules = {}
    for key, _ in RULES:
        _, a, half, fin = rule_draws(key, z, zh)
        f = base if key == "base" else fallen(a, half, fin, (30, 40))
        rules[key] = {(s, n): float(f[s, n].mean() * 100) for s in SIZES for n in (30, 40)}
    out["rules"] = {k: {f"{s}mm_by{n}": v for (s, n), v in d.items()} for k, d in rules.items()}
    curve = {s: [float((lv[s] <= n).mean() * 100) for n in range(2, 61)] for s in SIZES}

    (RES / "a3873_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "fallen_share.csv", ["shift_mm", "up_to_level", "fallen_pct", "band_low", "band_high", "redo_min", "redo_max"],
              [[s, n, *out["main"][f"{s}mm"][f"by{n}"], *out["redo"][f"{s}mm"][f"by{n}"]] for s in SIZES for n in STOPS])
    write_csv(RES / "rules.csv", ["rule"] + [f"{s}mm_by{n}" for s in SIZES for n in (30, 40)],
              [[nm] + [rules[k][s, n] for s in SIZES for n in (30, 40)] for k, nm in RULES])
    write_csv(DATA / "fallen_by_level.csv", ["up_to_level"] + [f"fallen_pct_{s}mm" for s in SIZES],
              [[n] + [curve[s][n - 2] for s in SIZES] for n in range(2, 61)])

    # 図1：同じ乱数の1本目
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 7.2), sharey=True)
    for ax, s in zip(axes, SIZES):
        c = int(lv[s][0]); n = min(30, c); draw_tower(ax, p[s][0, :n, 0], COL[s]); ax.set_xlim(-60, 60); ax.set_ylim(-5, 620)
        ax.set_title(f"ずれ{s}mm", fontsize=12)
        ax.set_xlabel(f"{n}段目で崩れた所" if c <= 30 else "30段まで立っている")
    axes[0].set_yticks([k * 20 for k in (0, 10, 20, 30)]); axes[0].set_yticklabels(["机", "10段", "20段", "30段"])
    fig.suptitle("同じ乱数で、ずれの大きさだけを変えた1本目の塔（正面から）", y=0.97)
    save(fig, "a3873_first_tower.png", SRC + "の1本目。長さの比はそのまま（1段の高さ2cm）")

    # 図2：段ごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(2, 61)
    for s in SIZES:
        ax.plot(x, curve[s], color=COL[s], lw=2, label=f"ずれ{s}mm")
        for n in (30, 40):
            v = curve[s][n - 2]; ax.plot(n, v, "o", color=COL[s], ms=7, mec="white")
            ax.annotate(f"{r1(v)}%", (n, v), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=9)
    ax.set_xlim(0, 60); ax.set_ylim(0, 100); ax.set_xlabel("積んだ段"); ax.set_ylabel("それまでに崩れた塔（%）")
    ax.set_title("1mmの違いが、30段・40段では大きな差になる"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3873_by_level.png", SRC)

    # 図3：決まりを1つ変える
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True); y = np.arange(len(RULES))[::-1]
    for ax, n in zip(axes, (30, 40)):
        for s in SIZES:
            ax.plot([rules[k][s, n] for k, _ in RULES], y, "o", color=COL[s], ms=8, mec="white", label=f"ずれ{s}mm", clip_on=False, zorder=4)
        ax.axhline(7.5, color=GRAY, lw=0.8, ls=":"); ax.set_xlim(0, 100); ax.set_xlabel(f"{n}段までに崩れた塔（%）"); ax.set_title(f"{n}段まで")
        ax.grid(axis="y", color="#e8e8e4", lw=0.7); ax.set_axisbelow(True)
    axes[0].set_yticks(y); axes[0].set_yticklabels([nm for _, nm in RULES]); axes[1].tick_params(labelleft=False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.55, 1.0)); fig.subplots_adjust(top=0.84, wspace=0.1)
    save(fig, "a3873_rules.png", SRC)
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
