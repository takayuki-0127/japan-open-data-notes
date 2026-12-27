"""3875 20段の塔が崩れるとき、上の重さの真ん中がいちばん大きく外へ出た境目が、下から3分の1の中にあるのは何%なのか？（積み木の塔のずれ）

共通の場（乱数の種3873）の、20段まで積む100,000本を使う。崩れた時の形で、境目ごとに見る。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の塔（乱数の種 3873）。1辺4cmの積み木、100,000本"
SIZES, SEAMS, LOW = (2.5, 3, 4, 5), 19, 6      # 20段の塔の境目は19か所。下から3分の1は1〜6か所目
GROUPS = ((2, 10), (11, 14), (15, 17), (18, 20))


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


def low_share(z, s, half=HALF):
    lv, wh = collapse(place_on_last(s * z), half=half); f = lv <= LEVELS
    return float((wh[f] <= LOW).mean() * 100), int(f.sum())


def at_fall(p, lv, wh):
    """崩れた塔を、崩れた段で切り直して余裕を出し直す。外へ出ていた境目の数と、そのうちいちばん下の境目。wh とも照らす"""
    n_out, lowest, same = np.zeros(len(p), int), np.zeros(len(p), int), True
    for m in range(2, LEVELS + 1):
        i = np.flatnonzero(lv == m)
        if len(i):
            r = room(p[i, :m]); n_out[i] = (r < 0).sum(1); lowest[i] = (r < 0).argmax(1) + 1
            same &= bool((r.argmin(1) + 1 == wh[i]).all())
    return n_out, lowest, same


def main():
    t0 = time.time(); out = {"field_check": checked_field(), "even_chance_pct": LOW / SEAMS * 100}
    z, zh = draws(); seams, keep = {}, {}
    for s in SIZES:
        p = place_on_last(s * z); lv, wh = collapse(p); f = lv <= LEVELS; q, a, b = p[f], lv[f], wh[f]
        n_out, lowest, same = at_fall(q, a, b); r = room(p); g = (r < 0).any(1); worst = r.argmin(1) + 1
        seams[s] = [int((b == i).sum()) for i in range(1, SEAMS + 1)]
        out[f"{s}mm"] = {
            "fallen_towers": int(f.sum()), "low_third": share_band(b <= LOW), "middle_7_13": share_band((b > LOW) & (b < 14)), "top_14_19": share_band(b >= 14),
            "lowest_seam": share_band(b == 1), "fallen_by_7": int((a <= 7).sum()), "seam_median": int(q_inv(b, 0.5)), "fall_level_median": int(q_inv(a, 0.5)),
            "third_of_height_at_fall": share_band(b <= (a - 1) / 3),
            "lowest_seam_that_is_out_low_third": share_band(lowest <= LOW), "one_seam_out": share_band(n_out == 1), "seams_out_mean": float(n_out.mean()),
            "just_slipped_off": share_band(b == a - 1), "recount_by_room_all_same": same,
            "finished_shape": {"towers_out": int(g.sum()), "low_third": share_band(worst[g] <= LOW)},
            "standing_tightest_low_third": share_band(worst[~f] <= LOW),
            "by_fall_level": {f"{lo}to{hi}": {"towers": int(((a >= lo) & (a <= hi)).sum()), "low_third": share_band(b[(a >= lo) & (a <= hi)] <= LOW)}
                              for lo, hi in GROUPS if ((a >= lo) & (a <= hi)).sum() >= 100},
            "7to14_and_15to20": [{"towers": int(k.sum()), "low_third": share_band(b[k] <= LOW)} for k in (a <= 14, a > 14)],
        }
        if s == 3:
            keep = {"p": q, "lv": a, "wh": b, "no": np.flatnonzero(f) + 1}
    redo = {s: [] for s in SIZES}
    for sd in REDO:
        a = draws(sd, high=False)[0]
        for s in SIZES:
            redo[s].append(low_share(a, s)[0])
    out["redo_low_third"] = {f"{s}mm": span(redo[s]) for s in SIZES}
    rules, count = {}, {}
    for key, _ in RULES[:-1]:                 # 積み終わった形だけで見る決まりは、段を数えられないので上の finished_shape に分けた
        a, _, half, _ = rule_draws(key, z, zh)
        rules[key], count[key] = {}, {}
        for s in (3, 4):
            rules[key][s], count[key][s] = low_share(a, s, half)
    out["rules_low_third"] = {k: {f"{s}mm": v for s, v in d.items()} for k, d in rules.items()}
    out["rules_fallen_towers"] = {k: {f"{s}mm": v for s, v in d.items()} for k, d in count.items()}

    # 図1の塔：崩れた塔のうち、下の3分の1が外へ出た最初の1本と、それより上が外へ出た最初の1本
    pick = [int(np.flatnonzero(keep["wh"] <= LOW)[0]), int(np.flatnonzero(keep["wh"] > LOW)[0])]
    out["picture"] = [{"tower_no": int(keep["no"][i]), "fall_level": int(keep["lv"][i]), "seam": int(keep["wh"][i])} for i in pick]
    (RES / "a3875_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "low_third_by_size.csv", ["shift_mm", "fallen_towers", "low_third_pct", "band_low", "band_high", "redo_min", "redo_max"],
              [[s, out[f"{s}mm"]["fallen_towers"], *out[f"{s}mm"]["low_third"], *out["redo_low_third"][f"{s}mm"]] for s in SIZES])
    write_csv(RES / "rules.csv", ["rule", "low_third_pct_3mm", "fallen_towers_3mm", "low_third_pct_4mm", "fallen_towers_4mm"],
              [[nm, rules[k][3], count[k][3], rules[k][4], count[k][4]] for k, nm in RULES[:-1]])
    write_csv(DATA / "fallen_by_seam.csv", ["seam_from_bottom"] + [f"{n}_{s}mm" for s in SIZES for n in ("fallen_towers", "share_pct")],
              [[i + 1] + [v for s in SIZES for v in (seams[s][i], seams[s][i] / sum(seams[s]) * 100)] for i in range(SEAMS)])

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 6.2), sharey=True)
    for ax, i, nm in zip(axes, pick, ("下の3分の1が外へ出た塔", "それより上が外へ出た塔")):
        m, k = int(keep["lv"][i]), int(keep["wh"][i]); q = keep["p"][i, :m]
        side = int(np.argmin([room(np.repeat(q[None, :, [d]], 2, 2)).min() for d in (0, 1)]))
        draw_tower(ax, q[:, side], mark=k); ax.set_xlim(-75, 75); ax.set_ylim(-5, 420)
        ax.set_title(nm, fontsize=11.5); ax.set_xlabel(f"{m}段目で崩れた\n外へ出たのは下から{k}か所目")
    axes[0].set_yticks([0, 100, 200, 300, 400]); axes[0].set_yticklabels(["机", "5段", "10段", "15段", "20段"])
    h = [plt.Line2D([], [], color=INK, lw=3, label="外へ出た境目の、重なり"), plt.Line2D([], [], marker="v", color=ORANGE, ls="", ms=8, label="それより上の重さの真ん中")]
    fig.legend(handles=h, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=10); fig.subplots_adjust(top=0.88)
    save(fig, "a3875_two_towers.png", SRC + "。ずれ3mmで20段までに崩れた塔から、\nそれぞれ最初の1本。外へ出た向き（横か奥行き）から見た形。長さの比はそのまま", y=0.02)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True); x = np.arange(1, SEAMS + 1)
    for ax, s in zip(axes, (3, 4, 5)):
        c = BLUE if s == 3 else ORANGE; ax.axvspan(0.4, 6.5, color="#f1efe8", zorder=0)
        ax.bar(x, [v / sum(seams[s]) * 100 for v in seams[s]], color=c if s != 5 else "white", edgecolor=c, width=0.75, zorder=3)
        ax.axhline(100 / SEAMS, color=INK, ls=":", lw=1, zorder=4)
        ax.text(19.4, 29.5, f"下の3分の1（色の付いた所）\n{r1(out[f'{s}mm']['low_third'][0])}%", ha="right", fontsize=10); ax.set_xlim(0.4, 19.6); ax.set_ylim(0, 36)
        ax.set_xticks([1, 6, 10, 14, 19]); ax.set_xlabel("境目（下から何か所目）"); ax.set_title(f"ずれ{s}mm（{sum(seams[s]):,}本）", fontsize=12)
    axes[0].set_ylabel("崩れた塔に占める割合（%）"); axes[2].text(19.4, 100 / SEAMS + 0.6, "どこも同じなら", ha="right", fontsize=9)
    save(fig, "a3875_by_seam.png", SRC + "のうち、20段までに崩れた塔")

    fig, ax = plt.subplots(figsize=(8, 4.6)); y = np.arange(len(RULES) - 1)[::-1]
    for s, c in ((3, BLUE), (4, ORANGE)):
        ax.plot([rules[k][s] for k, _ in RULES[:-1]], y, "o", color=c, ms=8, mec="white", label=f"ずれ{s}mm")
    ax.axvline(LOW / SEAMS * 100, color=INK, ls=":", lw=1); ax.text(LOW / SEAMS * 100 + 1, 7.35, "どこも同じ出やすさなら", fontsize=9)
    ax.axhline(6.5, color=GRAY, lw=0.8, ls=":"); ax.set_xlim(0, 100); ax.set_ylim(-0.6, 7.8); ax.set_yticks(y); ax.set_yticklabels([nm for _, nm in RULES[:-1]])
    ax.grid(axis="y", color="#e8e8e4", lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel("崩れた塔のうち、下から3分の1の境目が外へ出た割合（%）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("決まりを1つ変えたときの、下の3分の1の割合")
    save(fig, "a3875_rules.png", SRC)
    print("done", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
