"""いちばん踏まれた所に柵を置いてもう3,000人が歩くと、柵の外の踏み跡と歩く長さはどう変わるか
使い方：python a3613_fence_busiest_spot.py（主な値と図）、python a3613_fence_busiest_spot.py check（作り直しと置き方を変えた確かめ。主な値のあとに流す）"""
import copy, csv, json, sys, time
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from common import *

NO = 3613
REMAKE = (360901, 360902, 360903, 360904, 360905)          # 作り直しの場の種（30通りずつ）
VARIANTS = {"別の6か所": dict(gates=GATES_B), "感じ方のぶれ5%": dict(feel=0.05), "草の歩きにくさ1.6倍": dict(hard=1.6), "16方向に動く": dict(ways=16)}
SOURCE = "作成者が置いた架空の芝生（乱数の種 3609）。記事3613"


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


def window(p, k):
    """通った回数の合計がいちばん多い k×k マス（草の中だけ。同じなら下の行、左の列が先）"""
    c = np.pad(p, ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2); t = c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]
    n = SIDE - k + 1; t[:, 0] = t[:, -1] = -1; t[:, :, 0] = t[:, :, -1] = -1; f = np.zeros(p.shape, bool)
    for i, v in enumerate(t.reshape(len(p), -1).argmax(1)):
        f[i, v // n:v // n + k, v % n:v % n + k] = True
    return f


def fences(runs, seed, sizes=(5,), **kw):
    """3,000人のあとに柵を置き、もう3,000人歩かせる。柵なしは同じ人・同じ感じ方"""
    g = generators(runs, seed); a = simulate(runs, gens=g, keep_at=(30, 100), **kw)
    n = simulate(runs, gens=copy.deepcopy(g), trod=a["trod"], **kw); o, per = {}, {}
    for k in sizes:
        f = window(a["passes"], k); s = simulate(runs, gens=copy.deepcopy(g), trod=a["trod"], fence=f, **kw)
        old = trail(a["trod"]); out = {ln: [cells(trail(v["trod"], ln) & ~f) for v in (a, s, n)] for ln in (.3, .5, .7)}
        c0, c1, cn = out[.5]; L, N = s["length"].mean((1, 2)), n["length"].mean((1, 2)); L3, N3 = (v["length"][:, -30:].mean((1, 2)) for v in (s, n))
        o[k] = {"trail_before_all": mean_band(cells(old)), "trail_before_outside": mean_band(c0), "trail_fence_outside": mean_band(c1), "trail_nofence_outside": mean_band(cn),
                "trail_change_pct_vs_before": change(c1, c0), "trail_change_pct_vs_nofence": change(c1, cn),
                "trail_change_pct_vs_nofence_line3": change(out[.3][1], out[.3][2]), "trail_change_pct_vs_nofence_line7": change(out[.7][1], out[.7][2]),
                "new_trail_cells_fence": mean_band(cells(trail(s["trod"]) & ~f & ~old)), "new_trail_cells_nofence": mean_band(cells(trail(n["trod"]) & ~f & ~old)),
                "runs_trail_more_than_nofence": int((c1 > cn).sum()), "length_fence": mean_band(L), "length_nofence": mean_band(N), "length_gap_m": mean_band(L - N),
                "length_change_pct": change(L, N), "length_change_pct_last300": change(L3, N3), "runs_longer": int((L > N).sum()),
                "grass_cells_per_person": [s["grass"].mean(), n["grass"].mean()], "share_of_passes_in_window": mean_band((a["passes"] * f).sum((1, 2)) / a["grass"].sum((1, 2)))}
        per[k] = (c0, c1, cn, L, N, f, s)
    return o, per, a, n


def main():
    o, per, a, n = fences(RUNS, FIELD_SEED, (3, 5, 7)); fc = checked(a)
    write_json("a3613_main.json", {"field_check": fc, "runs": RUNS, "by_size": o}); print(fc["all_equal"], json.dumps(r4(o[5]), ensure_ascii=False))
    write_csv(RES / "by_size.csv", ["fence_side_m", "trail_nofence", "trail_fence", "trail_change_pct", "trail_low", "trail_high", "length_change_pct", "length_low", "length_high", "runs_longer"],
              [[k, v["trail_nofence_outside"][0], v["trail_fence_outside"][0], *v["trail_change_pct_vs_nofence"], *v["length_change_pct"], v["runs_longer"]] for k, v in o.items()])
    c0, c1, cn, L, N, f, s = per[5]
    write_csv(DATA / "by_lawn.csv", ["lawn", "trail_before_outside", "trail_fence_outside", "trail_nofence_outside", "length_fence_m", "length_nofence_m"], [[i, *v] for i, v in enumerate(zip(c0, c1, cn, L, N))])
    # 図1：1つ目の芝生の、柵を置く前とあと
    m0, m1 = trail(a["trod"])[0], trail(s["trod"])[0]; fig, ax = plt.subplots(figsize=(7.6, 6)); lawn(ax)
    paint(ax, m0 & ~m1, color=BLUE, lw=0); paint(ax, m1 & ~m0, color=ORANGE, lw=0); paint(ax, m0 & m1, color=INK, lw=0)
    y, x = np.argwhere(f[0])[0]; ax.add_patch(Rectangle((x - .5, y - .5), 5, 5, fill=False, ec=INK, lw=2.2, hatch="//", zorder=4))
    ax.legend(handles=[Patch(color=BLUE, label="柵を置く前だけ"), Patch(color=ORANGE, label="柵のあとだけ"), Patch(color=INK, label="両方"), Patch(fc="white", ec=INK, hatch="//", label="5m角の柵"), Patch(color=GRAY, alpha=.45, label="ふちの舗装路")], loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
    ax.set_title("5m角の柵を置く前とあとの踏み跡（1つ目の芝生）"); save(fig, "a3613_map.png", SOURCE)
    # 図2：柵の外の踏み跡
    fig, ax = plt.subplots(figsize=(7.4, 4.4)); xs = np.arange(3)
    for d, key, col, lab in ((-.19, "trail_nofence_outside", BLUE, "柵なし"), (.19, "trail_fence_outside", ORANGE, "柵あり")):
        v = np.array([o[k][key] for k in (3, 5, 7)]); ax.bar(xs + d, v[:, 0], .36, color=col, label=lab); ax.errorbar(xs + d, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1)
        for q, w in zip(xs + d, v):
            ax.text(q, w[2] + 1.2, f"{round_half_up(w[0], 1)}", ha="center", fontsize=10)
    ax.set_xticks(xs, ["3m角", "5m角", "7m角"]); ax.set_xlabel("柵の大きさ"); ax.set_ylabel("柵の外の踏み跡（マス）"); ax.set_ylim(0, 92); ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("もう3,000人が歩いたあとの、柵の外の踏み跡（60通りの平均と幅）"); save(fig, "a3613_trail_by_size.png", SOURCE)


def check():
    big = json.loads((RES / "a3613_main.json").read_text(encoding="utf-8"))["by_size"]["5"]; o = {"remake": {}, "variant": {}}; pool = []
    for sd in REMAKE:
        q, per, _, _ = fences(30, sd); o["remake"][sd] = q[5]; pool.append(per[5]); print(sd, r4(q[5]["length_change_pct"]), flush=True)
    c1, cn, L, N = (np.concatenate([p[j] for p in pool]) for j in (1, 2, 3, 4)); c0 = np.concatenate([p[0] for p in pool])
    o["remake_pooled_150"] = {"trail_change_pct_vs_before": change(c1, c0), "trail_change_pct_vs_nofence": change(c1, cn), "length_change_pct": change(L, N), "length_gap_m": mean_band(L - N), "runs_longer": int((L > N).sum())}
    for name, kw in VARIANTS.items():
        q, _, _, _ = fences(20, FIELD_SEED, **kw); o["variant"][name] = q[5]; print(name, r4(q[5]["length_change_pct"]), flush=True)
    o["variant_remake"] = {}
    for name in ("感じ方のぶれ5%", "16方向に動く"):
        q, _, _, _ = fences(30, REMAKE[0], **VARIANTS[name]); o["variant_remake"][name + "・別の種"] = q[5]; print(name, "別の種", r4(q[5]["length_change_pct"]), flush=True)
    rows = [("共通の場（60通り）", big), *((f"作り直し{i + 1}（30通り）", v) for i, v in enumerate(o["remake"].values())), ("作り直し5つを合わせる（150通り）", o["remake_pooled_150"]), *((f"{k}（20通り）", v) for k, v in o["variant"].items()), *((f"{k}（30通り）", v) for k, v in o["variant_remake"].items())]
    ok = lambda v: "短い" if v[2] < 0 else "長い" if v[1] > 0 else "違うとは言えない"
    o["judge_length"] = {k: ok(v["length_change_pct"]) for k, v in rows}
    write_json("a3613_check.json", o)
    write_csv(RES / "robust.csv", ["case", "trail_change_pct_vs_before", "before_low", "before_high", "trail_change_pct_vs_nofence", "nofence_low", "nofence_high", "length_change_pct", "length_low", "length_high", "judge_length"], [[k, *v["trail_change_pct_vs_before"], *v["trail_change_pct_vs_nofence"], *v["length_change_pct"], ok(v["length_change_pct"])] for k, v in rows])
    fig, ax = plt.subplots(figsize=(8.4, 5)); ys = -np.arange(len(rows))
    for y, (k, v) in zip(ys, rows):
        m, lo, hi = v["length_change_pct"]; c = ORANGE if y == 0 else GRAY
        ax.plot([lo, hi], [y, y], color=INK, lw=1.3); ax.plot(m, y, "o", color=c, ms=9 if y == 0 else 7, zorder=3)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(ys, [k for k, _ in rows]); ax.set_xlabel("1人の歩く長さの、柵なしとの差（%）。右ほど長い")
    for lab, (_, v) in zip(ax.get_yticklabels(), rows):
        if v["length_change_pct"][0] > 0:
            lab.set_color(BROWN)
    ax.set_title("5m角の柵を置いたあとの、1人の歩く長さの差と幅（茶色は、平均が延びる例）"); save(fig, "a3613_length_gap.png", SOURCE + "。作り直しは別の種 360901〜360905", y=-.03)


if __name__ == "__main__":
    t = time.process_time(); {"main": main, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
    print("CPU", round(time.process_time() - t, 1), "秒")
