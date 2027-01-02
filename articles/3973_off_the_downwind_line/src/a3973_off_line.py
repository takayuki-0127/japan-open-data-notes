"""3973 風下の真ん中からそれた所に立つと、香る時間が何%になるか"""
import csv, json, math
from common import *

NO = 3973
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {NO}）"
ANGLES = (0, 10, 20, 30, 40, 50, 60, 90)
MAIN = (0, 20, 40, 60)
r2 = lambda v: round_half_up(v, 2)
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def ring(d):
    """木から d m の輪の上の立つ所（真ん中から y の正の側へ回る）"""
    return [(d * np.cos(np.deg2rad(q)), d * np.sin(np.deg2rad(q))) for q in ANGLES]


def share(c, line=LINE):
    """角度ごとの、香る時間の%と幅（通りごとの割合から）"""
    return {str(q): [r4(v) for v in spread_of(100 * (c[:, :, k] > line).mean(1))] for k, q in enumerate(ANGLES)}


def aimed(q, turn):
    """式：風が、q 度の所の左右20度へ吹いている時間の%（左右対称の山の形）"""
    f = lambda x: 0.5 * (1 + math.erf(x / turn / math.sqrt(2)))
    return 100 * (f(q + 20) - f(q - 20))


def main():
    got = rounded(field_check()); P = ring(10)
    air = make_air(NO); c = smell(air, P); res = {"もと": share(c)}
    again, pool = [], []
    for i in range(1, 6):
        k = smell(make_air(NO * 100 + i), P) > LINE; h = 100 * k.mean(1); pool.append(h); again.append([float(v) for v in h.mean(0)])
    pool = np.concatenate(pool); again = np.array(again)
    remake = {str(q): {"low": r4(again[:, k].min()), "high": r4(again[:, k].max()), "mean_1000": [r4(v) for v in spread_of(pool[:, k])]} for k, q in enumerate(ANGLES)}
    res["香ると書く線0.01（花の量2倍と同じ）"] = share(c, .01); res["線0.04（花の量半分と同じ）"] = share(c, .04)
    for name, kw in (("向きのゆれ10度", {"turn": 10.}), ("向きのゆれ35度", {"turn": 35.}), ("横流れなし", {"side": 0.}), ("1mごとの広がり0.16m", {"spread": .16})):
        res[name] = share(smell(air, P, **kw))
    for name, dr in (("風の変わる速さ10秒", {"change": 10.}), ("風の変わる速さ60秒", {"change": 60.}), ("刻み0.5秒", {"dt": .5}), ("刻み0.25秒", {"dt": .25})):
        res[name] = share(smell(make_air(NO, **dr), P))
    sweep = {str(t): share(smell(air, P, turn=float(t))) for t in (15, 25, 30)}
    sweep |= {"10": res["向きのゆれ10度"], "20": res["もと"], "35": res["向きのゆれ35度"]}
    sweep = {k: sweep[k] for k in ("10", "15", "20", "25", "30", "35")}
    far = {f"{d}m・ゆれ{t}度": share(smell(air, ring(d), turn=float(t))) for d in (5, 20) for t in (20, 35)}
    formula = {str(t): {str(q): r4(aimed(q, t)) for q in ANGLES} for t in (10, 20, 35)}
    h = c > LINE; deg, _ = wind_now(air)
    toward = {str(q): {"seconds": int(h[:, :, k].sum()), "wind_within_20_of_place_pct": r4(100 * (np.abs(deg - q) < 20)[h[:, :, k]].mean()), "runs_with_scent": int(h[:, :, k].any(1).sum())} for k, q in enumerate(ANGLES) if h[:, :, k].any()}
    right = share(smell(air, [(x, -y) for x, y in P]))              # 反対側（右）へ回った所
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "runs": RUNS, "minutes": MINUTES,
               "time_pct_10m": res, "remake": remake, "turn_sweep_10m": sweep, "other_distances": far, "formula_wind_within_20": formula,
               "scent_seconds_10m": toward, "right_side_10m": right}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    head = ["置き方", *(f"{q}度の香る時間%" for q in ANGLES), *(f"{q}度の幅±" for q in ANGLES)]
    write_csv(RES / "by_setting.csv", head, [[n, *(o[str(q)][0] for q in ANGLES), *(o[str(q)][1] for q in ANGLES)] for n, o in [*res.items(), *far.items()]])
    write_csv(DATA / "time_by_angle_and_turn.csv", ["向きのゆれ（度）", *(f"{q}度の香る時間%" for q in ANGLES)], [[t, *(o[str(q)][0] for q in ANGLES)] for t, o in sweep.items()])

    # 図1：原を上から見た絵
    far_from = np.abs(h[:, :, [0, 2, 4]].mean(1) - h[:, :, [0, 2, 4]].mean((0, 1))).sum(1); run = int(np.argmin(far_from))
    late = np.arange(h.shape[1]) >= 120
    s0 = int(np.flatnonzero((np.abs(deg[run]) < 3) & h[run, :, 0] & ~h[run, :, 4] & late)[0]); s1 = int(np.flatnonzero((np.abs(deg[run] - 40) < 5) & h[run, :, 4] & ~h[run, :, 0] & late)[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, s, t in ((axes[0], s0, "風が真ん中へ向いた秒"), (axes[1], s1, "風が40度の所へそれた秒")):
        x, y, z = puffs_at(air, run, s + 1)
        for a, b, g in zip(x, y, z): ax.add_patch(plt.Circle((a, b), g, color=LIGHT, alpha=.45, lw=0))
        ax.plot(0, 0, "^", color=GREEN, ms=12); ax.text(0, -2.2, "花の木", ha="center", fontsize=9)
        ang = np.deg2rad(deg[run, s]); ax.annotate("", (-5 + 5 * np.cos(ang), 11 + 5 * np.sin(ang)), (-5, 11), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8)); ax.text(-5, 8.6, "この秒の風", fontsize=9)
        ax.add_patch(plt.matplotlib.patches.Arc((0, 0), 20, 20, theta1=0, theta2=90, color=GRAY, ls=":", lw=1))
        for q in MAIN + (90,):
            k = ANGLES.index(q); on = h[run, s, k]; px, py = P[k]
            ax.plot(px, py, "o", ms=8, mfc=INK if on else "white", mec=INK); ax.annotate(f"{q}度" if q else "真ん中", (px, py), xytext=(6, 5), textcoords="offset points", fontsize=9)
        ax.set_xlim(-6.5, 25); ax.set_ylim(-13, 16); ax.set_aspect("equal"); ax.set_title(t, fontsize=12); ax.set_xlabel("風下へ（m）")
    axes[0].set_ylabel("横へ（m）"); fig.suptitle("同じ通りの2つの秒（黒い点＝香る所、白い点＝香らない所）", y=1.0)
    save(fig, f"a{NO}_two_moments.png", SRC + f"。真ん中・20度・40度の香る時間が平均に近い{run + 1}通り目の、{s0 + 1}秒目と{s1 + 1}秒目。丸の半径はかたまりの大きさ")

    # 図2：角度ごと、風の向きのゆれ3通り
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for t, col, ls, w in ((10, GRAY, "-", 1.8), (35, GRAY, "--", 1.8), (20, BLUE, "-", 2.6)):
        ax.plot(ANGLES, [sweep[str(t)][str(q)][0] for q in ANGLES], color=col, ls=ls, lw=w, marker="o", ms=5, label=f"向きのゆれ{t}度" + ("（主な場）" if t == 20 else ""))
    for q, tx, ty in ((0, 2, 80), (20, 22, 59), (40, 47, 38), (60, 66, 21)):
        v = res["もと"][str(q)][0]; ax.annotate(f"約{round_half_up(v, 0 if q < 60 else 1):g}%", (q, v), xytext=(tx, ty), fontsize=10, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=.7) if q >= 40 else None)
    ax.set_xticks(ANGLES); ax.set_ylim(-6, 102); ax.set_xlabel("風下の真ん中からそれた角度（度）"); ax.set_ylabel("香る時間（20分のうちの%）"); ax.legend(frameon=False)
    ax.set_title("風の向きがゆれるほど、真ん中は減り、40度・60度は増える"); save(fig, f"a{NO}_by_angle.png", SRC + "。木から10m、200通りの平均", y=-0.04)

    # 図3：向きのゆれを動かす
    fig, ax = plt.subplots(figsize=(8, 4.8)); T = [int(t) for t in sweep]
    for q, mk in zip(MAIN, ("o", "s", "^", "D")):
        v = [sweep[str(t)][str(q)][0] for t in T]; ax.plot(T, v, color=GRAY, lw=1.8, marker=mk, ms=5); ax.plot(20, sweep["20"][str(q)][0], mk, color=BLUE, ms=9, zorder=3)
        ax.text(35.6, v[-1], "真ん中" if q == 0 else f"{q}度", va="center", fontsize=10)
    ax.set_xlim(9, 39); ax.set_ylim(-3, 100); ax.set_xticks(T); ax.set_xlabel("風の向きのゆれ（度）。青い印は主な場の20度"); ax.set_ylabel("香る時間（20分のうちの%）")
    ax.set_title("向きのゆれが大きいほど、真ん中と20度は減り、40度と60度は増える"); save(fig, f"a{NO}_by_turn.png", SRC + "。木から10m、200通りの平均", y=-0.04)
    print(got == FIELD_EXPECTED)
    for k, v in json.load(open(RES / f"a{NO}_main.json")).items():
        if k != "field_check": print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
