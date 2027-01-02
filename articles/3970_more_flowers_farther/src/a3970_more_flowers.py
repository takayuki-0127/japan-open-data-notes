"""3970 香る時間が全体の1割に減る所は、花の量を2倍・4倍にすると、何mずつ遠くなるのか？

共通の場の決まりで、風下の真ん中の10〜90mに2.5mおきに立ち、香る時間が初めて1割（3割・5割）を下回る所を出す。
遠い所まで追うので、かたまりを追う秒数は240秒。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO, RUNS_HERE = 3970, 100
SRC = "出典：作成者が置いた架空の場（乱数の種 3970）。記事3970"
REDO = [NO * 100 + j for j in range(1, 6)]
D = np.arange(10, 90.1, 2.5); P = downwind(D); AMOUNTS, ATS = (1, 2, 4), (10, 30, 50)
CHANGES = [("向きのゆれ10度", {}, {"turn": 10.}), ("向きのゆれ35度", {}, {"turn": 35.}), ("横流れなし", {}, {"side": 0.}), ("横流れ秒速0.3m", {}, {"side": .3}),
           ("広がり0.08m", {}, {"spread": .08}), ("広がり0.16m", {}, {"spread": .16}), ("風の変わる速さ60秒", {"change": 60.}, {}),
           ("放す間0.5秒", {"dt": .5, "every": .5}, {}), ("動かす刻み0.5秒", {"dt": .5}, {}), ("追う秒数360秒", {"life": 360}, {})]
PAIRS = [("かたまりの広がり", "広がり0.08m", "広がり0.16m"), ("かたまりの横流れ", "横流れなし", "横流れ秒速0.3m"), ("風の向きのゆれ", "向きのゆれ10度", "向きのゆれ35度")]
ENDS = {"かたまりの広がり": ("0.08m", "0.16m"), "かたまりの横流れ": ("なし", "0.3m"), "風の向きのゆれ": ("10度", "35度")}
r4 = lambda v: round_half_up(v, 4)


def av(x):
    """通りごとの割合（0〜1）→ 平均% と ±1.96×標準誤差"""
    m, e = spread_of(100 * np.asarray(x, float))
    return {"mean": r4(m), "pm": r4(e)}


def wcsv(path, head, body):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        q = csv.writer(fp, lineterminator="\n"); q.writerow(head); q.writerows(body)
    with open(path, encoding="utf-8", newline="") as fp:
        assert {len(r) for r in csv.reader(fp)} == {len(head)}, path


def by_hand(air, run, points, speed=SPEED, side=SIDE):
    """別の作り（照らし合わせ用）：かたまりを1つずつ持ち、1刻みずつ動かして、立つ所の濃さを足す"""
    dt, gap = air["dt"], int(round(air["every"] / air["dt"])); deg, v = wind(air, speed); out = []
    x = y = way = age = own = np.zeros(0); first = int(round(air["life"] / dt))
    for i in range(v.shape[1]):
        if i % gap == 0:
            x, y, way, age = (np.append(q, 0.0) for q in (x, y, way, age)); own = np.append(own, side * air["side"][0][run, i // gap])
        a = np.deg2rad(deg[run, i]); s = v[run, i]
        x = x + s * np.cos(a) * dt; y = y + (s * np.sin(a) + own) * dt; way = way + s * dt; age = age + dt
        keep = age <= air["life"] + 1e-9; x, y, way, age, own = (q[keep] for q in (x, y, way, age, own))
        if i >= first:
            z = START + SPREAD * way
            out.append([float(np.sum(2 * air["every"] / ((2 * np.pi) ** 1.5 * z ** 3) * np.exp(-((x - p) ** 2 + (y - q) ** 2) / (2 * z * z)))) for p, q in points])
    return np.array(out)


def cross(share, at):
    """割合が初めて at を下回る所を、となりの2か所をまっすぐ結んで出す（m）"""
    k = np.flatnonzero(share < at)
    if not len(k) or k[0] == 0: return float("nan")
    k = k[0]; return float(D[k - 1] + (share[k - 1] - at) / (share[k - 1] - share[k]) * (D[k] - D[k - 1]))


def shares(air, **kw):
    """通り×花の量×距離の香る時間（0〜1）。花の量2倍・4倍は、線を2・4で割って数える（同じ計算）"""
    c = smell(air, P, **kw); return np.stack([(c > LINE / m).mean(1) for m in AMOUNTS], axis=1)


def places(each):
    """測る割合ごとに、花の量1・2・4倍の所と、延びた長さ"""
    m = each.mean(0); o = {}
    for at in ATS:
        x = [cross(m[j], at / 100) for j in range(3)]
        o[str(at)] = {"place": [r4(z) for z in x], "more_2x": r4(x[1] - x[0]), "more_4x_from_2x": r4(x[2] - x[1]), "more_4x_total": r4(x[2] - x[0]), "times_2x": r4(x[1] / x[0]), "times_4x": r4(x[2] / x[0])}
    return o


def main():
    t0 = time.time()
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    air = make_air(NO, RUNS_HERE, life=240); each = shares(air); mean = each.mean(0); main_ = places(each); out["main"] = main_
    c2 = smell(air, [(20., 0.)]); out["check_by_hand_max_diff"] = float(np.abs(by_hand(air, 0, [(20., 0.)]) - c2[0]).max())
    out["check_amount_2x_is_half_line"] = bool(((smell(air, [(20., 0.)], amount=2.) > LINE).mean(1)[:, 0] == each[:, 1, list(D).index(20.)]).all())
    # 通りを引き直した幅（2,000回、2.5%点〜97.5%点）
    rng = np.random.default_rng([NO, 1]); B = []
    for _ in range(2000):
        m = each[rng.integers(0, RUNS_HERE, RUNS_HERE)].mean(0); B.append([[cross(m[j], at / 100) for j in range(3)] for at in ATS])
    B = np.array(B); w = lambda z: [r4(np.quantile(z, .025, method="inverted_cdf")), r4(np.quantile(z, .975, method="inverted_cdf"))]
    out["redraw_range"] = {str(at): {"place": [w(B[:, i, j]) for j in range(3)], "more_2x": w(B[:, i, 1] - B[:, i, 0]), "more_4x_from_2x": w(B[:, i, 2] - B[:, i, 1])} for i, at in enumerate(ATS)}
    out["straight_formula"] = {"place": [r4(straight_reach(m)) for m in AMOUNTS], "more_2x": r4(straight_reach(2) - straight_reach(1)), "more_4x_from_2x": r4(straight_reach(4) - straight_reach(2))}
    k0 = START / SPREAD                                                 # 見込みの目安：（距離＋1.25m）が2の平方根倍
    out["guide_from_first"] = {str(at): [r4((main_[str(at)]["place"][0] + k0) * np.sqrt(m) - k0) for m in (2, 4)] for at in ATS}
    print("main", round(time.time() - t0, 1), flush=True)

    R = [places(shares(make_air(s, RUNS_HERE, life=240))) for s in REDO]; out["remake5"] = {}
    for at in map(str, ATS):
        z = np.array([r[at]["place"] + [r[at]["more_2x"], r[at]["more_4x_from_2x"]] for r in R])
        out["remake5"][at] = {k: {"min": r4(z[:, j].min()), "max": r4(z[:, j].max()), "mean": r4(z[:, j].mean())} for j, k in enumerate(("place_1x", "place_2x", "place_4x", "more_2x", "more_4x_from_2x"))}
    print("remake", round(time.time() - t0, 1), flush=True)

    S = [{"setting": "もと", **{"at": main_}}]; curves = {"もと": mean}
    for name, draw, kw in CHANGES:
        e = shares(make_air(NO, RUNS_HERE, **{"life": 240, **draw}) if draw else air, **kw); curves[name] = e.mean(0); S.append({"setting": name, "at": places(e)})
        print(name, round(time.time() - t0, 1), flush=True)
    out["settings"] = S
    # 初めて下回ったあと、また上回る所があるか（割合を結んで出してよいかの確かめ）
    out["comes_back_over"] = [f"{n}・{AMOUNTS[j]}倍・{at}%" for n, m in curves.items() for j in range(3) for at in ATS if (np.flatnonzero(m[j] < at / 100)[0:1].size and (m[j][np.flatnonzero(m[j] < at / 100)[0]:] >= at / 100).any())]
    at_of = {r["setting"]: r["at"] for r in S}; out["swing_by_rule"] = []
    for rule, a, b in PAIRS:
        row = {"rule": rule}
        for at in map(str, ATS): z = [at_of[n][at]["place"][0] for n in (a, "もと", b)]; row[at] = {"places": z, "swing_m": r4(max(z) - min(z))}   # もとの値も入れた、いちばん近い所と遠い所の差
        out["swing_by_rule"].append(row)
    tt = [t for r in S for at in map(str, ATS) for t in (r["at"][at]["times_2x"],)]; out["times_2x_range_all_settings"] = [min(tt), max(tt)]
    (RES / "a3970_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    H = ["setting"] + [f"at{at}pct_{k}" for at in ATS for k in ("place_1x_m", "place_2x_m", "place_4x_m", "more_2x_m", "more_4x_from_2x_m")]
    wcsv(RES / "settings.csv", H, [[r["setting"]] + [z for at in map(str, ATS) for z in r["at"][at]["place"] + [r["at"][at]["more_2x"], r["at"][at]["more_4x_from_2x"]]] for r in S])
    wcsv(RES / "swing_by_rule.csv", ["rule"] + [f"at{at}pct_swing_m" for at in ATS], [[r["rule"]] + [r[str(at)]["swing_m"] for at in ATS] for r in out["swing_by_rule"]])
    wcsv(DATA / "time_by_distance.csv", ["distance_m", "flowers_1x_pct", "flowers_2x_pct", "flowers_4x_pct"], [[d] + [r4(100 * mean[j, i]) for j in range(3)] for i, d in enumerate(D)])

    # ---- 図1：距離と香る時間、1割の所 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); m10 = main_["10"]
    for j, (col, ls, nm) in enumerate(((BLUE, "-", "もとの花の量"), (ORANGE, "-", "花2倍"), (ORANGE, "--", "花4倍"))):
        ax.plot(D, 100 * mean[j], ls=ls, color=col, lw=2, label=nm); x = m10["place"][j]
        ax.plot(x, 10, "o", color=col, zorder=4); ax.text(x + .8, 12.5, f"約{round_half_up(x, 0):.0f}m", fontsize=10.5)
    ax.axhline(10, color=INK, lw=1, ls=":"); ax.text(89.5, 11.5, "1割の線", ha="right", fontsize=9.5); ax.set_xlim(8, 90); ax.set_ylim(0, 100); ax.set_xlabel("風下の真ん中へ、木からの距離（m）"); ax.set_ylabel("香る時間（%）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("花の量を2倍にしても、香る時間が1割の所は2倍まで遠くならない"); save(fig, "a3970_by_distance.png", SRC + "。100通りの平均")

    # ---- 図2：測る割合で、効く決まりが入れかわる ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, sharex=True); lab = [r["rule"] for r in out["swing_by_rule"]]; yy = np.arange(len(lab))[::-1]
    for ax, at, nm in zip(axs, ("10", "50"), ("香る時間が1割の所", "香る時間が5割の所")):
        base = main_[at]["place"][0]; ax.axvline(base, color=BLUE, lw=1.5, ls="--"); ax.text(base, len(lab) - .42, f"もと 約{round_half_up(base, 0):.0f}m", color=BLUE, ha="center", fontsize=10)
        for y, r in zip(yy, out["swing_by_rule"]):
            a, _, b = r[at]["places"]; lo, hi = min(r[at]["places"]), max(r[at]["places"]); ax.plot([lo, hi], [y, y], color=GRAY, lw=9, solid_capstyle="butt")
            for x, e in ((a, ENDS[r["rule"]][0]), (b, ENDS[r["rule"]][1])):
                ax.plot(x, y, "o", color=INK, ms=4, zorder=4); ax.text(x, y - .3, f"{e}\n{x:.1f}m", ha="right" if x == min(a, b) else "left", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4), zorder=3)
            ax.text(41.5, y + .02, f"{r[at]['swing_m']:.1f}m動く", ha="right", va="center", fontsize=10.5)
        ax.set_title(nm, pad=22); ax.set_xlim(4, 42); ax.set_ylim(-.7, len(lab) - .5); ax.set_xlabel("その所までの距離（m）")
    axs[0].set_yticks(yy); axs[0].set_yticklabels(lab); fig.suptitle("何割の所を測るかで、いちばん効く決まりが入れかわる", y=1.02); fig.tight_layout()
    save(fig, "a3970_which_rule.png", SRC + "。花の量はもとのまま。点は決まりを変えた値、棒はもとの値も入れた幅")

    # ---- 図3：式と数えた値 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); q = np.arange(3); F = out["straight_formula"]["place"]; N = at_of["横流れなし"]["10"]["place"]; W = .26
    bars = ((-W, F, "white", "式：まっすぐで一定の風"), (0, N, GRAY, "数えた値：横流れなし"), (W, m10["place"], None, "数えた値：もと（花2倍・4倍は橙）"))
    for dx, v, col, nm in bars:
        ax.bar(q + dx, v, W * .92, color=col or [BLUE, ORANGE, ORANGE], edgecolor=INK if col == "white" else "none", ls=":" if col == "white" else "-", label=nm)
        for i, y in enumerate(v): ax.text(i + dx, y + 1, f"{y:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(q); ax.set_xticklabels(["もとの花の量", "花2倍", "花4倍"]); ax.set_ylim(0, 78); ax.set_ylabel("香る時間が1割の所（m）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("1割の所は、横流れをなくすとまっすぐの風の式とほぼ並ぶ"); save(fig, "a3970_formula.png", SRC + "。100通り。式は、ならした濃さが線と同じになる所")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
