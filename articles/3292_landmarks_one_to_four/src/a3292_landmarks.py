"""3292 集まる目印を決めずに会場の目印を1か所から4か所に増やすと、2人が目印を回って会うまでの平均の歩数は何倍になるのか？（はぐれた相手探し）

共通の場（場の種3285）。2人とも、いちばん近い目印へ行き、20歩待って会えなければ、残りの目印から同じ割合で選んだ1つへ行く。
1か所のときと、行き先に乱数の入らない置き方は、始めのマスの組を全部並べて出す。3か所・4か所は20,000組を歩かせて数える。
"""
import json
import numpy as np
from common import (make_hall, make_starts, tracks_spot, all_pairs, mean_steps, mean_band, ratio_band, q_inv, round_half_up, rounded,
                    field_check, FIELD_EXPECTED, FIELD_SEED, SPOTS, PAIRS, RES, DATA, save, plt, GREEN, LIGHT, INK)

SRC = "出典：作成者が置いた架空の場（記事3292。乱数の種 3285 と 3292）"
H = make_hall()
STAY = 20
SPOTS20 = ((4, 4), (15, 15), (15, 4), (4, 15))
CORNERS = ((0, 0), (9, 9), (9, 0), (0, 9))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def spots(seed, m, stay=STAY, order="random", first="near", hall=H, pts=SPOTS, sight=0, starts=None, cap=20000):
    """目印を回る2人の、会うまでの歩数（cap 歩までに会わなければ−1）。近い目印（同じ近さなら番号の小さい方）から始め、stay 歩待って次へ。
    1か所なら待ち続ける。order：random＝残りから同じ割合で選ぶ、ring＝番号順。first：near＝近い目印、random＝でたらめ、one＝1番の目印"""
    sd = hall["side"]; a, b = starts if starts is not None else make_starts(seed, PAIRS, sd)[:2]
    g = np.random.default_rng([3292 if seed == FIELD_SEED else seed, 3, m]); P = np.array(pts[:m])
    X, Y = np.stack([a % sd, b % sd], 1), np.stack([a // sd, b // sd], 1)
    k = (np.abs(X[..., None] - P[:, 0]) + np.abs(Y[..., None] - P[:, 1])).argmin(2)
    if first == "random":
        k = (g.random(k.shape) * m).astype(int)
    if first == "one":
        k = k * 0
    c = np.zeros_like(k); out = np.full(len(a), -1); go = np.arange(len(a)); t = 0
    near = np.abs(X[:, 0] - X[:, 1]) + np.abs(Y[:, 0] - Y[:, 1]) <= sight       # 始めから見えている組は0歩
    out[near] = 0; q = ~near; go, X, Y, k, c = go[q], X[q], Y[q], k[q], c[q]
    while len(go) and t < cap:
        ox, oy = X, Y; here = (X == P[k, 0]) & (Y == P[k, 1]); leave = here & (c >= stay) & (m > 1)
        nx = (k + 1 + (g.random(k.shape) * (m - 1)).astype(int)) % m if order == "random" else (k + 1) % m
        c = np.where(here & ~leave, c + 1, 0); k = np.where(leave, nx, k); gx, gy = P[k, 0], P[k, 1]
        mx = np.sign(gx - X); my = np.where(mx == 0, np.sign(gy - Y), 0); X, Y = X + mx, Y + my; t += 1
        hit = np.abs(X[:, 0] - X[:, 1]) + np.abs(Y[:, 0] - Y[:, 1]) <= sight
        hit |= (X[:, 0] == ox[:, 1]) & (Y[:, 0] == oy[:, 1]) & (X[:, 1] == ox[:, 0]) & (Y[:, 1] == oy[:, 0])
        out[go[hit]] = t; q = ~hit; go, X, Y, k, c = go[q], X[q], Y[q], k[q], c[q]
    return out


def every(hall=H):
    """別々のマスの、全部の始めの位置の組"""
    a, b = np.divmod(np.arange(hall["n"] ** 2), hall["n"]); k = a != b; return a[k], b[k]


def one_spot(hall=H, spot=SPOTS[0], sight=0):
    """1か所のときの平均の歩数といちばん長い組（全部並べた値）"""
    S = tracks_spot(hall, 2 * hall["side"], spot); z = all_pairs(hall, S, S, sight); return mean_steps(z["left"]), int(z["first"].max())


def met(v):
    """平均を出してよいのは、全部の組が会えたときだけ"""
    assert (v >= 0).all(); return v


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    e, longest = one_spot(); v1 = met(spots(FIELD_SEED, 1)); v3 = met(spots(FIELD_SEED, 3)); v4 = met(spots(FIELD_SEED, 4))
    times = lambda b, d=e: [x / d for x in b]
    a, b, _ = make_starts(); P = np.array(SPOTS); near = lambda c: (np.abs(c[:, None] % 10 - P[:, 0]) + np.abs(c[:, None] // 10 - P[:, 1])).argmin(1); same = near(a) == near(b)
    out["main"] = {"stay": STAY, "pairs": PAIRS, "one_mean": e, "one_longest": longest, "one_walked": mean_band(v1), "three_mean": mean_band(v3), "three_times": times(mean_band(v3)),
                   "four_mean": mean_band(v4), "four_times": times(mean_band(v4)), "four_median": int(q_inv(v4, .5)), "four_q90": int(q_inv(v4, .9)),
                   "four_slow_tenth": float(np.sort(v4)[-PAIRS // 10:].mean()), "four_within_20_pct": 100 * float((v4 <= 20).mean()), "four_longest": int(v4.max()),
                   "same_first_are_the_pairs_met_within_20": bool((same == (v4 <= 20)).all()), "four_same_first_pct": 100 * float(same.mean()), "four_same_first_mean": mean_band(v4[same]), "four_other_first_mean": mean_band(v4[~same])}
    out["remake"] = [{"seed": s, "one_walked": float(met(spots(s, 1)).mean()), "three": float(met(spots(s, 3)).mean()), "four": float(met(spots(s, 4)).mean())} for s in range(FIELD_SEED * 100 + 1, FIELD_SEED * 100 + 6)]
    for r in out["remake"]:
        r["four_times"] = r["four"] / e
    out["remake_range"] = {"four": [min(r["four"] for r in out["remake"]), max(r["four"] for r in out["remake"])], "four_times": [min(r["four_times"] for r in out["remake"]), max(r["four_times"] for r in out["remake"])]}
    # ---- 待つ歩数 ----
    by = []
    for w in (0, 1, 5, 10, 20, 40, 80, 160):
        m = mean_band(v4 if w == STAY else met(spots(FIELD_SEED, 4, w))); by.append({"stay": w, "mean": m[0], "mean_low": m[1], "mean_high": m[2], "times": m[0] / e, "times_low": m[1] / e, "times_high": m[2] / e})
    out["by_stay"] = by; wcsv(DATA / "by_stay.csv", by)
    # ---- 2か所：行き先に乱数が入らないので、全部の組を並べる ----
    ev = every(); two = []
    for w in (0, 10, 20, 40):
        z = spots(FIELD_SEED, 2, w, starts=ev, cap=4000); y = z[z >= 0]; u = spots(FIELD_SEED, 2, w, cap=4000)
        two.append({"stay": w, "never_pct": 100 * float((z < 0).mean()), "met_only_mean": float(y.mean()), "met_longest": int(y.max()), "never_walked_pct": 100 * float((u < 0).mean()), "met_only_walked_mean": float(u[u >= 0].mean())})
    out["two_spots"] = two; wcsv(RES / "two_spots.csv", two)
    # ---- 約束・場を変える ----
    cs = []

    def add(case, one, many, kind):
        r = [many.mean() / one] * 3 if kind == "all" else times(mean_band(many), one)
        m = [float(many.mean())] * 3 if kind == "all" else mean_band(many)
        cs.append({"case": case, "how": "全部並べた" if kind == "all" else "歩かせた", "one_mean": float(one), "four_mean": m[0], "four_low": m[1], "four_high": m[2], "times": float(r[0]), "times_low": float(r[1]), "times_high": float(r[2])})
        if kind == "both":              # 1か所も歩かせた値どうしの比（照らし合わせ）
            out.setdefault("ratio_of_walked", {})[case] = ratio_band(many, met(spots(FIELD_SEED, 1, **KW)))
    add("始めに行く1か所を決めておく", e, met(spots(FIELD_SEED, 4, first="one", order="ring", starts=ev)), "all")
    add("番号順に回る", e, met(spots(FIELD_SEED, 4, order="ring", starts=ev, cap=4000)), "all")
    out["ring_walked"] = mean_band(met(spots(FIELD_SEED, 4, order="ring", cap=4000)))
    add("始めの目印もでたらめに選ぶ", e, met(spots(FIELD_SEED, 4, first="random")), "one")
    for nm, KW in (("会場20×20", {"hall": make_hall(20), "pts": SPOTS20}), ("見える距離2マス", {"sight": 2}), ("目印が四隅", {"pts": CORNERS})):
        add(nm, one_spot(KW.get("hall", H), KW.get("pts", SPOTS)[0], KW.get("sight", 0))[0], met(spots(FIELD_SEED, 4, **KW)), "both")
    out["cases"] = cs; wcsv(RES / "cases.csv", cs); out["one_spot_center_mean"] = one_spot(spot=(4, 4))[0]
    with open(RES / "a3292_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：目印の数 ----
    M = out["main"]; fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.7), gridspec_kw={"wspace": .28})
    for i, m in ((0, [e] * 3), (2, M["three_mean"]), (3, M["four_mean"])):
        ax.bar(i, m[0], .6, color=GREEN); ax.text(i, m[2] + 1.2, f"{lab(m[0])}歩\n（{lab(m[0] / e)}倍）", ha="center", fontsize=10)
        if i:
            ax.errorbar(i, m[0], [[m[0] - m[1]], [m[2] - m[0]]], color=INK, lw=1, capsize=4)
    ax.text(1, 2, "会えない組が\nあるので\n平均は出せない", ha="center", fontsize=9.5); ax.set_ylim(0, 50); ax.set_ylabel("会うまでの平均の歩数"); ax.set_title("平均の歩数（20歩待つとき）", fontsize=12)
    nv = [0, two[2]["never_pct"], 0, 0]
    for i, v in enumerate(nv):
        bx.bar(i, v, .6, color=LIGHT, ec=INK, hatch="///", lw=.8); bx.text(i, v + 1.2, f"{lab(v)}%" if v else "0%", ha="center", fontsize=10)
    bx.set_ylim(0, 100); bx.set_ylabel("いつまでも会えない組の割合（%）"); bx.set_title("会えない組（20歩待つとき）", fontsize=12)
    for z in (ax, bx):
        z.set_xticks(range(4)); z.set_xticklabels(["1か所", "2か所", "3か所", "4か所"]); z.set_xlabel("目印の数")
    save(fig, "a3292_by_landmarks.png", SRC + "。1か所・2か所は全部並べた値、3か所・4か所は20,000組を歩かせた値（細い線は平均の幅）")

    # ---- 図2：待つ歩数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = np.arange(len(by)); y = [r["mean"] for r in by]
    ax.bar(x, y, .62, color=GREEN); ax.errorbar(x, y, [[r["mean"] - r["mean_low"] for r in by], [r["mean_high"] - r["mean"] for r in by]], fmt="none", color=INK, lw=1, capsize=3)
    for i, r in enumerate(by):
        ax.text(i, r["mean_high"] + 4, f"{lab(r['mean'], 1)}歩\n（{lab(r['times'])}倍）", ha="center", fontsize=9.5)
    ax.axhline(e, color=INK, ls=":", lw=1.2, label=f"1か所のとき {lab(e)}歩"); ax.set_xticks(x); ax.set_xticklabels([str(r["stay"]) for r in by]); ax.set_ylim(0, 285)
    ax.set_xlabel("4か所の目印の1つで待つ歩数"); ax.set_ylabel("会うまでの平均の歩数"); ax.legend(frameon=False, loc="upper left"); ax.set_title("4か所のときの延びは、目印で待つ歩数しだいで2.15倍から30.23倍")
    save(fig, "a3292_by_stay.png", SRC + "。20,000組を歩かせた値（細い線は平均の幅）。（　）は1か所の何倍か")

    # ---- 図3：約束・場を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); z = [("主な置き方（近い目印から、残りはでたらめ）", M["four_times"])] + [(r["case"], [r["times"], r["times_low"], r["times_high"]]) for r in cs]
    for i, (n, r) in enumerate(z):
        ax.barh(i, r[0], .6, color="white", ec=INK, lw=1.1, hatch="//" if i == 0 else ""); ax.plot([r[1], r[2]], [i, i], color=INK, lw=2.4) if r[2] > r[1] else None
        ax.text(r[2] + .1, i, f"{lab(r[0])}倍", va="center", fontsize=10.5)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.set_yticks(range(len(z))); ax.set_yticklabels([n for n, _ in z]); ax.invert_yaxis(); ax.set_xlim(0, 7.8)
    ax.set_xlabel("4か所の平均の歩数は、同じ場の1か所の何倍か（点線は1倍）"); ax.set_title("4か所あっても、始めに行く1か所を決めておけば延びない")
    save(fig, "a3292_by_promise.png", SRC + "。どれも目印で20歩待つ。斜線の棒が主な置き方、太い線は幅")


if __name__ == "__main__":
    main()
