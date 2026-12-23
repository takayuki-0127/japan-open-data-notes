"""3291 会うまでの歩数の長い方から1割の組は、平均の何倍歩いていて、でたらめに歩くのと順に回るのとでその倍率は違うのか？（はぐれた相手探し）

共通の場（場の種3285）。長い方から1割の組の歩数の平均を、全部の組の平均で割る。
でたらめに歩く値は、2人の位置の割合を1歩ずつ送って解く。順に回る値は、始めのマスと向きを全部並べて出す。
"""
import json
import numpy as np
from common import (make_hall, make_starts, walk_pairs, tracks_route, tracks_wait, all_pairs, exact_left, pair_left, mean_steps, slow_mean,
                    round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, save, plt, ORANGE, BLUE, INK)

SRC = "出典：作成者が置いた架空の場（記事3291。乱数の種 3285）"
H = make_hall()
NAMES = {"random_random": "2人ともでたらめ", "route_route": "2人とも順に回る", "random_wait": "待つ相手をでたらめに探す", "route_wait": "待つ相手を順に探す"}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"

def walked(seed, name, hall=None, pairs=PAIRS, **kw):
    """2人を歩かせた、組ごとの歩数（共通の場と同じ引き方）"""
    hall = hall or H; a, b, way = make_starts(seed, pairs, hall["side"])
    return walk_pairs(hall, a, b, way, WAITS[name], np.random.default_rng([seed, 2, list(WAITS).index(name)]), **kw)


def tenth_ratio(v):
    """歩かせた組の、長い方から1割の平均÷全部の平均"""
    v = np.sort(v); return float(v[-(len(v) // 10):].mean() / v.mean())


def tenth_band(v, reps=1000):
    """組を選び直した幅（1,000回、引き直しの種1）つき"""
    v = np.sort(v); g = np.random.default_rng(1); r = [tenth_ratio(v[g.integers(0, len(v), len(v))]) for _ in range(reps)]
    return [tenth_ratio(v), float(np.quantile(r, .025)), float(np.quantile(r, .975))]


def look(case, L):
    m = mean_steps(L); return {"case": case, "mean": m, "slow_tenth_mean": slow_mean(L), "ratio": slow_mean(L) / m, "slow_hundredth_ratio": slow_mean(L, .01) / m,
                               "median": int(np.argmax(L <= .5)), "q90": int(np.argmax(L <= .1 + 1e-12))}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = {k: exact_left(H, k) for k in NAMES}; rows = []
    for k, n in NAMES.items():
        v = walked(FIELD_SEED, k); rows.append({**look(n, L[k]), "walked": tenth_band(v), "walked_longest": int(v.max()),
                                                "remake": [tenth_ratio(walked(FIELD_SEED * 100 + j, k)) for j in range(1, 6)]})
        r = rows[-1]; r["remake_range"] = [min(r["remake"]), max(r["remake"])]
    out["main"] = rows
    last = {k: int(np.flatnonzero(L[k] > 1e-12)[-1]) + 1 for k in ("route_route", "route_wait")}
    out["longest_possible"] = {**last, "random_not_met_at_99_pct": 100 * float(L["random_random"][99]), "random_not_met_at_1000_pct": 100 * float(L["random_random"][1000])}
    # ---- 見落とし・見える距離・会場・歩き方を変える ----
    A, W = tracks_route(H, 198 * 30), tracks_wait(H, 198 * 30); cs = [look(n, L[k]) for k, n in NAMES.items()]
    for q in (.3, .7):
        cs.append(look(f"待つ相手を順に探す・会っても{round(10 * q)}割は気づかない", all_pairs(H, A, W, miss=q)["left"]))
    del A, W
    for s in (1, 2):
        for k in ("random_random", "route_route"):
            cs.append(look(f"{NAMES[k]}・見える距離{s}マス", exact_left(H, k, sight=s)))
    h = make_hall(20); t = 1600; a = tracks_route(h, t); cs.append(look("2人とも順に回る・会場20×20", all_pairs(h, a, a)["left"]))
    cs.append(look("2人ともでたらめ・会場の外への向きは選ばない", pair_left(make_hall(edge="inside"))))
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    v = walked(3291, "random_random", hall=h, pairs=5000); out["hall20_random_walked"] = {"pairs": 5000, "mean": float(v.mean()), "ratio": tenth_band(v)}
    with open(RES / "a3291_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    n = 1001; pad = lambda z: np.append(z, np.zeros(max(n - len(z), 0)))[:n]; z = {k: pad(L[k]) for k in NAMES}
    wcsv(DATA / "not_met_by_step.csv", [{"step": i, **{k: float(z[k][i]) for k in NAMES}} for i in range(n)])

    # ---- 図1：平均と長い1割 ----
    sty = {"random_random": (ORANGE, ORANGE), "route_route": (BLUE, BLUE), "random_wait": ("white", ORANGE), "route_wait": ("white", BLUE)}
    fig, ax = plt.subplots(figsize=(8.8, 5)); w = .36
    for i, (k, r) in enumerate(zip(NAMES, rows)):
        fc, ec = sty[k]
        ax.bar(i - w / 2, r["mean"], w, color=fc, ec=ec, lw=1.8); ax.bar(i + w / 2, r["slow_tenth_mean"], w, color="white", ec=ec, lw=1.8, hatch="///")
        ax.text(i - w / 2, r["mean"] + 12, lab(r["mean"], 1), ha="center", fontsize=10); ax.text(i + w / 2, r["slow_tenth_mean"] + 12, f"{lab(r['slow_tenth_mean'], 1)}\n（{lab(r['ratio'])}倍）", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(["2人とも\nでたらめ", "2人とも\n順に回る", "待つ相手を\nでたらめに探す", "待つ相手を\n順に探す"]); ax.set_ylim(0, 1150); ax.set_ylabel("会うまでの歩数")
    ax.text(.01, .97, "左の棒：全部の組の平均　右の斜線の棒：長い方から1割の組の平均", transform=ax.transAxes, fontsize=9.5, va="top"); ax.set_title("長い1割は、でたらめなら平均の3.36倍、順に回れば1.89倍", pad=12)
    save(fig, "a3291_mean_and_tenth.png", SRC + "。会場10×10、式で解いた値と全部並べた値")

    # ---- 図2：まだ会っていない割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(701)
    for k, c in (("random_random", ORANGE), ("route_route", BLUE)):
        r = look("", L[k]); ax.plot(x, 100 * z[k][:701], color=c, lw=2, label=NAMES[k])
        ax.axvline(r["mean"], color=c, lw=1.2, ls="--"); ax.axvline(r["slow_tenth_mean"], color=c, lw=1.6, ls=":")
    ax.plot([], [], color=INK, ls="--", lw=1.2, label="全部の組の平均"); ax.plot([], [], color=INK, ls=":", lw=1.6, label="長い1割の平均")
    ax.axhline(10, color=INK, lw=.8); ax.text(700, 11.5, "残り1割", ha="right", fontsize=9.5); ax.set_xlim(0, 700); ax.set_ylim(0, 101)
    ax.set_xlabel("歩数"); ax.set_ylabel("まだ会っていない組の割合（%）"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1)); ax.set_title("順に回る組は99歩で全部会い、でたらめな組は長く尾を引く")
    save(fig, "a3291_not_met_by_step.png", SRC + "。会場10×10、式で解いた値と全部並べた値")

    # ---- 図3：置き方を変えたときの倍率 ----
    pick = [("2人ともでたらめ", 0), ("2人ともでたらめ・1マス先まで見える", 6), ("2人ともでたらめ・2マス先まで見える", 8), ("2人とも順に回る", 1), ("2人とも順に回る・1マス先まで見える", 7), ("2人とも順に回る・2マス先まで見える", 9),
            ("待つ相手をでたらめに探す", 2), ("待つ相手を順に探す", 3), ("順に探す・会っても3割は気づかない", 4), ("順に探す・会っても7割は気づかない", 5)]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for i, (n, k) in enumerate(pick):
        ax.barh(i, cs[k]["ratio"], .62, color="white", ec=INK, lw=1.1, hatch="//" if k < 2 else ""); ax.text(cs[k]["ratio"] + .05, i, f"{lab(cs[k]['ratio'])}倍", va="center", fontsize=10)
    ax.set_yticks(range(len(pick))); ax.set_yticklabels([p[0] for p in pick], fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 4.3); ax.axvline(1, color=INK, ls=":", lw=1)
    ax.set_xlabel("長い1割の平均は、全部の組の平均の何倍か（点線は1倍）"); ax.set_title("長い1割の倍率は、見え方や見落としでも動く")
    save(fig, "a3291_ratio_by_case.png", SRC + "。会場10×10、式で解いた値と全部並べた値。斜線の棒が主な置き方")


if __name__ == "__main__":
    main()
