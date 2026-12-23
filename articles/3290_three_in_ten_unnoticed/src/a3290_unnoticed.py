"""3290 同じマスにいても3割は気づかないとき、待つ相手を順に回って探す平均の歩数は、1÷0.7倍で見込めるのか、何倍になるのか？（はぐれた相手探し）

共通の場（場の種3285）。会う（同じマスに入る）たびに、3割の割合で気づかずに通りすぎ、そのまま同じ動き方を続ける。
順に回る値は、始めのマスと向きを全部並べて出す。でたらめに歩く値は、2人の位置の割合を1歩ずつ送って解く。
"""
import json
import numpy as np
from common import (make_hall, make_starts, walk_pairs, tracks_route, tracks_wait, all_pairs, pair_left, mean_steps, slow_mean, mean_band,
                    ratio_band, round_half_up, rounded, field_check, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, save, plt, ORANGE,
                    BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空の場（記事3290。乱数の種 3285）"
MISS = .3
H = make_hall()
LONG = 198 * 30                   # 順に回る人を並べる歩数。ここまでに、まだ気づかない割合は0とみなせるほど小さくなる
A, W = tracks_route(H, LONG), tracks_wait(H, LONG)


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


def row(case, m0, m1, q=MISS):
    return {"case": case, "miss_pct": 100 * q, "mean_no_miss": m0, "mean_miss": m1, "ratio": m1 / m0, "simple_ratio": 1 / (1 - q),
            "simple_mean": m0 / (1 - q), "simple_error_pct": 100 * (m0 / (1 - q) / m1 - 1)}


def next_gap(A, B, steps=800, sight=0):
    """始めのマスの組を全部並べ、1回目から2回目、2回目から3回目に会うまでの歩数の平均"""
    use = A[:, 0][:, None] != B[:, 0]; first = np.full(use.shape, -1); second = first.copy(); third = first.copy()
    for t in range(steps + 1):
        a, b = A[:, t][:, None], B[:, t]; hit = H["dist"][a, b] <= sight
        if t:
            hit |= (a == B[:, t - 1]) & (A[:, t - 1][:, None] == b)
        third[hit & (second >= 0) & (third < 0)] = t; second[hit & (first >= 0) & (second < 0)] = t; first[hit & (first < 0)] = t
    assert (third[use] > 0).all()
    return [float((second - first)[use].mean()), float((third - second)[use].mean())]


def random_gap():
    """待つ相手をでたらめに探す人が、待つ人のマスを出てから次に同じマスへ入るまでの歩数の平均（連立の式。動かなかった1歩も数える）"""
    g = []
    for c in range(100):
        k = np.arange(100) != c; h = np.linalg.solve(np.eye(99) - H["P"][np.ix_(k, k)], np.ones(99)); g.append(1 + H["P"][c, k] @ h)
    return float(np.mean(g))


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L0 = all_pairs(H, A, W)["left"]; L1 = all_pairs(H, A, W, miss=MISS)["left"]; m0 = mean_steps(L0); cs = [row("待つ相手を順に探す", m0, mean_steps(L1))]
    out["main"] = {**cs[0], "slow_tenth_no_miss": slow_mean(L0), "slow_tenth_miss": slow_mean(L1), "not_yet_at_198_pct": 100 * float(L1[198]),
                   "not_yet_at_last_pct": 100 * float(L1[-1]), "median_no_miss": int(np.argmax(L0 <= .5)), "median_miss": int(np.argmax(L1 <= .5))}
    f = lambda a, b, **k: mean_steps(all_pairs(H, a, b, **k)["left"])
    cs.append(row("隅(0,0)から順に回り始める", f(A[[0]], W), f(A[[0]], W, miss=MISS)))
    cs.append(row("2人とも順に回る", f(A, A), f(A, A, miss=MISS)))
    rr, rw = pair_left(H), pair_left(H, "wait"); rwm = pair_left(H, "wait", miss=MISS)
    cs.append(row("2人ともでたらめ", mean_steps(rr), mean_steps(pair_left(H, miss=MISS))))
    cs.append(row("待つ相手をでたらめに探す", mean_steps(rw), mean_steps(rwm)))
    cs.append(row("順に探し、1マス先まで見える", f(A, W, sight=1), f(A, W, sight=1, miss=MISS)))
    out["cases"] = cs; wcsv(RES / "cases.csv", cs)
    # ---- 見落としたあと、次に会うまで ----
    out["next_meeting_steps"] = {"route_wait": next_gap(A, W), "route_wait_from_corner": next_gap(A[[0]], W), "route_route": next_gap(A, A),
                                 "route_wait_sight1": next_gap(A, W, sight=1), "random_wait": [random_gap()] * 2}
    out["formula_random_wait"] = mean_steps(rw) + MISS / (1 - MISS) * out["next_meeting_steps"]["random_wait"][0]
    # ---- 気づかない割合・会場 ----
    by = [row("待つ相手を順に探す", m0, f(A, W, miss=q) if q != MISS else cs[0]["mean_miss"], q) for q in (.1, .3, .5)]
    by += [row("待つ相手をでたらめに探す", mean_steps(rw), mean_steps(pair_left(H, "wait", miss=q)), q) for q in (.1, .3, .5)]
    out["by_miss"] = by; wcsv(DATA / "by_miss.csv", by)
    # 20×20：待つ人は全部のマス、探す人は4マスおきの始めのマス（100か所、前向き・後ろ向き）を並べる
    h = make_hall(20); t = 798 * 25; a = tracks_route(h, t).reshape(400, 2, -1)[::4].reshape(200, -1); b = np.arange(400)
    al = (a[:, 0][:, None] != b).astype(float); n = al.sum(); tot = 0.0; plain = np.ones_like(al) * al; tot0 = 0.0
    for s in range(t + 1):
        hit = a[:, s][:, None] == b
        plain[hit] = 0; al[hit] *= MISS; tot += al.sum(); tot0 += plain.sum()
    out["hall20"] = {"mean_no_miss": 799 / 3, "mean_miss": tot / n, "starts_used": 100, "mean_no_miss_same_starts": tot0 / n, "ratio_same_starts": tot / tot0}
    # ---- 歩かせた値と、場の作り直し5通り ----
    v0, v = walked(FIELD_SEED, "route_wait"), walked(FIELD_SEED, "route_wait", miss=MISS)
    out["walked"] = {"pairs": PAIRS, "mean_no_miss": mean_band(v0), "mean_miss": mean_band(v), "ratio": ratio_band(v, v0), "longest": int(v.max())}
    out["remake"] = []
    for k in range(1, 6):
        sd = FIELD_SEED * 100 + k
        out["remake"].append({"seed": sd, **{n: float(walked(sd, n, miss=MISS).mean() / walked(sd, n).mean()) for n in ("route_wait", "random_wait")}})
    out["remake_range"] = {n: [min(r[n] for r in out["remake"]), max(r[n] for r in out["remake"])] for n in ("route_wait", "random_wait")}
    with open(RES / "a3290_main.json", "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    t = np.arange(0, 1001); wcsv(DATA / "not_yet.csv", [{"step": int(i), "route_wait_no_miss": float(L0[i]), "route_wait_miss": float(L1[i]),
                                                        "random_wait_no_miss": float(rw[i]), "random_wait_miss": float(rwm[i])} for i in t])

    # ---- 図1：探し方で何倍かが変わる ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); o = [1, 2, 0, 3, 4, 5]
    for i, k in enumerate(o):
        ax.barh(i, cs[k]["ratio"], .6, color="white", ec=INK, lw=2 if k == 0 else 1.1, hatch="//" if k == 0 else ""); ax.text(cs[k]["ratio"] + .02, i, f"{lab(cs[k]['ratio'])}倍", va="center", fontsize=10.5)
    ax.axvline(1 / .7, color=GRAY, lw=2, ls="--", label=f"1÷0.7だけの見込み（{lab(1 / .7)}倍）"); ax.axvline(1, color=INK, lw=1, ls=":", label="1倍（見落としなしと同じ）")
    ax.set_yticks(range(6)); ax.set_yticklabels([cs[k]["case"] for k in o]); ax.invert_yaxis(); ax.set_xlim(0, 2.15); ax.set_xlabel("見落としのないときの平均の歩数の何倍か")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.4, -.13), ncol=2); ax.set_title("同じ3割の見落としでも、探し方で1.10倍から1.86倍まで変わる")
    save(fig, "a3290_ratio_by_search.png", SRC + "。会場10×10、式で解いた値と全部並べた値。斜線の棒が主な置き方", y=-.08)

    # ---- 図2：まだ気づいていない割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); t = np.arange(601)
    ax.plot(t, 100 * L0[:601], "-", color=BLUE, lw=1.6, label="見落としなし"); ax.plot(t, 100 * L1[:601], "--", color=BLUE, lw=2.2, label="会うたびに3割は気づかない")
    ax.axvline(198, color=INK, ls=":", lw=1); ax.text(203, 90, "198歩＝道を1往復", fontsize=9.5)
    ax.set_xlabel("歩数"); ax.set_ylabel("まだ会っていない・気づいていない組の割合（%）"); ax.set_xlim(0, 600); ax.set_ylim(0, 102); ax.legend(frameon=False, loc="upper right"); ax.set_title("見落とした組は、相手の所へ戻ってくるまで待たされる")
    save(fig, "a3290_not_yet_by_step.png", SRC + "。待つ相手を順に探す、会場10×10、全部の組を並べた値")

    # ---- 図3：気づかない割合を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); q = [0, 10, 30, 50]
    ax.plot(np.arange(0, 51), [1 / (1 - i / 100) for i in range(51)], "--", color=GRAY, lw=2, label="1÷（1−気づかない割合）だけの見込み")
    for c, col, mk, ps, dy in ((by[:3], BLUE, "o", "待つ相手を順に探す", .07), (by[3:], ORANGE, "^", "待つ相手をでたらめに探す", -.15)):
        y = [1] + [r["ratio"] for r in c]; ax.plot(q, y, "-", marker=mk, color=col, mfc="white", mew=2, ms=9, label=ps)
        for i in (1, 2, 3):
            ax.text(q[i] - .8, y[i] + dy, f"{lab(y[i])}倍", ha="right" if dy > 0 else "center", fontsize=10)
    ax.set_xticks(q); ax.set_xlim(-2, 54); ax.set_ylim(0, 2.6); ax.set_xlabel("会っても気づかない割合（%）"); ax.set_ylabel("見落としのないときの平均の歩数の何倍か")
    ax.legend(frameon=False, loc="lower right"); ax.set_title("順に探すと見込みより延び、でたらめに探すと見込みほど延びない")
    save(fig, "a3290_ratio_by_miss.png", SRC + "。会場10×10、式で解いた値と全部並べた値")


if __name__ == "__main__":
    main()
