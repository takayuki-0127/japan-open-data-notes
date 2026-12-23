"""3287 隣のマスどうしで入れちがう「すれ違い」を会ったと数えないと、2人とも順に回る組の何%が、いつまでも会えない組になるのか？（はぐれた相手探し）

2人とも順に回る組の始めの位置と向きを全部並べ、すれ違いを会ったと数えないときに残る割合を出す。
片方が待つ・見える距離・休みの入れ方・道の形・歩き方・会場の広さを変えて比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, hop, lap, tracks_route, tracks_wait, all_pairs, pair_left, mean_steps, make_starts, walk_pairs, mean_band, field_check,
                    rounded, round_half_up, save, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, BLUE, INK, LIGHT)

SRC = "出典：作成者が置いた架空の会場（記事3287。乱数の種 3285）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
T = 800   # 道の1往復は198歩（端で止まる置き方は200歩）なので、ここまでに会わない組は、いつまでも会わない

def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def walked(seed, name, hall):
    """作り直しにも使う、2万組の歩かせた歩数"""
    a, b, way = make_starts(seed, PAIRS, hall["side"]); k = list(WAITS).index(name)
    return walk_pairs(hall, a, b, way, WAITS[name], np.random.default_rng([seed, 2, k]))


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def ring_tracks(side=10):
    """輪の形に1周する道（左の列を下りに使う）を、両方の向きに回る人のマス［始めの位置×向き, 時刻］"""
    p = [0] + [side * r + c for r in range(side) for c in (range(1, side) if r % 2 == 0 else range(side - 1, 0, -1))]
    p = np.array(p + [side * r for r in range(side - 1, 0, -1)]); n = len(p)
    at = np.empty(n, int); at[p] = np.arange(n); t = np.arange(T + 1)
    return np.stack([p[(at[:, None] + t) % n], p[(at[:, None] - t) % n]], 1).reshape(-1, T + 1)


def stop_at_ends(hall):
    """道の端で1歩止まってから折り返す人のマス"""
    p = hall["path"]; lp = np.concatenate([p, p[::-1]]); at = np.empty(100, int); at[p] = np.arange(100); t = np.arange(T + 1)
    return np.stack([lp[(at[:, None] + t) % 200], lp[(199 - at[:, None] + t) % 200]], 1).reshape(-1, T + 1)


def now_and_then(hall, r):
    """2人とも、1歩ごとに r の割合で休みながら順に回る。すれ違いは会ったと数えない。2万組の歩数"""
    g = np.random.default_rng([3287, 1]); a, b, way = make_starts(); w = lap(hall); at = np.empty(100, int); at[w[:100]] = np.arange(100)
    ph = [np.where(way[:, i] == 1, at[c], -at[c]) for i, c in enumerate((a, b))]; out = np.zeros(PAIRS); go = np.arange(PAIRS); t = 0
    while len(go):
        t += 1; ph = [p + (g.random(len(p)) >= r) for p in ph]; hit = w[ph[0] % 198] == w[ph[1] % 198]
        out[go[hit]] = t; go = go[~hit]; ph = [p[~hit] for p in ph]
    return out


def never_inside(hall, steps=6000):
    """会場の外への向きを選ばずに2人ともでたらめに歩くとき、steps 歩たっても会っていない割合（%）。すれ違いは会ったと数えない"""
    D = (1 - np.eye(100)) / 9900
    for _ in range(steps):
        D = hop(hall, hop(hall, D).T).T; D[np.arange(100), np.arange(100)] = 0
    return 100 * float(D.sum())


def main():
    out = {"field_check": check_field()}
    H = make_hall(); RT, WT = tracks_route(H, T), tracks_wait(H, T)
    z = all_pairs(H, RT, RT, cross=False); w = all_pairs(H, RT, RT); u = z["use"]; met = z["first"] >= 0; no = u & ~met
    never = lambda A, B, **kw: 100 * float(all_pairs(H, A, B, cross=False, **kw)["left"][-1])
    at = np.empty(100, int); at[H["path"]] = np.arange(100); odd = (np.repeat(at, 2)[:, None] - np.repeat(at, 2)) % 2 == 1
    out["main"] = {"never_pct": 100 * float(no.sum() / u.sum()), "formula_pct": 100 * 50 / 99, "met_pct": 100 * float(met.sum() / u.sum()), "never_pairs_are_odd_pairs": bool((no == (odd & u)).all()),
                   "met_only_mean": float(z["first"][met].mean()), "met_longest": int(z["first"].max()),
                   "if_passing_counts_met_pairs": float(w["first"][met].mean()), "if_passing_counts_never_pairs": float(w["first"][no].mean())}
    def walk_never(seed):
        a, b, way = make_starts(seed); return 100.0 * (walk_pairs(H, a, b, way, ("route", "route"), None, cross=False, cap=T) < 0)
    out["walked_never_pct"] = mean_band(walk_never(FIELD_SEED)); rows = [{"seed": s, "never_pct": walk_never(s).mean()} for s in REMAKE]
    write_csv(RES / "remake.csv", rows); out["remake_never_pct"] = [min(x["never_pct"] for x in rows), max(x["never_pct"] for x in rows)]
    D = pair_left(H, cross=False); HI = make_hall(edge="inside"); inside = never_inside(HI)
    G, E = ring_tracks(), stop_at_ends(H); rest = {r: now_and_then(H, r) for r in (.01, .05, .1)}
    out["settings"] = {"same_path": out["main"]["never_pct"], "one_waits": never(RT, WT), "sight_1": never(RT, RT, sight=1),
                       "one_rests_first_step": never(RT, tracks_route(H, T, delay=1)), "both_stop_at_ends": never(E, E),
                       "both_rest_1pct": 0.0, "ring": never(G, G), "both_random": 100 * float(D[-1]), "both_random_inside": inside}
    out["both_random_mean"] = mean_steps(D)
    write_csv(RES / "settings.csv", [{"setting": k, "never_pct": v} for k, v in out["settings"].items()])
    out["rests"] = {f"{round(100 * r)}pct": {"mean": mean_band(v), "median": float(np.quantile(v, .5, method="inverted_cdf")), "q90": float(np.quantile(v, .9, method="inverted_cdf")), "longest": int(v.max())} for r, v in rest.items()}
    side = []
    for sd in (3, 5, 9, 10, 20):
        h = make_hall(sd); n = sd * sd; t = 2 * len(lap(h)) + 2; a = tracks_route(h, t)
        side.append({"side": sd, "never_pct": 100 * float(all_pairs(h, a, a, cross=False)["left"][-1]), "formula_pct": 100 * (n / 2 / (n - 1) if n % 2 == 0 else (n + 1) / (2 * n))})
    write_csv(RES / "by_side.csv", side); out["by_side"] = {x["side"]: x for x in side}
    left = np.array([(rest[.01] > t).mean() for t in range(601)]) * 100; same = 100 * z["left"][:601]
    write_csv(DATA / "still_apart.csv", [{"step": t, "same_path_pct": same[t], "rest_1pct_pct": left[t]} for t in range(601)])
    write_json("a3287_main.json", out)

    # 図1：道の上の番号で見た2組
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True); t = np.arange(9)
    for ax, s, ttl in ((axes[0], 8, "番号の差が偶数：同じマスで会う"), (axes[1], 7, "番号の差が奇数：入れちがって離れる")):
        ax.plot(t, 40 + t, color=BLUE, marker="o", lw=1.6, label="Aさん（前向き）"); ax.plot(t, 40 + s - t, color=BLUE, marker="s", mfc="white", lw=1.6, ls="--", label="Bさん（後ろ向き）")
        ax.set_title(ttl, fontsize=12); ax.set_xlabel("歩数"); ax.set_xticks(t); ax.set_ylim(38, 53); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2)
    axes[0].annotate("4歩目に同じマス", (4, 44), (4, 48.8), fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    axes[1].annotate("3歩目と4歩目の間で\n入れちがう", (3.5, 43.5), (4, 48.4), fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    axes[0].set_ylabel("順に回る道の番号"); fig.tight_layout(); save(fig, "a3287_two_pairs.png", "出典：作成者が置いた架空の会場（記事3287）。道の番号40から前向きに回る人と、8つ先・7つ先から後ろ向きに回る人の例", y=-0.01)

    # 図2：置き方ごとの会えない組
    lab = {"same_path": "2人とも同じ道を往復（主な場）", "one_waits": "片方は待つ", "sight_1": "見える距離が1マス", "one_rests_first_step": "片方が始めの1歩だけ休む", "both_stop_at_ends": "2人とも、道の端で1歩止まる",
           "both_rest_1pct": "2人とも、1歩ごとに1%の割合で休む", "ring": "輪の道を回る", "both_random": "2人ともでたらめに歩く", "both_random_inside": "2人ともでたらめ・外への向きは選ばない"}
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); v = [out["settings"][k] for k in lab]
    ax.barh(range(9), v, .6, facecolor=LIGHT, edgecolor=INK, hatch="///", lw=.8, label="いつまでも会えない組")
    for i, q in enumerate(v): ax.text(q + 1.2, i, show(q) + "%" if q > 1e-6 else "0%", va="center", fontsize=10)
    ax.set_yticks(range(9)); ax.set_yticklabels(lab.values(), fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("組の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, .17))
    ax.set_title("すれ違いを会ったと数えないとき、会えない組が残る置き方"); save(fig, "a3287_settings.png", SRC + "。全部並べた値と式で解いた値。1%の割合で休む行は2万組を歩かせ、全部の組が会った", y=-0.02)

    # 図3：まだ会っていない組
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); ax.plot(same, color=BLUE, lw=2, label="休まず同じ道を往復（全部並べた値）"); ax.plot(left, color=BLUE, lw=1.8, ls="--", label="2人とも1%の割合で休む（2万組を歩かせた値）")
    ax.set_xlim(0, 600); ax.set_ylim(0, 105); ax.set_xlabel("歩数"); ax.set_ylabel("まだ会っていない組の割合（%）"); ax.legend(frameon=False, fontsize=10)
    ax.text(595, same[-1] + 2, show(same[-1]) + "%のまま", ha="right", fontsize=10.5); ax.set_title("ときどき休むと0に近づくが、時間はかかる"); save(fig, "a3287_still_apart.png", SRC, y=-0.03)


if __name__ == "__main__":
    main()
