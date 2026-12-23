"""3295 大人の連れが2人から3人になると、1マス先まで見える会場で、全員が一度にそろうまでの平均の歩数は何倍になるのか？（はぐれた相手探し）

共通の場（場の種3285）の会場で、3人が別々のマスからずっとでたらめに歩く。どの2人も1マス以内になった時刻を数える。
比べる2人の値は、位置の割合を1歩ずつ送って解く。そろい方の決まりと、会った2人がいっしょに歩く決まりを変えて比べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, pair_left, mean_steps, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, PAIRS, FIELD_SEED,
                    RES, DATA, save, ORANGE, PURPLE, INK)

SRC = "出典：作成者が置いた架空の会場（乱数の種 3285、3人の歩く分は 3295）"
REMAKES = (328501, 328502, 328503, 328504, 328505)
H = make_hall()
DUOS = ((0, 1), (0, 2), (1, 2))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def three(seed=FIELD_SEED, rule="all", sight=1, join=False, hall=H):
    """3人を歩かせる。返すのは、そろうまでの歩数・初めてどれか2人が見える歩数・そろったとき2組だけが見えていた組の印。
    rule="all"＝どの2人も見える、"star"＝1人から、ほかの2人とも見える。
    join＝見える距離に入った2人は、番号の小さい方のマスに寄り、そのあといっしょに歩く（寄る分は歩数に入れない）。
    join のとき、2組が同じ時刻に見えたら（まん中の1人から2人とも見える）、3人が1か所に寄るので、その時刻にそろったと数える"""
    g = np.random.default_rng([3295 if seed == FIELD_SEED else seed, 4, 0])
    p = np.argsort(np.random.default_rng([seed, 5]).random((PAIRS, 100)), 1)[:, :3]
    lead = np.tile(np.arange(3), (PAIRS, 1)); out = np.zeros(PAIRS); first = np.full(PAIRS, -1); middle = np.zeros(PAIRS, bool); go = np.arange(PAIRS); t = 0
    while True:
        if t:
            q = hall["to"][p, (g.random(p.shape) * hall["deg"][p]).astype(int)]; p = np.take_along_axis(q, lead, 1)
        e = np.stack([hall["dist"][p[:, i], p[:, j]] <= sight for i, j in DUOS], 1); n = e.sum(1)
        new = go[(n > 0) & (first[go] < 0)]; first[new] = t
        hit = n == 3 if rule == "all" and not join else n >= 2
        out[go[hit]] = t; middle[go[hit & (n == 2)]] = True; k = ~hit; go, p, e, lead = go[k], p[k], e[k], lead[k]
        if not len(go):
            return out, first, middle
        if join:                                   # ここに残るのは、1組だけが見えているか、だれも見えていない組
            for c, (i, j) in enumerate(DUOS):
                f = e[:, c]; p[f, j] = p[f, i]; lead[f, j] = i
        t += 1


def join_solved():
    """いっしょに歩く決まりの平均を、歩かせずに解く（確かめ用）。だれも見えていない3人の位置の割合を1歩ずつ送り、
    1組が見えたら、寄ったあとの2人（1つのマス）と3人目の位置へ移して、2人の場と同じ式で残りの歩数を出す"""
    n, P, see = H["n"], H["P"], H["dist"] <= 1; c = np.arange(n); far = (c[:, None] != c).astype(float)
    D = far[:, :, None] * far[:, None, :] * far[None]; D /= D.sum()
    one = see[:, :, None] & ~see[:, None, :] & ~see[None]          # 1人目と2人目だけが見えている（ほかの2通りも同じ割合）
    none = ~see[:, :, None] & ~see[:, None, :] & ~see[None]
    apart, met = [], np.zeros((n, n))
    while True:
        met += 3 * (D * one).sum(1); D = D * none; apart.append(D.sum())
        if apart[-1] < 1e-10:
            break
        for _ in range(3):                                          # 1人ずつ動かし、軸を回す（3回で元の並び）
            D = (P.T @ D.reshape(n, -1)).reshape(n, n, n).transpose(1, 2, 0)
    first = float(np.sum(apart)); return first, first + mean_steps(pair_left(H, sight=1, start=met))


def band(v, two):
    b = mean_band(v); return {"steps": b[0], "low": b[1], "high": b[2], "times": b[0] / two, "times_low": b[1] / two, "times_high": b[2] / two}


def r4(v):
    """図に書く数（四捨五入で小数4桁）"""
    return f"{round_half_up(v, 4):.4f}"


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L2 = pair_left(H, sight=1); two = mean_steps(L2)
    a, fa, _ = three(); s, _, _ = three(rule="star"); j, fj, mid = three(join=True)
    out["two"] = two
    out["rules"] = [dict(rule=n, **band(v, two)) for n, v in (("どの2人も1マス以内に、一度に", a), ("1人から、ほかの2人とも見える", s), ("会った2人は、いっしょに歩く", j))]
    write(RES / "rules.csv", out["rules"])
    out["main"] = {"median": float(np.median(a)), "slow": float(np.sort(a)[-2000:].mean()), "longest": int(a.max()), "at_start_pct": float(100 * (a == 0).mean()), "at_start_two_pct": float(100 * (1 - L2[0])),
                   "all_over_join": float(a.mean() / j.mean()), "join_median": float(np.median(j)), "join_slow": float(np.sort(j)[-2000:].mean()),
                   "first_duo": mean_band(fa), "after_first_duo": mean_band(a - fa), "join_first_duo": mean_band(fj), "join_after_first_duo": mean_band(j - fj),
                   "join_two_pairs_at_once_pct": float(100 * mid.mean())}
    f, m = join_solved(); out["join_solved"] = {"first_duo": f, "steps": m, "times": m / two}
    rows = []
    for d in (0, 1, 2, 3):
        q = two if d == 1 else mean_steps(pair_left(H, sight=d)); v = a if d == 1 else three(sight=d)[0]; rows.append(dict(sight=d, two=q, **band(v, q)))
    q = mean_steps(pair_left(H, sight=0, cross=False)); out["same_square_only"] = {"two": q, "times": rows[0]["steps"] / q}   # 2人の側も入れちがいを数えない
    out["by_sight"] = rows; write(RES / "by_sight.csv", rows)
    h = make_hall(edge="inside"); q = mean_steps(pair_left(h, sight=1)); out["inside"] = dict(two=q, **band(three(hall=h)[0], q))
    out["remake"] = []
    for sd in REMAKES:
        v = [three(sd)[0].mean(), three(sd, "star")[0].mean(), three(sd, join=True)[0].mean()]
        out["remake"].append({"seed": sd, "all": float(v[0]), "star": float(v[1]), "join": float(v[2]), "all_times": float(v[0] / two), "star_times": float(v[1] / two), "join_times": float(v[2] / two)})
    write(RES / "remake.csv", out["remake"])
    grid = list(range(0, 5001, 50)); lv = lambda v, t: float((v > t).mean())
    curve = [{"step": t, "two": float(L2[t]) if t < len(L2) else 0.0, "three_all": lv(a, t), "three_star": lv(s, t), "three_join": lv(j, t)} for t in grid]
    write(DATA / "left_by_step.csv", curve)
    json.dump(out, open(RES / "a3295_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図
    r = out["rules"]; fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bars = [("2人（1マス先まで見える）", two, None, ORANGE, None), ("3人：会った2人は、いっしょに歩く", r[2]["steps"], r[2], "white", "///"), ("3人：1人から、ほかの2人とも見える", r[1]["steps"], r[1], PURPLE, None), ("3人：どの2人も1マス以内に、一度に", r[0]["steps"], r[0], PURPLE, None)]
    for i, (n, v, b, c, ht) in enumerate(bars):
        ax.barh(i, v, .55, color=c, hatch=ht, edgecolor=PURPLE if ht else c, lw=1.4); end = v
        if b: ax.plot([b["low"], b["high"]], [i, i], color=INK, lw=1.4); end = b["high"]
        ax.text(end + 15, i, f"{r4(v)}歩" + (f"（{r4(b['times'])}倍）" if b else ""), va="center", fontsize=9.5)
    ax.set_yticks(range(4), [b[0] for b in bars]); ax.invert_yaxis(); ax.set(xlabel="そろうまでの平均の歩数（細い線は95%の幅）", xlim=(0, 1780))
    ax.set_title("3人の歩数は、そろい方の決まりで大きく変わる"); save(fig, "a3295_rules.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [c["step"] for c in curve if c["step"] <= 3000]
    for k, c, ls, n in (("two", ORANGE, "-", "2人"), ("three_join", PURPLE, "--", "3人：会った2人は、いっしょに歩く"), ("three_star", PURPLE, ":", "3人：1人から、ほかの2人とも見える"), ("three_all", PURPLE, "-", "3人：どの2人も1マス以内に、一度に")):
        ax.plot(x, [100 * q[k] for q in curve][:len(x)], color=c, ls=ls, lw=2, label=n)
    ax.set(xlabel="歩数", ylabel="まだそろっていない組（%）", xlim=(0, 3000), ylim=(0, 102)); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("いっしょに歩かない3人は、長くそろわない組が多く残る"); save(fig, "a3295_left.png", SRC + "。1マス先まで見える")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, q in enumerate(rows):
        ax.bar(i, q["times"], .55, color="white", edgecolor=INK, lw=1.4); ax.plot([i, i], [q["times_low"], q["times_high"]], color=INK, lw=1.4); ax.text(i, q["times_high"] + 1.2, r4(q["times"]) + "倍", ha="center", fontsize=10)
    ax.axhline(1, color=INK, ls=":", lw=1.2, label="2人と同じ（1倍）"); ax.set_xticks(range(4), [f"{d}マス" for d in range(4)]); ax.set(xlabel="見える距離", ylabel="3人の歩数は2人の何倍か", ylim=(0, 82)); ax.legend(frameon=False)
    ax.set_title("見える距離が延びるほど、3人と2人の差は縮む"); save(fig, "a3295_by_sight.png", SRC + "。どの2人も見える距離に、一度に入るまで")


if __name__ == "__main__":
    main()
