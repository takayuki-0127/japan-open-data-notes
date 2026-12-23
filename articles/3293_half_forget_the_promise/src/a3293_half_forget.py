"""3293 「はぐれたら目印へ」の約束を覚えている人が半分で、忘れた人は順に回るとき、会うまでの平均の歩数は、2人とも覚えている組の何倍なのか？（はぐれた相手探し）

共通の場（場の種3285）の会場で、目印を (2,2) の1か所に置く。覚えている人は目印へ行って待ち、忘れた人は順に回る。
2人とも覚えている・片方だけ・2人とも忘れたの3通りを、始めの位置と向きの全部の組で並べ、覚えている割合で混ぜる。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, tracks_spot, tracks_route, all_pairs, mean_steps, slow_mean, mean_band, exact_left, make_starts,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, PAIRS, RES, DATA, save, BLUE, GREEN, INK, GRAY)

SRC = "出典：作成者が置いた架空の会場（乱数の種 3285）"
REMAKES = (328501, 328502, 328503, 328504, 328505)
T = 800
H = make_hall(); RT = tracks_route(H, T); S = tracks_spot(H, T)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def mix(p, m):
    """覚えている割合 p のときの全体の平均。m＝2人とも覚えている・片方だけ・2人とも忘れた"""
    return p * p * m[0] + 2 * p * (1 - p) * m[1] + (1 - p) ** 2 * m[2]


def drawn(seed, remember):
    """20,000組の始めの位置と向き（場の種）に、覚えているかどうか［組×2人］を当てたときの歩数"""
    a, b, way = make_starts(seed); i, j = 2 * a + 1 - way[:, 0], 2 * b + 1 - way[:, 1]
    F = [all_pairs(H, p, q)["first"][i, j] for p, q in ((RT, RT), (RT, S), (S, RT), (S, S))]
    return np.choose(2 * remember[:, 0] + remember[:, 1], F), F[3]


def forgot_random(g):
    """1人目は目印へ行って待ち、2人目は忘れてでたらめに歩く"""
    a, b, _ = make_starts(); W = tracks_spot(H, 20)[::2]; out = np.zeros(PAIRS); go = np.arange(PAIRS); t = 0; c, s = b.copy(), a.copy()
    while len(go):
        t += 1; o, os = c, W[s, min(t - 1, 20)]; c = H["to"][c, (g.random(len(c)) * H["deg"][c]).astype(int)]; p = W[s, min(t, 20)]
        hit = (p == c) | ((p == o) & (c == os)); out[go[hit]] = t; go, c, s = go[~hit], c[~hit], s[~hit]
    return out


def r4(v):
    """図に書く数（四捨五入で小数4桁）"""
    return f"{round_half_up(v, 4):.4f}"


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = [all_pairs(H, p, q)["left"] for p, q in ((S, S), (S, RT), (RT, RT))]; m = [mean_steps(x) for x in L]
    M = .25 * L[0] + .5 * L[1] + .25 * L[2]; q = mean_steps(M)
    # 境目：mix(p)＝m[2] となる p（p＝0 でない方）
    border = 2 * (m[1] - m[2]) / (2 * m[1] - m[0] - m[2])
    out["main"] = {"both": m[0], "one": m[1], "none": m[2], "half": q, "times": q / m[0], "one_times": m[1] / m[0], "none_times": m[2] / m[0],
                   "one_minus_none": m[1] - m[2], "border_pct": 100 * border, "over_100_pct": 100 * M[100], "over_100_one_pct": 100 * L[1][100],
                   "slow_half": slow_mean(M), "slow_both": slow_mean(L[0]), "slow_one": slow_mean(L[1]), "slow_none": slow_mean(L[2]),
                   "median": [int(np.argmax(x <= .5)) for x in (*L, M)], "longest": [int(np.argmax(x <= 1e-12)) for x in (*L, M)]}
    shares = [k / 100 for k in range(101)]
    write(DATA / "by_share.csv", [{"remember_pct": round(100 * p), "steps": mix(p, m), "times": mix(p, m) / m[0]} for p in shares])
    out["by_share"] = [{"share": p, "steps": mix(p, m), "times": mix(p, m) / m[0]} for p in (0., .1, .3, .5, .7, .8, .9, .95, 1.)]
    top = max(shares, key=lambda p: mix(p, m)); out["worst_share"] = {"share": top, "steps": mix(top, m)}
    write(RES / "by_share.csv", out["by_share"])
    write(DATA / "left_by_step.csv", [{"step": t, "both": float(L[0][t]), "one": float(L[1][t]), "none": float(L[2][t]), "half": float(M[t])} for t in range(201)])

    rows = []
    for nm, sp in (("(2,2)", (2, 2)), ("真ん中(4,4)", (4, 4)), ("隅(0,0)", (0, 0))):
        C = tracks_spot(H, T, sp); n = [mean_steps(all_pairs(H, C, C)["left"]), mean_steps(all_pairs(H, C, RT)["left"]), m[2]]
        rows.append({"spot": nm, "both": n[0], "one": n[1], "none": n[2], "half": mix(.5, n), "times": mix(.5, n) / n[0], "one_times": n[1] / n[0]})
    out["by_spot"] = rows; write(RES / "by_spot.csv", rows)

    # 歩かせる：忘れた人がでたらめに歩く確かめ → 続きの乱数で、1人ごとに半々で覚えているかを決める
    g = np.random.default_rng([3293, 0]); f = mean_band(forgot_random(g)); r2 = mean_steps(exact_left(H, "random_random"))
    out["forgot_random"] = {"one": f, "none": r2, "half": [mix(.5, [m[0], x, r2]) for x in f], "times": [mix(.5, [m[0], x, r2]) / m[0] for x in f]}
    k = g.random((PAIRS, 2)) < .5; w, _ = drawn(3285, k.astype(int)); v = mean_band(w)
    out["walked"] = {"steps": v, "times": [x / m[0] for x in v], "both_pct": float(100 * k.all(1).mean()), "none_pct": float(100 * (~k.any(1)).mean())}
    out["remake"] = []
    for sd in REMAKES:
        k = np.random.default_rng([sd, 7]).random((PAIRS, 2)) < .5; w, z = drawn(sd, k.astype(int))
        out["remake"].append({"seed": sd, "half": float(w.mean()), "both": float(z.mean()), "times": float(w.mean() / z.mean())})
    write(RES / "remake.csv", out["remake"])
    json.dump(out, open(RES / "a3293_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図
    fig, ax = plt.subplots(figsize=(8, 4.6)); nm = ["2人とも覚えている\n（25%）", "片方だけ覚えている\n（50%）", "2人とも忘れた\n（25%）"]
    for i, (v, c, h) in enumerate(((m[0], GREEN, None), (m[1], "white", "///"), (m[2], BLUE, None))):
        ax.bar(i, v, .55, color=c, hatch=h, edgecolor=GREEN if h else c, lw=1.4); ax.text(i, v + 1.2, r4(v) + "歩", ha="center", fontsize=10)
    ax.axhline(q, color=INK, lw=1.6, label=f"3通りを混ぜた全体の平均 {q:.4f}歩（{q / m[0]:.3f}倍）"); ax.set_xticks(range(3), nm); ax.set(ylabel="会うまでの平均の歩数", ylim=(0, 86))
    ax.legend(frameon=False, loc="upper left"); ax.set_title("いちばん長いのは、片方だけが覚えている組"); save(fig, "a3293_three_cases.png", SRC + "。目印は (2,2)、忘れた人は順に回る")

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [100 * p for p in shares]; ax.plot(x, [mix(p, m) for p in shares], color=INK, lw=2, label="全体の平均")
    ax.axhline(m[2], color=BLUE, ls="--", lw=1.4, label=f"だれも覚えていないとき {m[2]:.4f}歩"); ax.axvline(100 * border, color=INK, ls=":", lw=1.3)
    ax.text(100 * border + 1.2, 4, f"境目 {100 * border:.4f}%", fontsize=10)
    ax.plot([50], [q], "o", color=INK); ax.annotate(f"半分 {q:.4f}歩", (50, q), (46.5, 29), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=1)); ax.plot([100], [m[0]], "o", color=GREEN, label=f"全員が覚えているとき {m[0]:.4f}歩")
    ax.set(xlabel="覚えている人の割合（%）", ylabel="会うまでの平均の歩数", ylim=(0, 72), xlim=(0, 102)); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("覚えている人が少ないうちは、だれも覚えていないときより長い"); save(fig, "a3293_by_share.png", SRC + "。目印は (2,2)、忘れた人は順に回る")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, r in enumerate(rows):
        ax.bar(i - .2, r["both"], .36, color=GREEN, label="2人とも覚えている" if i == 0 else None); ax.text(i - .2, r["both"] + 1.5, f"{r['both']:.2f}", ha="center", fontsize=9.5)
        ax.bar(i + .2, r["one"], .36, color="white", hatch="///", edgecolor=GREEN, lw=1.4, label="片方だけ覚えている" if i == 0 else None); ax.text(i + .2, r["one"] + 1.5, f"{r['one']:.2f}", ha="center", fontsize=9.5)
        ax.plot([i - .42, i + .42], [r["half"]] * 2, color=INK, lw=1.8, label="半分が覚えているときの全体" if i == 0 else None); ax.text(i - .4, r["half"] + 1.5, f"{r['half']:.2f}\n（{r['times']:.2f}倍）", fontsize=9.5)
    ax.set_xticks(range(3), ["(2,2)", "真ん中 (4,4)", "隅 (0,0)"]); ax.set(xlabel="目印のマス", ylabel="会うまでの平均の歩数", ylim=(0, 125)); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("目印を隅に置くと、片方だけ覚えている組がさらに長い"); save(fig, "a3293_by_spot.png", SRC + "。忘れた人は順に回る")


if __name__ == "__main__":
    main()
