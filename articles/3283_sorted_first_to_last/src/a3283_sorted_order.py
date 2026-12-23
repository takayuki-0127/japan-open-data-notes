"""3283 全部を寸法の順に並べて1番目から順に組むと、残りは0ですき間の散らばりはいくつになり、散らばりの差（1.3−1）からの見込みと合うのか？（部品の相手選び）

共通の場（場の種3273）の穴と軸を、回ごとにそれぞれ小さい順に並べ、同じ順位どうしで組む。
測りのぶれを入れる確かめだけ、同じ企画の 3277 と同じ種のぶれを使う。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, by_rank, pair_up, gap_sums, sd_of, left_pct, boot_band, field_check, rounded,
                    FIELD_EXPECTED, FIELD_SEED, PARTS, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, PURPLE)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)
SIZES = (1000, 500, 200, 100, 50, 20, 10)


def in_order(H, A):
    return np.sort(H, 1) - np.sort(A, 1)


def sums(G):
    """1,000個ごとの、組んだ数・合計・2乗の合計（1度に組む数が少ないときも、もとの1,000個を1つの単位にする）"""
    g = G.reshape(-1, PARTS); return np.full(len(g), float(PARTS)), g.sum(1), (g ** 2).sum(1)


def sd_band(G):
    return boot_band(sd_of, *sums(G))


def expected(q, same):
    """軸の散らばり q のときの散らばり（式）。same は散らばりがそろったときの値"""
    return math.sqrt((q - 1) ** 2 + q * same ** 2)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, A = make_field(); B = A / SD_SHAFT; G = in_order(H, A); same = in_order(H, B)
    c = even_cuts(); P5 = pair_up(H, A, by_cuts(H, c), by_cuts(A, c))
    s = sd_band(G); s0 = sd_band(same)
    out["main"] = {"sd": s, "over_0_3": [v - .3 for v in s], "sd_same_spread": s0, "expected_from_same": expected(1.3, s0[0]),
                   "ratio_to_even5": boot_band(lambda *x: sd_of(*x[:3]) / sd_of(*x[3:]), *sums(G), *gap_sums(P5)),
                   "even5_sd": sd_of(*[x.sum() for x in gap_sums(P5)]), "even5_left_pct": float(left_pct(P5).mean()),
                   "outside_half_pct": float(100 * (np.abs(G) > .5).mean()), "outside_1_pct": float(100 * (np.abs(G) > 1).mean())}

    # 1度に組む数
    rows = []
    for n in SIZES:
        h, a = H.reshape(-1, n), A.reshape(-1, n); g, z = in_order(h, a), in_order(h, a / SD_SHAFT)
        v, v0 = sd_band(g), sd_band(z); r = np.sqrt((g ** 2).mean(1))
        rows.append({"parts": n, "sd": v[0], "sd_low": v[1], "sd_high": v[2], "expected": expected(1.3, v0[0]), "same_spread": v0[0],
                     "same_low": v0[1], "same_high": v0[2], "lot_size_low5": float(np.quantile(r, .05)), "lot_size_high95": float(np.quantile(r, .95))})
    out["by_parts"] = rows; write(RES / "by_parts.csv", rows)

    # 軸の散らばり
    rows = []
    for q in (0.8, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
        for n in (1000, 50):
            h, a = H.reshape(-1, n), (B * q).reshape(-1, n); v = sd_band(in_order(h, a)); base = sd_band(in_order(h, a / q))[0]
            rows.append({"sd_shaft": q, "parts": n, "sd": v[0], "sd_low": v[1], "sd_high": v[2], "difference": abs(q - 1), "expected": expected(q, base)})
    out["by_spread"] = rows; write(RES / "by_spread.csv", rows)

    # 等しい個数の組を細かくしていく（どれも残り0）
    rows = []
    for g in (5, 10, 20, 50, 100, 200):
        P = pair_up(H, A, by_rank(H, g), by_rank(A, g), g); v = boot_band(sd_of, *gap_sums(P))
        rows.append({"groups": g, "per_group": 1000 // g, "sd": v[0], "sd_low": v[1], "sd_high": v[2], "left_pct": float(left_pct(P).mean())})
    rows.append({"groups": 1000, "per_group": 1, "sd": s[0], "sd_low": s[1], "sd_high": s[2], "left_pct": 0.0})
    out["finer_groups"] = rows; write(RES / "finer_groups.csv", rows)

    # 測りのぶれ：並べるのは測った値、すき間は本当の寸法
    r = np.random.default_rng([3277, FIELD_SEED]); E, F = r.normal(0, 1, H.shape), r.normal(0, 1, H.shape); rows = []
    for e in (0.0, .1, .2, .3, .5):
        g = np.take_along_axis(H, np.argsort(H + e * E, 1), 1) - np.take_along_axis(A, np.argsort(A + e * F, 1), 1); v = sd_band(g)
        P = pair_up(H, A, by_cuts(H + e * E, c), by_cuts(A + e * F, c)); w = sd_of(*[x.sum() for x in gap_sums(P)])
        rows.append({"blur": e, "sd": v[0], "sd_low": v[1], "sd_high": v[2], "even5_sd": w, "even5_left_pct": float(left_pct(P).mean())})
    out["by_blur"] = rows; write(RES / "by_blur.csv", rows)

    g = in_order(H, A + .3); out["shift_0_3"] = {"sd": float(g.std()), "mean_gap": float(g.mean()), "mean_gap_without_shift": float(G.mean())}

    # 並びの中の場所（25番ずつ）
    pos = [{"from": i + 1, "to": i + 25, "sd": float(G[:, i:i + 25].std()), "mean_gap": float(G[:, i:i + 25].mean()),
            "size": float(np.sqrt((G[:, i:i + 25] ** 2).mean()))} for i in range(0, 1000, 25)]
    out["by_position"] = pos; write(DATA / "by_position.csv", pos)
    write(DATA / "lot1_sorted.csv", [{"rank": i + 1, "hole": float(x), "shaft": float(y)} for i, (x, y) in enumerate(zip(np.sort(H[0]), np.sort(A[0])))])

    out["remake"] = []
    for sd in REMAKES:
        h, a = make_field(sd); out["remake"].append({"seed": sd, "sd": float(in_order(h, a).std()), "same_spread": float(in_order(h, a / SD_SHAFT).std()),
                                                     "sd_parts50": float(in_order(h.reshape(-1, 50), a.reshape(-1, 50)).std())})
    json.dump(out, open(RES / "a3283_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図
    b = out["by_parts"]; x = np.arange(len(SIZES))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [r["sd"] for r in b], color=PURPLE, marker="o", label="軸の散らばり1.3（数えた値）")
    ax.plot(x, [r["same_spread"] for r in b], color=PURPLE, marker="s", mfc="white", ls="--", label="軸の散らばり1.0（数えた値）")
    ax.axhline(.3, color=GRAY, lw=1.6, label="散らばりの差からの見込み 0.3"); ax.axhline(0, color=GRAY, lw=1.6, ls=":", label="散らばりの差からの見込み 0")
    for i, r in enumerate(b):
        ax.text(i, r["sd"] + .03, f"{r['sd']:.3f}", ha="center", fontsize=9); ax.text(i, r["same_spread"] - .065, f"{r['same_spread']:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{n:,}個" for n in SIZES]); ax.set(xlabel="1度に組む数（穴と軸それぞれ）", ylabel="すき間の散らばり", ylim=(-.03, .92))
    ax.legend(frameon=False, loc="upper left", fontsize=9); ax.set_title("1度に組む数が少ないほど、差0.3の見込みから離れる"); save(fig, "a3283_by_parts.png", SRC)

    b = [r for r in out["by_spread"]]; fig, ax = plt.subplots(figsize=(8, 4.5))
    for n, ls, mk in ((1000, "-", "o"), (50, "--", "s")):
        z = [r for r in b if r["parts"] == n]; ax.plot([r["sd_shaft"] for r in z], [r["sd"] for r in z], color=PURPLE, ls=ls, marker=mk, mfc=PURPLE if n == 1000 else "white", label=f"{n:,}個ずつ（数えた値）")
    q = [.8, 1, 2]; ax.plot(q, [abs(v - 1) for v in q], color=GRAY, lw=1.6, label="散らばりの差からの見込み")
    ax.set(xlabel="軸の散らばり（穴は1.0）", ylabel="すき間の散らばり", ylim=(0, 1.15)); ax.legend(frameon=False, loc="upper left")
    ax.set_title("散らばりが近いほど、見込みとのずれが目立つ"); save(fig, "a3283_by_spread.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.3)); m = [(r["from"] + r["to"]) / 2 for r in pos]
    ax.bar(m, [r["size"] for r in pos], width=20, color=PURPLE); ax.set(xlabel="並べた順位（小さい方から。25番ずつ）", ylabel="すき間の大きさ（2乗の平均の平方根）", xlim=(0, 1001), ylim=(0, .85))
    ax.set_title("すき間が大きいのは、並びの両端"); save(fig, "a3283_by_position.png", SRC + "。1,000個ずつ、軸の散らばり1.3")


if __name__ == "__main__":
    main()
