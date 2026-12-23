"""3281 残った部品を次の1,000個ずつへ持ちこすと、10回くり返した後の残りは1回分の何倍になり、使い切れるのか、たまり続けるのか？（部品の相手選び）

共通の場（場の種3273）の4,000回を、続けて10回ずつ400続きに分ける。残った穴と軸を同じ番号の組に置いておき、
次の1,000個ずつと合わせて組めるだけ組む。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, counts, pair_up, left_pct, left_formula, share_in, mean_band, boot_band,
                    field_check, rounded, FIELD_EXPECTED, PARTS, SD_HOLE, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)
ROUNDS = 10


def differ(H, A, ch, ca):
    """回×組の、穴の個数−軸の個数"""
    g = len(ch) + 1
    return counts(by_cuts(H, ch), g).astype(int) - counts(by_cuts(A, ca), g)


def carried(d, rounds=ROUNDS):
    """持ちこしたときの、r 回目の後に残る穴の数［続き×回］。組の中では組めるだけ組む"""
    return np.maximum(np.cumsum(d.reshape(-1, rounds, d.shape[1]), 1), 0).sum(2)


def alone(d, rounds=ROUNDS):
    """持ちこさないときの、1回ごとの残る穴の数［続き×回］"""
    return np.maximum(d, 0).sum(1).reshape(-1, rounds)


def ratio(d):
    """10回後の残り÷1回分（幅は続きを選び直す）"""
    return boot_band(lambda a, b: a / b, carried(d)[:, -1], alone(d).mean(1))


def by_hand(d):
    """1回ずつ組んで残りを置いておく素朴な数え方（照らし合わせ用）"""
    out = []
    for s in d.reshape(-1, ROUNDS, d.shape[1]):
        have = [0] * d.shape[1]
        for t in s:
            have = [h + int(x) for h, x in zip(have, t)]
        out.append(sum(max(h, 0) for h in have))
    return np.array(out)


def chance_only(ch, rounds):
    """散らばりが同じとき（組に入る割合が穴と軸で同じ）の残りの見込み（式）：√(2×個数×回数×割合×(1−割合))÷√(2×円周率)の合計"""
    p = share_in(ch, SD_HOLE); return float(np.sqrt(2 * PARTS * rounds * p * (1 - p) / (2 * math.pi)).sum())


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, A = make_field(); c = even_cuts(); d = differ(H, A, c, c); L, S = carried(d), alone(d)
    P = pair_up(H, A, by_cuts(H, c), by_cuts(A, c)); assert np.allclose(left_pct(P) * 10, S.ravel())
    assert np.array_equal(by_hand(d), L[:, -1])
    end = d.reshape(-1, ROUNDS, 5).sum(1)
    out["main"] = {"one_lot": mean_band(S.ravel()), "after10": mean_band(L[:, -1]), "ratio": ratio(d),
                   "after10_without_carry": mean_band(S.sum(1)), "saved_by_carry": mean_band(S.sum(1) - L[:, -1]),
                   "after10_low5_high95": np.quantile(L[:, -1], [.05, .95]).tolist(),
                   "formula_per_lot": left_formula(5) * PARTS / 100, "formula_after10": left_formula(5) * PARTS / 10,
                   "runs_that_never_fell_pct": float(100 * (np.diff(L, axis=1) > 0).all(1).mean()),
                   "holes_left_by_group": np.maximum(end, 0).mean(0).tolist(), "shafts_left_by_group": np.maximum(-end, 0).mean(0).tolist()}

    rounds = [{"round": r + 1, "carried": mean_band(L[:, r])[0], "carried_low": mean_band(L[:, r])[1], "carried_high": mean_band(L[:, r])[2],
               "formula": left_formula(5) * 10 * (r + 1), "without_carry": float(S[:, :r + 1].sum(1).mean())} for r in range(ROUNDS)]
    write(RES / "by_round.csv", rounds); out["by_round"] = rounds

    # 軸の散らばりを変える
    out["by_spread"], long = [], []
    for q in (1.0, 1.1, 1.2, 1.3):
        dq = d if q == SD_SHAFT else differ(H, A / SD_SHAFT * q, c, c); K, one = carried(dq), alone(dq); step = np.diff(K, axis=1)
        out["by_spread"].append({"sd_shaft": q, "one_lot": mean_band(one.ravel()), "after10": mean_band(K[:, -1]), "ratio": ratio(dq),
                                 "formula_per_lot": left_formula(5, sd_shaft=q) * 10, "rounds": K.mean(0).tolist(),
                                 "share_of_parts_pct": float(K[:, -1].mean() / (PARTS * ROUNDS) * 100),
                                 "share_one_lot_pct": float(one.mean() / PARTS * 100),
                                 "steps_that_fell_pct": float(100 * (step < 0).mean())})
        K40 = carried(dq, 40)
        long += [{"sd_shaft": q, "round": r, "carried": mean_band(K40[:, r - 1])[0], "low": mean_band(K40[:, r - 1])[1],
                  "high": mean_band(K40[:, r - 1])[2], "share_of_parts_pct": float(K40[:, r - 1].mean() / (PARTS * r) * 100)} for r in (1, 10, 20, 30, 40)]
    out["forty_rounds"] = long; write(RES / "forty_rounds.csv", long)
    out["chance_only_formula"] = {str(r): chance_only(c, r) for r in (1, 10, 40)}
    write(RES / "by_spread.csv", [{"sd_shaft": x["sd_shaft"], "round": r + 1, "carried": v} for x in out["by_spread"] for r, v in enumerate(x["rounds"])])

    # 区切りの置き方を変える
    rows = []

    def add(name, dd, f):
        K = carried(dd); a, o, r = mean_band(K[:, -1]), mean_band(alone(dd).ravel()), ratio(dd)
        rows.append({"setting": name, "one_lot": o[0], "after10": a[0], "after10_low": a[1], "after10_high": a[2],
                     "ratio": r[0], "ratio_low": r[1], "ratio_high": r[2], "formula_per_lot": f})
    for g in (3, 5, 10):
        add(f"±2を{g}等分", d if g == 5 else differ(H, A, even_cuts(g), even_cuts(g)), left_formula(g) * 10)
    for T in (1.5, 3.0, 4.0):
        add(f"±{T:g}を5等分", differ(H, A, even_cuts(5, T), even_cuts(5, T)), left_formula(5, T) * 10)
    q = np.arange(1, 5) / 5
    add("長い記録で決めた等しい個数の5組", differ(H, A, np.quantile(H, q), np.quantile(A, q)), 0.0)
    out["by_setting"] = rows; write(RES / "by_setting.csv", rows)

    out["remake"] = []
    for s in REMAKES:
        h, a = make_field(s); e = differ(h, a, c, c); e0 = differ(h, a / SD_SHAFT, c, c)
        out["remake"].append({"seed": s, "one_lot": float(alone(e).mean()), "after10": float(carried(e)[:, -1].mean()), "ratio": ratio(e)[0], "ratio_spread_1_0": ratio(e0)[0]})
    json.dump(out, open(RES / "a3281_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(DATA / "runs_after10.csv", [{"run": i + 1, "after10": int(L[i, -1]), "sum_without_carry": int(S[i].sum())} for i in range(len(L))])

    # 図
    x = np.arange(1, ROUNDS + 1); note = SRC + "。400続きの平均"
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x, L.mean(0), color="white", edgecolor=BLUE, lw=1.6, width=.62, label="持ちこした残り（数えた値）")
    ax.plot(x, [r["formula"] for r in rounds], color=GRAY, ls="none", marker="D", ms=6, label="式：1回に125.8278個ずつ")
    for i, v in enumerate(L.mean(0)): ax.text(i + 1, v + 34, f"{v:,.0f}", ha="center", fontsize=9)
    ax.set(xticks=x, xlabel="くり返した回数", ylabel="残っている穴（個）", ylim=(0, 1450)); ax.legend(frameon=False, loc="upper left")
    ax.set_title("軸の散らばりが1.3なら、残りはほぼ式どおりにたまる"); save(fig, "a3281_by_round.png", note + "。±2を等分した5組")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for r, (ls, mk) in zip(out["by_spread"], ((":", "s"), ("-.", "^"), ("--", "D"), ("-", "o"))):
        ax.plot(x, r["rounds"], color=BLUE, ls=ls, marker=mk, ms=5, label=f"軸の散らばり{r['sd_shaft']}"); ax.text(10.2, r["rounds"][-1], f"1回分の{r['ratio'][0]:.2f}倍", va="center", fontsize=9)
    ax.set(xticks=x, xlabel="くり返した回数", ylabel="残っている穴（個）", ylim=(0, 1350), xlim=(.7, 12)); ax.legend(frameon=False, loc="upper left")
    ax.set_title("軸の散らばりが穴と同じ1.0に近いほど、たまり方は鈍る"); save(fig, "a3281_by_spread.png", note + "。穴の散らばりは1.0")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = [(f"±2を5等分・軸の散らばり{r['sd_shaft']}", r["ratio"], BLUE) for r in out["by_spread"][::-1]] + [(r["setting"], (r["ratio"], r["ratio_low"], r["ratio_high"]), ORANGE if "個数" in r["setting"] else BLUE) for r in rows if r["setting"] != "±2を5等分"]
    y = np.arange(len(bars))[::-1]
    ax.barh(y, [b[1][0] for b in bars], color="white", edgecolor=[b[2] for b in bars], lw=1.6, height=.6)
    for yy, (_, b, _c) in zip(y, bars):
        ax.plot(b[1:], [yy, yy], color=INK, lw=1.4); ax.text(10.2 if b[0] > 5 else max(b) + .15, yy, f"{b[0]:.2f}倍", va="center", fontsize=9)
    ax.axvline(math.sqrt(10), color=GRAY, ls=":", label="√10倍（偶然の食い違いだけのとき）"); ax.axvline(10, color=GRAY, ls="--", label="10倍（毎回同じだけたまるとき）")
    ax.set_yticks(y, [b[0] for b in bars], fontsize=9); ax.set(xlabel="10回後の残り÷1回分の残り（倍）", xlim=(0, 11.6)); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2)
    ax.set_title("何倍たまるかは、散らばりと区切りの置き方で変わる"); save(fig, "a3281_by_setting.png", note + "。軸の散らばりを書いていない棒は1.3", y=-.12)


if __name__ == "__main__":
    main()
