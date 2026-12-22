"""2818 良さそうな順に読んで見込みのない枝を捨てると、深さ5で調べる局面の数は全部読むときの何分の1になり、手の並べ方が悪いと何分の1にとどまるのか？（先読みの深さ）

選べる手20の盤で、深さ2の相手どうしで20手進めた局面を読む。読む順は、先頭のコマの点の大きい順（良い順）・
小さい順（悪い順）・でたらめの3通り。捨て方は手を変えない捨て方だけ（捨てる差0点）。
「何分の1」＝全部読むときの局面の数（式：3,368,420）÷調べた局面の数の平均。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (Boards, positions, prune_read, read_moves, full_count, field_check, FIELD_EXPECTED,
                    B_COUNT, PLIES, SIGMA, US_PER_POS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN)

SRC = "出典：作成者が置いた架空の盤のゲーム（記事2818、選べる手20、20手進めた局面）"
T = 20
JP = {"good": "良い順", "random": "でたらめ", "bad": "悪い順"}


def full_values(bd, tk, d, sigma):
    """全部読んだ手ごとの値（20枚ずつ）"""
    n = len(tk)
    return np.concatenate([read_moves(bd, tk[s:s + 20], d, 0, sigma, PLIES - T, sel=np.arange(s, min(s + 20, n)))
                           for s in range(0, n, 20)])


def run(bd, tk, d, order, idx, sigma=SIGMA, rng=None):
    r = [prune_read(bd, i, tk[i], d, sigma=sigma, order=order, rng=rng) for i in idx]
    return np.array([x[2] for x in r]), np.array([x[0] for x in r]), np.array([x[1] for x in r])


def summ(c, d):
    f = full_count(B_COUNT, d)
    return {"positions_read": len(c), "mean": float(c.mean()), "min": int(c.min()), "max": int(c.max()),
            "one_in": float(f / c.mean()), "pct_of_full": float(100 * c.mean() / f), "sec_mean": float(c.mean() * US_PER_POS / 1e6)}


def main():
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    bd = Boards(2818, 100, B_COUNT)
    tk = positions(bd, T, 2)
    full = {d: full_values(bd, tk, d, SIGMA) for d in (3, 4, 5)}

    def same(q, idx, a, v):
        q = q[idx]
        return int((q.argmax(1) == a).sum()), float(np.abs(q.max(1) - v).max())

    def best_value(q, idx, a):
        """選んだ手の値が、全部読んだときのいちばん良い値と同じ局面の数（同じ値の別の手も数える）"""
        q = q[idx]
        return int((q.max(1) - q[np.arange(len(idx)), a] <= 1e-3).sum())

    # ---- 主な値：深さ5 ----
    rng = np.random.default_rng([2818, 1])
    counts, picks, main_ = {}, {}, {}
    for od, n in (("good", 100), ("random", 20), ("bad", 10)):
        idx = np.arange(n)
        c, a, v = run(bd, tk, 5, od, idx, rng=rng)
        counts[od], picks[od] = c, a
        s, gap = same(full[5], idx, a, v)
        main_[od] = {**summ(c, 5), "same_move_as_full": s, "best_value_as_full": best_value(full[5], idx, a), "max_value_gap": gap}
        print(od, main_[od], flush=True)
    f5 = full_count(B_COUNT, 5)
    ideal = B_COUNT ** 3 + B_COUNT ** 2 - 1
    out["main"] = {"full": f5, "full_sec": f5 * US_PER_POS / 1e6, **main_,
                   "bad_over_good": main_["bad"]["mean"] / main_["good"]["mean"],
                   "ideal_last_move_positions": ideal, "ideal_last_move_one_in": B_COUNT ** 5 / ideal}
    out["same10"] = {od: summ(counts[od][:10], 5) for od in counts}
    out["same10"]["order_good_lt_random_lt_bad"] = int(((counts["good"][:10] < counts["random"][:10]) & (counts["random"][:10] < counts["bad"][:10])).sum())

    # ---- 確かめ：深さ3・4、誤差0・4点（同じ先頭の10局面、3つの並べ方） ----
    rob = []
    rng2 = np.random.default_rng([2818, 2])
    idx = np.arange(10)
    for d, sg in ((3, 2.0), (4, 0.0), (4, 2.0), (4, 4.0)):
        q = full[d][:10] if sg == SIGMA else full_values(bd, tk[:10], d, sg)
        for od in ("good", "random", "bad"):
            c, a, v = run(bd, tk, d, od, idx, sg, rng2)
            s, gap = same(q, idx, a, v)
            rob.append({"depth": d, "error_sd": sg, "order": od, "full": full_count(B_COUNT, d), "mean": float(c.mean()),
                        "one_in": float(full_count(B_COUNT, d) / c.mean()), "same_move": s, "best_value": best_value(q, idx, a), "max_value_gap": gap})
    for od in ("good", "random", "bad"):
        rob.append({"depth": 5, "error_sd": 2.0, "order": od, "full": f5, "mean": out["same10"][od]["mean"],
                    "one_in": out["same10"][od]["one_in"], "same_move": int((full[5][:10].argmax(1) == picks[od][:10]).sum()),
                    "best_value": best_value(full[5], idx, picks[od][:10]),
                    "max_value_gap": main_[od]["max_value_gap"]})
    for sg in (0.0, 4.0):
        c, a, v = run(bd, tk, 5, "good", idx, sg)
        q = full_values(bd, tk[:10], 5, sg)
        s, gap = same(q, idx, a, v)
        rob.append({"depth": 5, "error_sd": sg, "order": "good", "full": f5, "mean": float(c.mean()), "one_in": float(f5 / c.mean()),
                    "same_move": s, "best_value": best_value(q, idx, a), "max_value_gap": gap})
    for r in rob:
        print(r, flush=True)
    out["robust_same10"] = rob

    with open(RES / "a2818_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0]); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "counts_depth5.csv", "w", encoding="utf-8") as f:
        f.write("position,good,random,bad\n")
        for i in range(100):
            f.write(f"{i + 1}," + ",".join(str(counts[o][i]) if i < len(counts[o]) else "" for o in ("good", "random", "bad")) + "\n")

    # ---- 図1：平均の局面の数（対数） ----
    names = ["全部読む（式）", "悪い順", "でたらめ", "良い順"]
    vals = [f5, main_["bad"]["mean"], main_["random"]["mean"], main_["good"]["mean"]]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    y = np.arange(4)[::-1]
    ax.scatter(vals, y, s=110, color=[GRAY, ORANGE, GREEN, BLUE], zorder=2)
    ax.hlines(y, 3e3, 6e6, color="#e4e3df", lw=1, zorder=1)
    for v, yy, k in zip(vals, y, (None, "bad", "random", "good")):
        t = f"{v:,.0f}局面" if k is None else f"{v:,.2f}局面（{main_[k]['one_in']:.4f}分の1）"
        ax.text(v, yy + 0.2, t, ha="right" if v > 1e6 else "left", va="bottom", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xlim(3e3, 6e6); ax.set_ylim(-0.5, 3.7); ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("深さ5で調べる局面の数の平均（1目盛りで10倍）")
    ax.set_title("同じ手を選ぶのに、並べ方で調べる数が大きく違う", fontsize=12)
    save(fig, "a2818_mean_counts.png", SRC, y=-0.03)

    # ---- 図2：同じ10局面 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(1, 11)
    for od, col in (("bad", ORANGE), ("random", GREEN), ("good", BLUE)):
        ax.plot(x, counts[od][:10], "o-", color=col, label=JP[od], lw=1.2)
    ax.axhline(f5, color=GRAY, lw=1.2, ls="--"); ax.text(10.4, f5 * 1.1, "全部読む 3,368,420", color="#6b6a66", fontsize=9, ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_ylim(5e3, 1.2e7); ax.set_xticks(x); ax.set_xlim(0.6, 10.5)
    ax.set_xlabel("局面の番号（先頭の10局面）"); ax.set_ylabel("深さ5で調べた局面の数（1目盛りで10倍）")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("10局面とも、良い順・でたらめ・悪い順の順に少ない", fontsize=12)
    assert out["same10"]["order_good_lt_random_lt_bad"] == 10
    save(fig, "a2818_same10.png", SRC)

    # ---- 図3：深さごとの「何分の1」 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (od, col) in enumerate((("good", BLUE), ("random", GREEN), ("bad", ORANGE))):
        v = [next(r["one_in"] for r in rob if r["depth"] == d and r["error_sd"] == 2.0 and r["order"] == od) for d in (3, 4, 5)]
        xx = np.arange(3) + (k - 1) * 0.26
        ax.bar(xx, v, width=0.24, color=col, label=JP[od])
        for a, b in zip(xx, v):
            ax.text(a, b + 4, f"{b:.4g}" if b >= 100 else f"{b:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["深さ3", "深さ4", "深さ5"]); ax.set_ylabel("全部読むときの何分の1か（分母）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("深く読むほど、並べ方の差が開く（同じ10局面の平均）", fontsize=12)
    save(fig, "a2818_one_in_by_depth.png", SRC)


if __name__ == "__main__":
    main()
