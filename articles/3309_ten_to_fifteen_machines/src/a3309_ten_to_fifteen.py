"""3309 1人の受け持ちを10台から15台へ5割増やすと、動いている台の数は何割増えるのか？（機械の受け持ち）

動いている台の数＝台の数×動く割合。式の値と、同じ機械・同じ回の乱数で数えた値を並べる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の機械の持ち場（乱数の種 3309）"
REMAKE = tuple(330901 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


PAIRS = ((2, 3), (4, 6), (6, 9), (8, 12), (10, 15), (12, 18), (20, 30))    # どれも5割増


def moving(n, **k):
    """式：動いている台の数の平均"""
    return by_formula(n, **k)["up"] * n / 100


def gain(a, b, ua, ub):
    """数えた値：a 台から b 台で、動いている台の数が何%増えるか（ua・ub は回ごとの動く割合）"""
    return boot_band(lambda x, y: 100 * (b * y / (a * x) - 1), ua, ub)


def main():
    out = {"field_check": checked()}
    # ---- 主な場 ----
    T, R = make_field(30)
    U = {n: running_pct(watch(T[:n], R[:n])) for n in sorted({x for p in PAIRS for x in p} | {1, 5})}
    W = {n: watch(T[:n], R[:n]) for n in (10, 15)}
    out["main"] = {"moving_10": mean_band(U[10] / 10), "moving_15": mean_band(U[15] * .15), "gain_pct": gain(10, 15, U[10], U[15]),
                   "formula_10": moving(10), "formula_15": moving(15), "formula_gain_pct": 100 * (moving(15) / moving(10) - 1),
                   "busy_10": mean_band(busy_pct(W[10])), "busy_15": mean_band(busy_pct(W[15])),
                   "formula_busy_10": by_formula(10)["busy"], "formula_busy_15": by_formula(15)["busy"],
                   "wait_10": boot_band(lambda a, b: a / b, *waits(W[10])), "wait_15": boot_band(lambda a, b: a / b, *waits(W[15])),
                   "formula_wait_10": by_formula(10)["wait"], "formula_wait_15": by_formula(15)["wait"]}
    # ---- 同じ5割増で、もとの台の数を変える ----
    pairs = []
    for a, b in PAIRS:
        g = gain(a, b, U[a], U[b])
        pairs.append({"from": a, "to": b, "formula_from": moving(a), "formula_to": moving(b), "formula_gain_pct": 100 * (moving(b) / moving(a) - 1),
                      "counted_gain_pct": g[0], "low": g[1], "high": g[2]})
    # ---- 10→15台で、直す時間と形を変える ----
    ways = [{"way": f"直す時間 平均{x}分", "kind": "式", "gain_pct": 100 * (moving(15, fix=float(x)) / moving(10, fix=float(x)) - 1), "low": "", "high": ""} for x in (2, 3, 4, 6, 9, 12)]
    for nm, sh in (("直す時間 いつも6分", "always"), ("直す時間 2分と22分", "two_kinds")):
        ways.append({"way": nm, "kind": "式", "gain_pct": 100 * (moving(15, shape=sh) / moving(10, shape=sh) - 1), "low": "", "high": ""})
    for nm, sh in (("動く時間 30〜90分のどこも同じ", even_half), ("動く時間 いつも60分", always)):
        T, R = make_field(15, run_shape=sh)
        g = gain(10, 15, running_pct(watch(T[:10], R[:10])), running_pct(watch(T, R)))
        ways.append({"way": nm, "kind": "数えた値", "gain_pct": g[0], "low": g[1], "high": g[2]})
    # ---- 1台ずつ足す ----
    steps = [{"machines": n, "moving": moving(n), "added_by_last": moving(n) - (moving(n - 1) if n > 1 else 0.0),
              "busy_pct": by_formula(n)["busy"]} for n in range(1, 31)]
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        T, R = make_field(15, seed=s); a, b = running_pct(watch(T[:10], R[:10])), running_pct(watch(T, R)); g = gain(10, 15, a, b)
        remake.append({"seed": s, "moving_10": float(a.mean() / 10), "moving_15": float(b.mean() * .15), "gain_pct": g[0], "low": g[1], "high": g[2]})
    out |= {"pairs": pairs, "ways": ways, "steps": steps, "remake": remake}
    json.dump(out, open(RES / "a3309_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "same_half_more.csv", pairs); write_csv(RES / "ways.csv", ways); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "moving_by_count.csv", steps)

    # ---- 図1：台の数と、動いている台の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = [s["machines"] for s in steps]
    ax.plot([0, 12.2], [0, 12.2 * steps[0]["moving"]], color=INK, lw=1, ls=":", label="1台のときの割合のまま増えた場合")
    ax.axhline(10, color=INK, lw=1, ls="--"); ax.text(30.3, 10.12, "60分÷6分＝10台", ha="right", va="bottom", fontsize=9)
    ax.plot(x, [s["moving"] for s in steps], color=GRAY, lw=2.2, label="式の値")
    n = sorted(U); ax.plot(n, [U[k].mean() * k / 100 for k in n], "o", color=BLUE, ms=6, label="数えた値")
    m = out["main"]
    ax.annotate(f"10台を受け持つ：{round_half_up(m['moving_10'][0], 2):.2f}台", (10, m["moving_10"][0]), (11.2, 6.4), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.annotate(f"15台を受け持つ：{round_half_up(m['moving_15'][0], 2):.2f}台", (15, m["moving_15"][0]), (16.2, 8.2), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlim(0, 30.6); ax.set_ylim(0, 11.6); ax.set_xlabel("受け持つ台の数"); ax.set_ylabel("動いている台の数（平均）")
    ax.set_title("受け持つ台を増やしても、動いている台の数は10台を超えない"); ax.legend(loc="lower right", fontsize=9, frameon=False)
    save(fig, "a3309_moving_by_count.png", SRC + "。平均60分動き、平均6分で直る台", y=-.01)

    # ---- 図2：同じ5割増で、もとの台の数を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); p = np.arange(len(pairs)); w = .36
    ax.bar(p - w / 2, [r["formula_gain_pct"] for r in pairs], w, color=GRAY, label="式の値")
    ax.bar(p + w / 2, [r["counted_gain_pct"] for r in pairs], w, color=BLUE, label="数えた値（細い線は幅）")
    ax.errorbar(p + w / 2, [r["counted_gain_pct"] for r in pairs], yerr=[[r["counted_gain_pct"] - r["low"] for r in pairs], [r["high"] - r["counted_gain_pct"] for r in pairs]], fmt="none", ecolor=INK, lw=1, capsize=2)
    for i, r in enumerate(pairs):
        ax.text(i, max(r["formula_gain_pct"], r["high"]) + 1, f"{round_half_up(r['formula_gain_pct'], 1):.1f}%", ha="center", fontsize=9, zorder=5, bbox=dict(fc="white", ec="none", pad=1.2))
    ax.axhline(50, color=INK, lw=1, ls="--"); ax.text(6.5, 50.6, "台の数の増え（5割）", ha="right", va="bottom", fontsize=9)
    ax.set_xticks(p); ax.set_xticklabels([f"{r['from']}→{r['to']}台" for r in pairs]); ax.set_ylim(0, 57)
    ax.set_ylabel("動いている台の数の増え（%）"); ax.set_title("同じ5割増でも、もとの台の数で増え方は大きく違う"); ax.legend(loc="upper right", bbox_to_anchor=(1, .86), fontsize=9, frameon=False)
    save(fig, "a3309_same_half_more.png", SRC + "。棒の上の数字は式の値", y=-.01)

    # ---- 図3：10→15台で、直す時間を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); q = ways[::-1]
    for i, r in enumerate(q):
        c = r["kind"] == "数えた値"; ax.barh(i, r["gain_pct"], color=BLUE if c else GRAY, height=.62)
        if c: ax.errorbar(r["gain_pct"], i, xerr=[[r["gain_pct"] - r["low"]], [r["high"] - r["gain_pct"]]], fmt="none", ecolor=INK, lw=1, capsize=2)
        far = r["gain_pct"] > 44; ax.text(r["gain_pct"] + (-.9 if far else .9), i, f"{round_half_up(r['gain_pct'], 1):.1f}%", va="center", ha="right" if far else "left", color=INK, fontsize=9)
    ax.axvline(50, color=INK, lw=1, ls="--"); ax.text(49.6, len(q) - .35, "台の数の増え（5割）", ha="right", va="bottom", fontsize=9)
    ax.set_yticks(range(len(q))); ax.set_yticklabels([r["way"] for r in q], fontsize=9.5); ax.set_xlim(0, 56); ax.set_ylim(-.6, len(q) + .3)
    ax.bar(0, 0, color=GRAY, label="式の値"); ax.bar(0, 0, color=BLUE, label="数えた値"); ax.legend(loc="center", bbox_to_anchor=(.7, .32), fontsize=9, frameon=False)
    ax.set_xlabel("動いている台の数の増え（%）"); ax.set_title("10台→15台の増え方は、直す時間の長さで変わる")
    save(fig, "a3309_by_repair_time.png", SRC + "。変えていない時間は、動く時間 平均60分・直す時間 平均6分", y=-.01)


if __name__ == "__main__":
    main()
