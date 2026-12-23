"""3194 枠の1割だけが高さ800の長い枠だと、いちばん低い列へ入れる決まりでも、列の差は何倍に広がるのか（段違いに並べる画面）

100枚の並びからちょうど10枚をでたらめに選んで高さを800に置きかえ、列の差を元の並びと比べる。
最後の長い枠の後ろに残る枚数ごと、長い枠の置き場所・高さ・枚数、列の数、決まりを変えた場合も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stack, gap, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    PLACE, FIELD_EXPECTED, COLS, SETS, FRAMES, FRAMES_MAX, DATA, RES, BLUE, ORANGE, GREEN, INK)

NO = 3194
LONG, TALL = 10, 800                                   # 長い枠の枚数と高さ
SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189、長い枠を選ぶ種 3194）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), min(100 * t[2], 100.0)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: float(m[0]), name + "_lo": float(m[1]), name + "_hi": float(m[2])}


def times(b, a):
    """平均どうしの比 b÷a と幅（並びを選び直した引き直し）"""
    return boot_band(lambda x, y: x / y, b, a)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else "" if r[k] is None else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def pick(k=LONG, n=FRAMES, seed=NO, sets=SETS):
    """並びごとに、でたらめに選んだちょうど k 枚［並び×枠］。乱数の値の小さい方から k 枚"""
    u = np.random.default_rng(seed).random((sets, FRAMES_MAX))[:, :n]
    return np.argsort(np.argsort(u, 1), 1) < k


def gaps(H, L, tall=TALL, rule="low", c=COLS):
    """元の並びと、L の枠を長くした並びの列の差"""
    G = np.where(L, tall, H); return gap(stack(H, PLACE[rule](H, c), c)[1]), gap(stack(G, PLACE[rule](G, c), c)[1])


def line(H, L, **k):
    a, b = gaps(H, L, **k); return {**flat("gap_before", mean_band(a)), **flat("gap_after", mean_band(b)), **flat("times", times(b, a)), **flat("wider_pct", pct(mean_band(b > a)))}


def main():
    out = {"field_check": check_field()}; H = make_field(); L = pick(); a, b = gaps(H, L)
    # ---- 主な値 ----
    out["main"] = {**line(H, L), **{f"{n}_{w}": int(q_inv(v, q)) for w, v in (("before", a), ("after", b)) for n, q in (("p10", .1), ("median", .5), ("p90", .9))},
                   "long_per_set": [int(L.sum(1).min()), int(L.sum(1).max())], "max_after": int(b.max()), **flat("over_tall_half_pct", pct(mean_band(b > 400))), **flat("over_tall_half_before_pct", pct(mean_band(a > 400)))}
    # ---- 最後の長い枠の後ろに残る枚数ごと ----
    rest = FRAMES - 1 - np.where(L, np.arange(FRAMES), -1).max(1); tail = []
    for lo, hi, name in ((0, 0, "0枚"), (1, 2, "1〜2枚"), (3, 5, "3〜5枚"), (6, 10, "6〜10枚"), (11, 20, "11〜20枚"), (21, 99, "21枚以上")):
        i = (rest >= lo) & (rest <= hi); tail.append({"rest": name, "sets_pct": float(100 * i.mean()), **flat("gap_before", mean_band(a[i])), **flat("gap_after", mean_band(b[i])), "p10": int(q_inv(b[i], .1)), "p90": int(q_inv(b[i], .9))})
    near = rest <= 5; out["near_end"] = {"sets_pct": float(100 * near.mean()), "share_of_widening_pct": float(100 * (b - a)[near].sum() / (b - a).sum())}
    # ---- 長い枠の置き場所・高さ・枚数 ----
    head = np.zeros_like(L); head[:, :LONG] = True
    place = [{"place": n, **line(H, w)} for n, w in (("最初の10枚", head), ("でたらめな10枚（主）", L), ("最後の10枚", head[:, ::-1]))]
    tall = [{"tall": z, **line(H, L, tall=z)} for z in (400, 500, 600, 800, 1200)]; count = [{"long": k, **line(H, pick(k))} for k in (1, 5, 10, 20)]
    # ---- 決まり・置き方 ----
    rule = [{"rule": n, **line(H, L, rule=k)} for k, n in (("turn", "順番に入れる"), ("low", "いちばん低い列へ入れる"), ("small", "差を小さくする"))]
    rob = [{"setting": "主な場（3列・100枚に10枚）", **line(H, L)}, {"setting": "30枚に3枚", **line(H[:, :30], pick(3, 30))}, {"setting": "10枚に1枚", **line(H[:, :10], pick(1, 10))}]
    rob += [{"setting": f"{c}列", **line(H, L, c=c)} for c in (2, 4, 6)] + [{"setting": "低い枠が多い", **line(make_field(bend=2.0), L)}]
    remake = [{"seed": s, "long_seed": NO * 100 + i, **line(make_field(s), pick(seed=NO * 100 + i))} for i, s in enumerate(REMAKE, 1)]
    out.update(by_rest=tail, by_place=place, by_tall=tall, by_count=count, by_rule=rule, robust=rob, remake=remake); dump(out, "a3194_main.json")
    for n, v in (("by_rest", tail), ("by_place", place), ("by_tall", tall), ("by_count", count), ("by_rule", rule), ("robust", rob), ("remake", remake)): write_csv(RES / f"{n}.csv", v)
    write_csv(DATA / "sets_gap.csv", [{"set": i + 1, "gap_before": int(a[i]), "gap_after": int(b[i]), "frames_after_last_long": int(rest[i])} for i in range(SETS)])

    # ---- 図1：最後の長い枠の後ろに残る枚数ごと ----
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); t = np.arange(len(tail))
    ax.bar(t - .2, [r["gap_before"] for r in tail], width=.36, color="white", edgecolor=BLUE, lw=1.5, yerr=err(tail, "gap_before"), ecolor=INK, error_kw={"elinewidth": 1}, label="元の並び")
    ax.bar(t + .2, [r["gap_after"] for r in tail], width=.36, color=BLUE, edgecolor=BLUE, lw=1.5, yerr=err(tail, "gap_after"), ecolor=INK, error_kw={"elinewidth": 1}, label="10枚を高さ800にした並び")
    for i, r in enumerate(tail):
        for s, k in ((-.2, "gap_before"), (.2, "gap_after")): ax.text(i + s, r[k + "_hi"] + 10, show(r[k], 0), ha="center", fontsize=9.5)
    ax.set_xticks(t); ax.set_xticklabels([f"{r['rest']}\n（並びの{show(r['sets_pct'])}%）" for r in tail], fontsize=9.5); ax.set_ylim(0, 800); ax.set_xlabel("最後の長い枠の後ろに残る枚数"); ax.set_ylabel("列の差の平均"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("広がるのは、長い枠が終わりの近くに来た並び", fontsize=12.5)
    save(fig, "a3194_by_rest.png", SRC + "いちばん低い列へ入れる決まり、3列・100枚。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：並びごとの列の差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); bins = np.arange(0, 1001, 25); w = np.full(SETS, 100 / SETS)
    ax.hist(b, bins=bins, weights=w, color=BLUE, label="10枚を高さ800にした並び"); v = np.histogram(a, bins=np.arange(0, 426, 25))[0] * 100 / SETS
    for c, lw in ((INK, 3.4), ("white", 1.5)): ax.stairs(v[:16], np.arange(0, 401, 25), color=c, lw=lw)
    m = out["main"]
    for x, y, s in ((m["gap_before"], 11.6, f"元の平均 {show(m['gap_before'])}"), (m["gap_after"], 9.2, f"長い枠があるときの平均 {show(m['gap_after'])}")): ax.plot([x, x], [0, y], color=INK, ls=":", lw=1.4); ax.text(x + 8, y - .25, s, fontsize=10)
    ax.text(m["p90_after"], 2.6, f"長い枠があるときの90%点 {m['p90_after']}", fontsize=10, ha="center"); ax.annotate("", (m["p90_after"], .9), xytext=(m["p90_after"], 2.5), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.bar(0, 0, color="white", edgecolor=INK, label="元の並び（黒い縁の白い線）"); ax.set_xlim(0, 850); ax.set_ylim(0, 12.5); ax.set_xlabel("列の差（25きざみ）"); ax.set_ylabel("並びの割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("長い枠をまぜると、列の差が400を超える並びが4分の1ほどできる", fontsize=12.5)
    save(fig, "a3194_spread.png", SRC + "いちばん低い列へ入れる決まり、3列・100枚の並び20,000通り")

    # ---- 図3：決まりごと ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (r, c) in enumerate(zip(rule, (ORANGE, BLUE, GREEN))):
        for s, k, f in ((-.2, "gap_before", "white"), (.2, "gap_after", c)):
            ax.bar(i + s, r[k], width=.36, color=f, edgecolor=c, lw=1.5, yerr=[[r[k] - r[k + "_lo"]], [r[k + "_hi"] - r[k]]], ecolor=INK, error_kw={"elinewidth": 1}); ax.text(i + s, r[k + "_hi"] + 25, show(r[k]), ha="center", fontsize=9.5)
        ax.text(i, max(r["gap_after_hi"], r["gap_before_hi"]) + 135, f"{show(r['times'], 2)}倍", ha="center", fontsize=11.5)
    ax.bar(0, 0, color="white", edgecolor=INK, label="白抜き：元の並び"); ax.bar(0, 0, color=INK, label="塗り：10枚を高さ800にした並び"); ax.set_xticks(range(3)); ax.set_xticklabels([r["rule"] for r in rule]); ax.set_ylim(0, 2200); ax.set_ylabel("列の差の平均"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("全部の枠を見てから割り当てる決まりでは、この場ではほとんど広がらない", fontsize=12.5)
    save(fig, "a3194_by_rule.png", SRC + "3列・100枚の並び20,000通り。細い線は値の幅（±1.96×標準誤差）")


if __name__ == "__main__":
    main()
