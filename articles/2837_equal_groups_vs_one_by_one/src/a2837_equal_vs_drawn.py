"""2837 495組を同じ割合と見るのと、4つの数を1つずつ引いて問題を出すのとで、10を作れる問題の割合は何ポイント違うのか？

495組の単純な割合と、並びの数（1・4・6・12・24通り）で重みを付けた割合（6,561通りの引き方）を数え上げで比べる。
引いた値は、場の10,000問（場の種2829）と、100問の束1,000回（場面の種2837）だけ。
"""
import csv
import json
import time
from common import (make_field, values, field_check, FIELD_EXPECTED, q_inv, round_half_up, Counter, product, np, plt,
                    RES, DATA, save, BLUE, ORANGE, INK, LIGHT)

SEED = 2837
N_SETS, SET_SIZE = 1000, 100
SRC = "出典：作成者が置いた架空のデータ（記事2837）。1〜9の4つの数、足す・引く・掛ける・割る"
PATTERNS = [("1111", "全部違う"), ("211", "同じ2つが1組"), ("22", "同じ2つが2組"), ("31", "同じ3つ"), ("4", "4つとも同じ")]


def fmt(x, nd=2):
    """四捨五入（round half up）した文字"""
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pattern(g):
    return "".join(map(str, sorted(Counter(g).values(), reverse=True)))


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    F = make_field(); G, W = F["groups"], F["orders"]
    V = {g: values(g) for g in G}
    ok = {g: (10, 1) in V[g] for g in G}
    ng, nw = len(G), sum(W)
    a = sum(ok.values()); b = sum(w for g, w in zip(G, W) if ok[g])
    # 6,561通りを1つずつ並べて数えた値（重みを使わない別の道）
    table = [tuple(sorted(q)) for q in product(range(1, 10), repeat=4)]
    okt = np.array([ok[t] for t in table])
    assert int(okt.sum()) == b and len(table) == nw
    p = b / nw
    dr = np.array([ok[tuple(sorted(map(int, r)))] for r in F["draws"]])
    out["main"] = {"groups": ng, "groups_ok": a, "groups_pct": a / ng * 100, "draw_ways": nw, "draw_ways_ok": b,
                   "draw_ways_pct": p * 100, "diff_points": (p - a / ng) * 100, "direct_count_equal": True,
                   "field_draws": len(dr), "field_draws_ok": int(dr.sum()), "field_draws_pct": float(dr.mean() * 100),
                   "field_minus_exact_points": float((dr.mean() - p) * 100),
                   "field_sd_formula_points": float((p * (1 - p) / len(dr)) ** 0.5 * 100)}

    pats = []
    for k, name in PATTERNS:
        x = [(g, w) for g, w in zip(G, W) if pattern(g) == k]
        n, o, w1 = len(x), sum(ok[g] for g, _ in x), x[0][1]
        assert {w for _, w in x} == {w1}
        pats.append({"pattern": name, "orders_per_group": w1, "groups": n, "groups_ok": o, "ok_pct": o / n * 100,
                     "share_in_groups_pct": n / ng * 100, "draw_ways": n * w1, "share_in_draws_pct": n * w1 / nw * 100,
                     "contribution_points": (n * w1 / nw - n / ng) * o / n * 100})
    out["by_pattern"] = pats
    out["contribution_sum_points"] = sum(r["contribution_points"] for r in pats)

    tg = []
    for t in range(1, 31):
        x = sum((t, 1) in V[g] for g in G); y = sum(w for g, w in zip(G, W) if (t, 1) in V[g])
        tg.append({"target": t, "groups_ok": x, "groups_pct": x / ng * 100, "draw_ways_ok": y, "draw_ways_pct": y / nw * 100,
                   "diff_points": (y / nw - x / ng) * 100})
    d = [r["diff_points"] for r in tg]
    out["targets"] = {"min": tg[int(np.argmin(d))], "max": tg[int(np.argmax(d))], "n_drawn_higher": sum(v > 0 for v in d),
                      "check": [r for r in tg if r["target"] in (6, 10, 12, 20, 24, 29)]}

    rng = np.random.default_rng(SEED)
    sets = np.array([okt[rng.integers(0, nw, SET_SIZE)].sum() for _ in range(N_SETS)])
    out["sets_of_100"] = {"n_sets": N_SETS, "mean": float(sets.mean()), "q10": int(q_inv(sets, .1)), "q50": int(q_inv(sets, .5)),
                          "q90": int(q_inv(sets, .9)), "min": int(sets.min()), "max": int(sets.max()),
                          "sets_90_or_less": int((sets <= 90).sum()), "sets_91_or_more": int((sets >= 91).sum()),
                          "sd": float(sets.std()), "sd_formula": float((SET_SIZE * p * (1 - p)) ** .5)}
    dump(out, "a2837_main.json")
    wcsv(RES / "by_pattern.csv", pats); wcsv(RES / "by_target.csv", tg)
    c = Counter(sets.tolist())
    wcsv(DATA / "sets_of_100.csv", [{"made_in_100": k, "sets": c.get(k, 0)} for k in range(min(c), max(c) + 1)])
    wcsv(DATA / "groups_orders.csv", [{"a": g[0], "b": g[1], "c": g[2], "d": g[3], "orders": w, "makes10": int(ok[g])} for g, w in zip(G, W)])

    # 図1：入り方ごとの占める割合
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(5)
    for off, key, col, lab in ((-.2, "share_in_groups_pct", ORANGE, "495組を同じ割合と見る"), (.2, "share_in_draws_pct", BLUE, "1つずつ引く（6,561通り）")):
        v = [r[key] for r in pats]; ax.bar(x + off, v, .38, color=col, label=lab)
        for xi, vv in zip(x + off, v):
            ax.text(xi, vv + .8, fmt(vv), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['pattern']}\n10を作れる {fmt(r['ok_pct'])}%" for r in pats], fontsize=9)
    ax.set_ylim(0, 60); ax.set_ylabel("占める割合（%）"); ax.legend(frameon=False)
    ax.set_title("1つずつ引くと、どれも10を作れる「全部違う」組が多く出る")
    save(fig, "a2837_share_by_pattern.png", SRC)

    # 図2：目標1〜30
    fig, ax = plt.subplots(figsize=(9, 4.6)); ts = [r["target"] for r in tg]
    y1 = [r["groups_pct"] for r in tg]; y2 = [r["draw_ways_pct"] for r in tg]
    ax.vlines(ts, y1, y2, color=LIGHT, lw=3, zorder=1)
    ax.plot(ts, y1, "o", color=ORANGE, label="495組を同じ割合と見る"); ax.plot(ts, y2, "o", color=BLUE, label="1つずつ引く（6,561通り）")
    ax.set_xticks(ts); ax.tick_params(axis="x", labelsize=8.5); ax.set_ylim(0, 105)
    ax.set_xlabel("目標の数"); ax.set_ylabel("目標を作れる割合（%）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("目標1〜30のどれでも、1つずつ引く方が高い")
    save(fig, "a2837_by_target.png", SRC)

    # 図3：100問の束
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); ks = list(range(min(c), max(c) + 1))
    ax.bar(ks, [c.get(k, 0) for k in ks], color=BLUE, width=.8)
    top = max(c.values()) * 1.32
    ax.axvline(a / ng * 100, color=ORANGE, lw=2); ax.axvline(p * 100, color=INK, lw=1.5, ls="--")
    ax.text(a / ng * 100 - .15, top * .98, f"495組の割合\n{fmt(a / ng * 100)}%", color=ORANGE, ha="right", va="top", fontsize=9)
    ax.text(p * 100 + .15, top * .98, f"6,561通りの割合\n{fmt(p * 100)}%", color=INK, ha="left", va="top", fontsize=9)
    ax.set_xticks(ks); ax.set_ylim(0, top); ax.set_xlabel("100問のうち10を作れる問題の数"); ax.set_ylabel("束の数（1,000束のうち）")
    ax.set_title("1つずつ引いた100問の束を1,000回")
    save(fig, "a2837_sets_of_100.png", SRC + "（乱数の種 2837）")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
