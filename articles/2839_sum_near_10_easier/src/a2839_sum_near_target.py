"""2839 4つの数の合計が10に近い組ほど作りやすいと見ると、合計ごとの作れる割合は、その見込みとどれだけ合うのか？

全部数え上げ。場の乱数・場面の種は使わない（場の確かめだけが場の種2829を使う）。
合計4〜36 の33通りから、10 からの離れ方が違う2つを取り、10 に近い方の作れる割合が高いかを数える。
"""
import csv
import json
import time
from common import (groups, values, answers, field_check, FIELD_EXPECTED, round_half_up, np, plt,
                    RES, DATA, save, BLUE, ORANGE, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2839）。1〜9から重複ありで選んだ4つの数の495組、足す・引く・掛ける・割る"
BANDS = [("0〜2", 0, 2), ("3〜6", 3, 6), ("7〜12", 7, 12), ("13以上", 13, 99)]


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


def ranks(x):
    """小さい順の順位（同じ値は順位の平均）"""
    x = np.asarray(x)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def rcorr(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def compare(tab, target, value):
    """離れ方の違う2つの合計の全部の組：近い方が高い・低い・同じ の数。value は (分子, 分母) を返し、割り算をせずに比べる"""
    c = {"as_expected": 0, "opposite": 0, "same": 0}
    skip = 0
    for i, p in enumerate(tab):
        for q in tab[:i]:
            dp, dq = abs(p["sum"] - target), abs(q["sum"] - target)
            if dp == dq:
                skip += 1; continue
            near, far = (p, q) if dp < dq else (q, p)
            (a, b), (e, f) = value(near), value(far)
            c["as_expected" if a * f > e * b else "opposite" if a * f < e * b else "same"] += 1
    n = sum(c.values())
    return {"pairs": n, **c, **{k + "_pct": v / n * 100 for k, v in c.items()}, "same_distance_skipped": skip}


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    G = groups(); V = {g: values(g) for g in G}; A = {g: len(answers(g)) for g in G}

    def table(t):
        rows = []
        for s in range(4, 37):
            x = [g for g in G if sum(g) == s]; o = sum((t, 1) in V[g] for g in x)
            rows.append({"sum": s, "distance": abs(s - t), "groups": len(x), "ok": o, "cannot": len(x) - o, "ok_pct": o / len(x) * 100})
        return rows

    def bands(t):
        r = []
        for name, lo, hi in BANDS:
            x = [g for g in G if lo <= abs(sum(g) - t) <= hi]; o = sum((t, 1) in V[g] for g in x)
            r.append({"target": t, "distance": name, "groups": len(x), "ok": o, "ok_pct": o / len(x) * 100})
        return r

    rate = lambda r: (r["ok"], r["groups"])
    corr = lambda T, k="ok_pct": rcorr([r["distance"] for r in T], [r[k] for r in T])
    tab = table(10)
    for r in tab:
        x = [g for g in G if sum(g) == r["sum"]]
        r["answers"] = sum(A[g] for g in x); r["answers_mean"] = r["answers"] / len(x); r["distinct_groups"] = sum(len(set(g)) == 4 for g in x)
    out["main"] = {**compare(tab, 10, rate), "rank_corr_sums": corr(tab)}
    out["bands"] = bands(10)
    mx = max(r["groups"] for r in tab)
    out["group_counts"] = {"sums_with_1_to_3_groups": [r["sum"] for r in tab if r["groups"] <= 3], "groups_in_them": sum(r["groups"] for r in tab if r["groups"] <= 3),
                           "max_groups": mx, "max_groups_sums": [r["sum"] for r in tab if r["groups"] == mx],
                           "sums_100pct": [r["sum"] for r in tab if r["cannot"] == 0], "sums_0pct": [r["sum"] for r in tab if r["ok"] == 0]}
    sub = lambda T: {"sums": [r["sum"] for r in T], "n_sums": len(T), **compare(T, 10, rate), "rank_corr_sums": corr(T)}
    out["without_small_sums"] = sub([r for r in tab if r["groups"] > 3]); out["only_10_or_more_groups"] = sub([r for r in tab if r["groups"] >= 10])
    best = max(tab, key=lambda r: r["answers_mean"])
    out["answers"] = {"best_sum": best["sum"], "best_mean": best["answers_mean"], "pairs": compare(tab, 10, lambda r: (r["answers"], r["groups"])),
                      "rank_corr_sums": corr(tab, "answers_mean"), "rank_corr_groups": rcorr([abs(sum(g) - 10) for g in G], [A[g] for g in G])}
    out["other_targets"] = {}
    for t in (20, 24):
        tt = table(t); out["other_targets"][str(t)] = {**compare(tt, t, rate), "rank_corr_sums": corr(tt), "bands": bands(t)}
    B = {10: out["bands"], 20: out["other_targets"]["20"]["bands"], 24: out["other_targets"]["24"]["bands"]}
    dump(out, "a2839_main.json"); wcsv(RES / "by_sum.csv", tab); wcsv(RES / "by_distance_band.csv", B[10] + B[20] + B[24])
    wcsv(DATA / "groups_sum.csv", [{"a": g[0], "b": g[1], "c": g[2], "d": g[3], "sum": sum(g), "makes10": int((10, 1) in V[g]), "answers": A[g]} for g in G])

    # 図1：合計ごとの作れる割合と組の数
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1.25], "hspace": .12})
    ss = [r["sum"] for r in tab]; cols = [LIGHT if r["groups"] <= 3 else BLUE for r in tab]
    ax.bar(ss, [r["ok_pct"] for r in tab], color=cols, width=.75); ax.axvline(10, color=ORANGE, lw=1.5, ls="--")
    for r in tab:
        if r["ok"] == 0:
            ax.text(r["sum"], 1.5, "0%", ha="center", fontsize=8.5)
    ax.set_ylim(0, 108); ax.set_ylabel("10を作れる割合（%）"); ax.set_title("合計ごとの作れる割合と組の数（薄い色は3組以下の合計、点線は合計10）")
    bx.bar(ss, [r["groups"] for r in tab], color=cols, width=.75)
    for r in tab:
        bx.text(r["sum"], r["groups"] + .8, r["groups"], ha="center", fontsize=8)
    bx.set_ylim(0, mx * 1.18); bx.set_ylabel("組の数"); bx.set_xticks(ss); bx.tick_params(axis="x", labelsize=8.5); bx.set_xlabel("4つの数の合計")
    save(fig, "a2839_rate_and_groups_by_sum.png", SRC, y=.03)

    # 図2：離れ方の帯（目標10・20・24）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    for a, t in zip(axes, B):
        a.bar(range(4), [r["ok_pct"] for r in B[t]], color=BLUE if t == 10 else GREEN, width=.65)
        for i, r in enumerate(B[t]):
            a.text(i, r["ok_pct"] + 1.5, f"{fmt(r['ok_pct'])}%", ha="center", fontsize=9)
        a.set_xticks(range(4)); a.set_xticklabels([f"{r['distance']}\n({r['groups']}組)" for r in B[t]], fontsize=9); a.set_title(f"目標{t}", fontsize=12)
        a.set_xlabel("合計と目標の離れ方")
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("目標を作れる割合（%）"); fig.suptitle("合計と目標の離れ方で分けた4つの帯", y=1.02)
    save(fig, "a2839_bands.png", SRC, y=-.08)

    # 図3：答えの数の平均
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.bar(ss, [r["answers_mean"] for r in tab], color=cols, width=.75); ax.axvline(10, color=ORANGE, lw=1.5, ls="--")
    ax.text(best["sum"] + .5, best["answers_mean"] + .1, f"合計{best['sum']}：{fmt(best['answers_mean'], 3)}通り", fontsize=9)
    ax.set_ylim(0, 14); ax.set_xticks(ss); ax.tick_params(axis="x", labelsize=8.5); ax.set_xlabel("4つの数の合計（薄い色は3組以下の合計、点線は合計10）"); ax.set_ylabel("1組あたりの答えの式の数")
    ax.set_title("答えの式の数の平均（まとめる数え方、作れない組は0通り）")
    save(fig, "a2839_answers_by_sum.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(open(RES / "by_sum.csv").read()); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
