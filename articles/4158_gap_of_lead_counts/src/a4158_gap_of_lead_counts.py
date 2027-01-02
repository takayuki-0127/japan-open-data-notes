"""4158 60行の間に先頭で鳴る回数は、いちばん多い鐘と少ない鐘とで何回開くか"""
import csv, itertools, json, random, time
from collections import Counter
from common import *

NO = 4158
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pct_pm(x):
    """割合の幅（ポイント、±1.96×標準誤差）"""
    p = float(np.mean(x))
    return R4(1.96 * math.sqrt(p * (1 - p) / len(x)) * 100)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def next_orders(p):
    """別の作り：並び（鐘の組）から次の行に行ける並びを、入れかえる・入れかえないの印を全部試して作る"""
    o = []
    for bits in itertools.product((0, 1), repeat=len(p) - 1):
        if not any(bits) or any(a and b for a, b in zip(bits, bits[1:])):
            continue
        q = list(p)
        for i, b in enumerate(bits):
            if b:
                q[i], q[i + 1] = q[i + 1], q[i]
        o.append(tuple(q))
    return o


def places(m):
    """動きの名前（入れかえる場所。1から数える）"""
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def lead_counts(W, place=0, n=BELLS):
    """その場所で鳴った回数（回×鐘）。0行目は入れない"""
    h = field(n)[0][W[:, 1:]][:, :, place]
    return np.stack([(h == b).sum(1) for b in range(n)], 1)


def gap(q):
    return q.max(1) - q.min(1)


def look(q):
    g = gap(q)
    return {"gap_mean": R4(g.mean()), "gap_pm": R4(half_width(g)), "gap_10_50_90": [float(v) for v in np.percentile(g, [10, 50, 90])],
            "most_bell_mean": R4(q.max(1).mean()), "least_bell_mean": R4(q.min(1).mean()), "no_lead_bell_percent": pct(q.min(1) == 0)}


def main():
    t0 = time.time()
    out = {"field_check": check_field()}

    # ---- 主な場と、作り直し5通り ----
    def make(seed):
        rng = np.random.default_rng(seed); W = walk(rng, 20000, 60); R = rng.integers(720, size=(20000, 61))
        return W, R, lead_counts(W), lead_counts(R)
    W, R, q, z = make([NO, 1])
    out["main"] = {"moves": look(q), "fresh_orders": look(z), "times": R4(gap(q).mean() / gap(z).mean()), "moves_gap_under_8_percent": pct(gap(q) < 8),
                   "mean_by_bell": [R4(v) for v in q.mean(0)], "mean_by_bell_fresh": [R4(v) for v in z.mean(0)]}
    re = []
    for i in range(1, 6):
        _, _, a, b = make([NO * 100 + i, 1])
        re.append({"seed": NO * 100 + i, "moves_gap": R4(gap(a).mean()), "fresh_gap": R4(gap(b).mean()), "times": R4(gap(a).mean() / gap(b).mean()),
                   "moves_no_lead_percent": pct(a.min(1) == 0), "fresh_no_lead_percent": pct(b.min(1) == 0)})
    out["remake"] = re
    wcsv(RES / "remake.csv", re)
    g, h = gap(q), gap(z)
    spread = [{"gap": k, "moves_percent": pct(g == k), "fresh_percent": pct(h == k)} for k in range(61)]
    wcsv(DATA / "gap_spread.csv", spread)

    # ---- 始めの並びをでたらめに引く・61〜120行目を数える ----
    rng = np.random.default_rng([NO, 3]); start = field()[0][rng.integers(720, size=20000)]; qs = np.empty_like(q)
    np.put_along_axis(qs, start, q, 1)          # 始めに j 番目にいた鐘の回数を、その鐘の欄へ移す
    out["random_start"] = {"mean_by_bell": [R4(v) for v in qs.mean(0)], "gap_mean": R4(gap(qs).mean()), "same_gap_every_run": bool((gap(qs) == g).all())}
    V = walk(rng, 20000, 120); late = lead_counts(V[:, 60:])
    out["rows_61_to_120"] = look(late); del V

    # ---- 決まりを1つ変える ----
    rng = np.random.default_rng([NO, 2]); rows = []
    def add(name, W, place, n, rows_used, orders):
        a = lead_counts(W, place, n); b = lead_counts(rng.integers(orders, size=(len(W), rows_used + 1)), place, n)
        rows.append({"rule": name, "runs": len(W), "gap_mean": R4(gap(a).mean()), "gap_pm": R4(half_width(gap(a))), "fresh_gap_mean": R4(gap(b).mean()), "times": R4(gap(a).mean() / gap(b).mean()),
                     "gap_per_mean": R4(gap(a).mean() / (rows_used / n)), "fresh_gap_per_mean": R4(gap(b).mean() / (rows_used / n)), "no_lead_bell_percent": pct(a.min(1) == 0)})
    made = [(name, walk(rng, 20000, 60, n, rule), place, n) for name, place, n, rule in
            (("2組以上だけ", 0, 6, "two"), ("1組だけ", 0, 6, "one"), ("3番目で鳴る回数", 2, 6, "all"), ("鐘5つ", 0, 5, "all"), ("鐘7つ", 0, 7, "all"))]
    for name, X, place, n in made:
        add(name, X, place, n, 60, FACT[n])
    del made
    add("300行", walk(rng, 4000, 300), 0, 6, 300, 720)
    add("1200行", walk(rng, 4000, 1200), 0, 6, 1200, 720)
    cnt, U = unused_walk(rng, 10000, rows=60); a = lead_counts(U[cnt == 61])
    out["unused"] = {"runs_used": int((cnt == 61).sum()), **look(a), "times": R4(gap(a).mean() / h.mean())}
    out["rules"] = rows
    wcsv(RES / "rules.csv", rows)

    # ---- 別の作り：鐘の組で持って、1行ずつ作る ----
    rd = random.Random(NO); memo = {}; v = []
    for _ in range(2000):
        p = tuple(range(6)); c = [0] * 6
        for _ in range(60):
            if p not in memo:
                memo[p] = next_orders(p)
            p = rd.choice(memo[p]); c[p[0]] += 1
        v.append(max(c) - min(c))
    out["by_tuples"] = {"runs": 2000, "gap_mean": R4(np.mean(v)), "gap_pm": R4(half_width(v))}

    # ---- 図1：1回ずつの例 ----
    SRC = f"出典：作成者が置いた架空の6つの鐘（記事{NO}、乱数の種 {NO}）。"
    e, f = int(np.flatnonzero(g == 23)[0]), int(np.flatnonzero(h == 8)[0]); P = field()[0]
    out["example"] = {"moves_run": e + 1, "moves_counts": q[e].tolist(), "fresh_run": f + 1, "fresh_counts": z[f].tolist()}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), gridspec_kw={"width_ratios": [3, 1]})
    for r, (w, c, col, name) in enumerate(((W[e], q[e], BLUE, "でたらめな動き"), (R[f], z[f], ORANGE, "毎回でたらめな並び"))):
        ax = axes[r, 0]; ax.scatter(range(1, 61), P[w[1:]][:, 0] + 1, s=18, color=col); ax.set_yticks(range(1, 7)); ax.set_yticklabels([f"{b}の鐘" for b in range(1, 7)])
        ax.set_ylim(6.6, .4); ax.set_xlim(0, 61); ax.set_title(f"{name}：先頭で鳴った鐘", fontsize=12, loc="left")
        ax = axes[r, 1]; ax.barh(range(1, 7), c, .65, color=col); ax.set_ylim(6.6, .4); ax.set_yticks([]); ax.set_xlim(0, 32)
        for b, k in enumerate(c):
            ax.text(k + .5, b + 1, str(k), va="center", fontsize=9)
        ax.set_title(f"回数（開き{c.max() - c.min()}回）", fontsize=12, loc="left")
    axes[1, 0].set_xlabel("行"); axes[1, 1].set_xlabel("先頭で鳴った回数"); fig.tight_layout()
    save(fig, f"a{NO}_one_run.png", SRC + "20,000回のうち、開きが平均に近い23回と8回の、それぞれ初めての回")

    # ---- 図2：開きの散らばり ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); k = np.arange(61)
    ax.bar(k, [s["fresh_percent"] for s in spread], .9, color=ORANGE, alpha=.85, label="毎回でたらめな並び")
    ax.bar(k, [s["moves_percent"] for s in spread], .9, color=BLUE, alpha=.85, label="でたらめな動き")
    for m, top in ((g.mean(), 9), (h.mean(), 20.5)):
        ax.plot([m, m], [0, top], ":", color=INK, lw=1.4); ax.text(m + .5, top, f"平均{round_half_up(m, 1):.1f}回", fontsize=9.5, va="center")
    ax.set_xlim(0, 55); ax.set_ylim(0, 23); ax.set_xlabel("いちばん多い鐘と少ない鐘の、先頭で鳴った回数の開き（回）"); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("60行の開きは、でたらめな動きの方がずっと大きい")
    save(fig, f"a{NO}_gap_spread.png", SRC + "20,000回ずつ")

    # ---- 図3：行を増やす ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4)); R3 = [60, 300, 1200]; ab = [out["main"]["moves"]["gap_mean"], rows[5]["gap_mean"], rows[6]["gap_mean"]]; bb = [out["main"]["fresh_orders"]["gap_mean"], rows[5]["fresh_gap_mean"], rows[6]["fresh_gap_mean"]]
    for ax, div, yl, name, nd in ((axes[0], False, "開き（回）", "回数で見ると広がる", 1), (axes[1], True, "開き÷1つの鐘の平均の回数（倍）", "平均に対しては縮む", 2)):
        for s, v, col, lab in ((-.2, ab, BLUE, "でたらめな動き"), (.2, bb, ORANGE, "毎回でたらめな並び")):
            y = [t / (r / 6) if div else t for t, r in zip(v, R3)]; ax.bar(np.arange(3) + s, y, .4, color=col, label=lab)
            for i, t in enumerate(y):
                ax.text(i + s, t * 1.01, f"{round_half_up(t, nd):.{nd}f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["60行", "300行", "1,200行"]); ax.set_ylabel(yl); ax.set_title(name); ax.margins(y=.12)
    axes[0].legend(frameon=False, fontsize=9.5); fig.tight_layout()
    save(fig, f"a{NO}_more_rows.png", SRC + "60行は20,000回、300行と1,200行は4,000回ずつの平均")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
