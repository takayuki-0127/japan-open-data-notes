"""4160 次の行き先がいちばん少ない並びを先に鳴らすと、全部の並びを1度ずつ鳴らし切れる回は何%か"""
import csv, itertools, json, random, time
from collections import Counter
from common import *

NO = 4160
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


def tied_walk(rng, runs, side):
    """行き先の少ない順で、同じ数のときだけ決め方を変える。side：1＝入れかえる組の多い動き、-1＝少ない動き（それも同じなら同じ割合で）"""
    T = field()[2]; size = np.array([len(m) for m in field()[1]]); used = np.zeros((runs, 720), dtype=bool); used[:, 0] = True
    x, alive, count = np.zeros(runs, dtype=np.int64), np.arange(runs), np.ones(runs, dtype=np.int64)
    while True:
        y = T[x[alive]]; free = ~used[alive[:, None], y]; go = free.any(1); alive, y, free = alive[go], y[go], free[go]
        if not len(alive):
            return count
        left = (~used[alive[:, None, None], T[y]]).sum(2)
        key = -10.0 * left + side * size + rng.random(free.shape); key[~free] = -np.inf
        x[alive] = y[np.arange(len(alive)), key.argmax(1)]; used[alive, x[alive]] = True; count[alive] += 1


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    T = field()[2]; near0 = np.zeros(720, dtype=bool); near0[T[0]] = True

    # ---- 主な場と、作り直し5通り ----
    made, ends = [], []
    for s in [NO] + [NO * 100 + i for i in range(1, 6)]:
        cnt, path = unused_walk(np.random.default_rng([s, 1]), 4000, pick="fewest", rows=719); full = cnt == 720
        if s == NO:          # 鳴らし切れた回を、決まりどおりかどうか全部見直す
            z = path[full]
            out["full_runs_checked"] = {"runs": int(full.sum()), "all_720_once": bool((np.sort(z, 1) == np.arange(720)).all()),
                                        "every_step_is_a_move": bool((T[z[:, :-1]] == z[:, 1:, None]).any(2).all())}
        made.append(cnt); ends.append(near0[path[full, 719]]); del path
    rows = [{"seed": s, "runs": len(c), "full_runs": int((c == 720).sum()), "full_percent": pct(c == 720), "full_pm": pct_pm(c == 720), "mean_orders": R4(c.mean()), "mean_percent": R4(c.mean() / 7.2)}
            for s, c in zip([NO] + [NO * 100 + i for i in range(1, 6)], made)]
    out["main"] = {**rows[0], "orders_10_50_90": [float(v) for v in np.percentile(made[0], [10, 50, 90])], "from_710_percent": pct(made[0] >= 710)}
    out["remake"] = rows[1:]; every = np.concatenate(made); back = np.concatenate(ends)
    out["six_together"] = {"runs": len(every), "full_runs": int((every == 720).sum()), "full_percent": pct(every == 720), "full_pm": pct_pm(every == 720), "mean_orders": R4(every.mean()), "mean_percent": R4(every.mean() / 7.2), "from_710_percent": pct(every >= 710), "under_half_percent": pct(every < 360), "orders_10_50_90": [float(v) for v in np.percentile(every, [10, 50, 90])]}
    out["back_to_start"] = {"full_runs": len(back), "runs": int(back.sum()), "percent_of_full": pct(back), "pm": pct_pm(back)}
    wcsv(RES / "remake.csv", rows)

    # ---- 進み方・決まり・鐘の数を変える ----
    rng = np.random.default_rng([NO, 2]); alt = []; keep = {}
    label = {"fewest": "行き先の少ない順", "any": "でたらめ", "most": "行き先の多い順"}; rl = {"all": "全部の動き", "two": "2組以上だけ", "one": "1組だけ"}
    for n, rule, pick, N in ((4, "all", "fewest", 20000), (5, "all", "fewest", 20000), (7, "all", "fewest", 60), (4, "all", "any", 20000), (5, "all", "any", 20000), (6, "all", "any", 4000),
                             (5, "all", "most", 20000), (6, "all", "most", 2000), (5, "two", "fewest", 20000), (6, "two", "fewest", 4000), (6, "one", "fewest", 4000), (5, "one", "fewest", 20000), (4, "one", "fewest", 20000)):
        c = unused_walk(rng, N, n, rule, pick); m = FACT[n]; keep[n, rule, pick] = c
        alt.append({"bells": n, "moves": rl[rule], "way": label[pick], "runs": N, "full_runs": int((c == m).sum()), "full_percent": pct(c == m), "full_pm": pct_pm(c == m), "mean_orders": R4(c.mean()), "mean_percent": R4(c.mean() / m * 100), "most_orders": int(c.max())})
    tie = []
    for k, (name, side) in enumerate((("少ない順・同じ数なら組の多い動き", 1), ("少ない順・同じ数なら組の少ない動き", -1))):
        part = [tied_walk(np.random.default_rng([NO, 3, k, i]), 2000, side) for i in range(3)]; c = np.concatenate(part)
        tie.append({"way": name, "runs": len(c), "full_runs": int((c == 720).sum()), "full_percent": pct(c == 720), "full_pm": pct_pm(c == 720), "mean_percent": R4(c.mean() / 7.2)})
        for i, c in enumerate(part):
            alt.append({"bells": 6, "moves": rl["all"], "way": f"{name}（{i + 1}回目）", "runs": 2000, "full_runs": int((c == 720).sum()), "full_percent": pct(c == 720), "full_pm": pct_pm(c == 720), "mean_orders": R4(c.mean()), "mean_percent": R4(c.mean() / 7.2), "most_orders": int(c.max())})
    out["other_ways"] = alt; out["tie_rules"] = tie
    wcsv(RES / "other_ways.csv", alt)

    # ---- 別の作り：鐘の組で持って、1行ずつ作る ----
    rd = random.Random(NO)
    def go(n, memo):
        p = tuple(range(n)); seen = {p}
        while True:
            if p not in memo:
                memo[p] = next_orders(p)
            o = [q for q in memo[p] if q not in seen]
            if not o:
                return len(seen)
            left = []
            for q in o:
                if q not in memo:
                    memo[q] = next_orders(q)
                left.append(sum(z not in seen for z in memo[q]))
            p = rd.choice([q for q, k in zip(o, left) if k == min(left)]); seen.add(p)
    chk = []
    for n, N in ((5, 1500), (6, 300)):
        memo = {}; c = np.array([go(n, memo) for _ in range(N)]); m = FACT[n]
        chk.append({"bells": n, "runs": N, "full_percent": pct(c == m), "full_pm": pct_pm(c == m), "mean_percent": R4(c.mean() / m * 100)})
    out["by_tuples"] = chk

    # ---- 図1：鳴らした並びの数 ----
    SRC = f"出典：作成者が置いた架空の6つの鐘（記事{NO}、乱数の種 {NO}）。"
    bins = list(range(0, 720, 20)) + [720]; sp = []
    for name, c in (("行き先の少ない順", made[0]), ("でたらめ", keep[6, "all", "any"])):
        for a, b in zip(bins[:-1], bins[1:]):
            sp.append({"way": name, "orders_from": a, "orders_to": b - 1, "percent": pct((c >= a) & (c < b))})
        sp.append({"way": name, "orders_from": 720, "orders_to": 720, "percent": pct(c == 720)})
    wcsv(DATA / "orders_rung.csv", sp); out["orders_rung"] = sp
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.2), sharex=True, sharey=True)
    for ax, name, col in zip(axes, ("行き先の少ない順", "でたらめ"), (BROWN, BLUE)):
        z = [s for s in sp if s["way"] == name]; ax.bar([s["orders_from"] + 10 for s in z[:-1]], [s["percent"] for s in z[:-1]], 18, color=col)
        ax.bar([735], [z[-1]["percent"]], 18, color=col, edgecolor=INK, linewidth=1.4); ax.set_title(f"{name}に進む" if name == "でたらめ" else f"{name}に鳴らす", loc="left", fontsize=12); ax.set_ylabel("回の割合（%）")
        ax.text(727 if z[-1]["percent"] else 735, z[-1]["percent"] + .6, f"{round_half_up(z[-1]['percent'], 2):.2f}%" if z[-1]["percent"] else "4,000回で\n0回", ha="left" if z[-1]["percent"] else "center", fontsize=9)
    axes[1].set_xticks([0, 120, 240, 360, 480, 600, 735]); axes[1].set_xticklabels(["0", "120", "240", "360", "480", "600", "720\n（全部）"]); axes[1].set_xlabel("行き止まりまでに鳴らした並びの数（20ずつ。右端の棒は、720通りを全部鳴らし切れた回）"); fig.tight_layout()
    save(fig, f"a{NO}_orders_rung.png", SRC + "4,000回ずつ")

    # ---- 図2：鐘の数と決まり ----
    get = lambda n, rule, way="行き先の少ない順": next(r for r in alt if r["bells"] == n and r["moves"] == rl[rule] and r["way"] == way)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2)); six = out["six_together"]
    def bars(ax, names, rs, cols, nd):
        for i, (r, col) in enumerate(zip(rs, cols)):
            ax.bar(i, r["full_percent"], .6, color=col); ax.errorbar(i, r["full_percent"], r["full_pm"], color=INK, lw=1.2, capsize=4)
            ax.text(i, r["full_percent"] + r["full_pm"] + ax.get_ylim()[1] * .015, f"{round_half_up(r['full_percent'], 1):.1f}%" if r["full_runs"] else f"{r['runs']}回で0回", ha="center", fontsize=9.5)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    axes[0].set_ylim(0, 105); bars(axes[0], ["4つ", "5つ", "6つ", "7つ"], [get(4, "all"), get(5, "all"), six, get(7, "all")], [BROWN] * 4, 1); axes[0].set_xlabel("鐘の数"); axes[0].set_ylabel("全部を鳴らし切れた回（%）"); axes[0].set_title("鐘の数を変える")
    axes[1].set_ylim(0, 10.5); bars(axes[1], ["全部の動き", "2組以上だけ", "1組だけ"], [six, get(6, "two"), get(6, "one")], [BROWN, GREEN, PURPLE], 1); axes[1].set_ylabel("全部を鳴らし切れた回（%）"); axes[1].set_title("使う動きを変える（6つの鐘）"); fig.tight_layout()
    save(fig, f"a{NO}_bells_and_moves.png", SRC.replace("6つの鐘", "鐘") + "行き先の少ない順。6つの鐘・全部の動きは24,000回。縦の線は±1.96×標準誤差")

    # ---- 図3：作り直し ----
    fig, ax = plt.subplots(figsize=(8, 3.6)); ax.axhspan(six["full_percent"] - six["full_pm"], six["full_percent"] + six["full_pm"], color=BROWN, alpha=.2, lw=0); ax.plot([-.5, 5.5], [six["full_percent"]] * 2, color=BROWN, lw=1.5)
    for i, r in enumerate(rows):
        ax.errorbar(i, r["full_percent"], r["full_pm"], fmt="o", color=BROWN if i == 0 else GRAY, ecolor=INK, elinewidth=1, capsize=4, ms=8)
        ax.text(i, r["full_percent"] + r["full_pm"] + .15, f"{round_half_up(r['full_percent'], 2):.2f}%", fontsize=9.5, ha="center")
    ax.text(2.5, 5.6, f"茶色の横線：6つを合わせた24,000回の{round_half_up(six['full_percent'], 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels(["主な場"] + [f"作り直し{i}" for i in range(1, 6)]); ax.set_ylim(0, 11); ax.set_xlim(-.5, 5.5); ax.set_ylabel("鳴らし切れた回（%）"); ax.set_title("4,000回ずつ作り直しても、約8%のまわり")
    save(fig, f"a{NO}_remakes.png", SRC.replace(f"{NO}）。", f"{NO} と {NO}01〜{NO}05）。") + "縦の線と帯は±1.96×標準誤差", y=-.03)
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
