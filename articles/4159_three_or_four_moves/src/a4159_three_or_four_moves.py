"""4159 12種類の動きから3種類・4種類だけを使うとき、720通り全部へ行ける選び方は何%か"""
import csv, itertools, json, random, time
from collections import Counter
from common import *

NO = 4159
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


def reach(n, J):
    """使う動き J だけで、始めの並びから行ける並びの数"""
    N = field(n)[2][:, list(J)]; seen = np.zeros(len(N), dtype=bool); seen[0] = True; now = np.array([0])
    while len(now):
        y = np.unique(N[now]); y = y[~seen[y]]; seen[y] = True; now = y
    return int(seen.sum())


def joined(n, J):
    """隣どうしの n-1 か所が、どれも1度は入れかわるか"""
    C = field(n)[1]
    return len({a for j in J for a in C[j]}) == n - 1


def main():
    t0 = time.time()
    out = {"field_check": check_field()}

    # ---- 6つの鐘：使う種類の数ごと（数え上げ） ----
    P, C, T = field(); pairs = np.array([len(m) for m in C]); res = {}; rows = []
    for k in range(1, 13):
        res[k] = {J: reach(6, J) for J in itertools.combinations(range(12), k)}
        v = np.array(list(res[k].values())); c = np.array([joined(6, J) for J in res[k]])
        rows.append({"kinds": k, "ways": len(v), "all_orders_ways": int((v == 720).sum()), "all_orders_percent": pct(v == 720), "half_360_ways": int((v == 360).sum()), "most_reached": int(v.max()),
                     "five_places_joined_ways": int(c.sum()), "joined_and_all_percent": pct(v[c] == 720) if c.any() else 0.0, "not_joined_ways": int((~c).sum()), "joined_not_all_ways": int((c & (v < 720)).sum())})
        assert not (v[~c] == 720).any()
    out["by_kinds"] = rows
    wcsv(RES / "by_kinds.csv", rows)
    reached = [{"kinds": k, "orders_reached": n, "ways": w} for k in (2, 3, 4) for n, w in sorted(Counter(res[k].values()).items())]
    wcsv(DATA / "orders_reached.csv", reached); out["orders_reached"] = reached

    # ---- 3種類の13通りと、そろっても行けない14通り ----
    name = lambda J: [places(C[j]) for j in J]
    full = [J for J in res[3] if res[3][J] == 720]; stuck = [J for J in res[3] if joined(6, J) and res[3][J] < 720]
    lst = [{"move_1": name(J)[0], "move_2": name(J)[1], "move_3": name(J)[2], "orders_reached": res[3][J]} for J in full + sorted(stuck, key=lambda J: -res[3][J])]
    wcsv(DATA / "three_moves_joined.csv", lst); out["three_moves_joined"] = lst
    out["three_moves_stuck_reached"] = {int(a): b for a, b in sorted(Counter(res[3][J] for J in stuck).items(), reverse=True)}
    out["four_moves_stuck_reached"] = {int(a): b for a, b in sorted(Counter(v for J, v in res[4].items() if joined(6, J) and v < 720).items(), reverse=True)}
    out["pairs_in_full_three"] = {"-".join(map(str, a)): b for a, b in sorted(Counter(tuple(sorted(int(pairs[j]) for j in J)) for J in full).items())}
    odd = lambda J: any(pairs[j] % 2 for j in J)
    out["half_ways_all_two_pairs"] = {k: {"ways": sum(v == 360 for v in res[k].values()), "two_pairs_only": sum(v == 360 and not odd(J) for J, v in res[k].items()), "two_pairs_only_reaching_all": sum(v == 720 and not odd(J) for J, v in res[k].items())} for k in (3, 4, 5, 6)}
    out["each_move_in_full_three_four"] = [{"move": places(C[j]), "three_percent": pct([res[3][J] == 720 for J in res[3] if j in J]), "four_percent": pct([res[4][J] == 720 for J in res[4] if j in J])} for j in range(12)]
    wcsv(DATA / "by_move.csv", out["each_move_in_full_three_four"])

    # ---- 決まりを1つ変える ----
    two = set(move_set(6, "two").tolist()); top = C.index((0, 2, 4)); alt = []
    def add(label, n, k, values, total):
        v = np.array(values); alt.append({"rule": label, "kinds": k, "ways": len(v), "all_orders_ways": int((v == total).sum()), "all_orders_percent": pct(v == total)})
    for k in (3, 4):
        add("2組以上の7種類から選ぶ", 6, k, [v for J, v in res[k].items() if set(J) <= two], 720)
        add("3組の動きを必ず入れる", 6, k, [v for J, v in res[k].items() if top in J], 720)
    for n, ks in ((4, (2, 3)), (5, (2, 3, 4)), (7, (3,))):
        for k in ks:
            add(f"鐘{n}つ", n, k, [reach(n, J) for J in itertools.combinations(range(len(field(n)[1])), k)], FACT[n])
    out["rules"] = alt
    wcsv(RES / "rules.csv", alt)

    # ---- 別の作り：鐘の組で持って、行ける並びをたどる ----
    def swap(p, m):
        q = list(p)
        for i in m:
            q[i], q[i + 1] = q[i + 1], q[i]
        return tuple(q)
    chk = {}
    for k in (3, 4):
        full_n = half = 0
        for J in itertools.combinations(C, k):
            s = {tuple(range(6))}; now = list(s)
            while now:
                now = [q for q in {swap(p, m) for p in now for m in J} if q not in s]; s.update(now)
            full_n += len(s) == 720; half += len(s) == 360
        chk[k] = {"all_orders_ways": full_n, "half_360_ways": half, "same": full_n == rows[k - 1]["all_orders_ways"] and half == rows[k - 1]["half_360_ways"]}
    out["by_tuples"] = chk

    # ---- 図1：使う種類の数ごと ----
    SRC = f"出典：作成者が置いた架空の6つの鐘（記事{NO}）。"
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); use = rows[1:9]; x = [r["kinds"] for r in use]; v = [r["all_orders_percent"] for r in use]
    ax.bar(x, [100] * len(x), .7, color=GRAY, alpha=.45, label="行けない並びが残る選び方"); ax.bar(x, v, .7, color=BLUE, label="720通り全部へ行ける選び方")
    for i, r in zip(x, use):
        z = r["all_orders_percent"]; ax.text(i, z + 1.5 if z < 92 else z - 5, f"{round_half_up(z, 1):.1f}%", ha="center", fontsize=9.5, color=INK if z < 92 else "white"); ax.text(i, 103, f"{r['ways']}通り", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}種類" for k in x]); ax.set_xlabel("12種類の動きから選んで使う数（上の数字は選び方の数）"); ax.set_ylabel("選び方の割合（%）"); ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2); ax.set_title("3種類で全部へ行けるのは、選び方の約6%", pad=10)
    save(fig, f"a{NO}_by_kinds.png", SRC + "選び方の全部を数え上げた", y=-.1)

    # ---- 図2：3種類・4種類の内わけ ----
    fig, ax = plt.subplots(figsize=(8.8, 3)); y = [1, 0]
    for yy, r in zip(y, (rows[2], rows[3])):
        left = 0
        for key, col, lab, tc in (("all_orders_ways", BLUE, "全部へ行ける", "white"), ("joined_not_all_ways", "#d5d4cf", "5か所そろっても全部へは行けない", INK), ("not_joined_ways", GRAY, "入れかわらない所がある", INK)):
            w = r[key] / r["ways"] * 100; ax.barh(yy, w, .55, left=left, color=col, label=lab if yy == 1 else None); ax.text(left + w / 2, yy, str(r[key]), ha="center", va="center", fontsize=10, color=tc); left += w
    ax.set_yticks(y); ax.set_yticklabels([f"3種類（{rows[2]['ways']}通り）", f"4種類（{rows[3]['ways']}通り）"]); ax.set_xlim(0, 100); ax.set_ylim(-.45, 1.45); ax.set_xlabel("選び方の割合（%。棒の中の数字は選び方の数）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.3), ncol=3); ax.set_title("行けない選び方の多くは、隣どうしの5か所がそろっていない")
    save(fig, f"a{NO}_why_not.png", SRC + "隣どうしの5か所：1・2番目から5・6番目まで", y=-.24)

    # ---- 図3：5か所そろう3種類の、行ける例と行けない例 ----
    ex = [((4,), (1, 3), (0, 2)), ((0, 2, 4), (1, 3), (2,))]; got = [res[3][tuple(sorted(C.index(m) for m in s))] for s in ex]
    out["example"] = [{"moves": [places(m) for m in s], "orders_reached": g} for s, g in zip(ex, got)]
    assert got[0] == 720 > got[1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for ax, s, g, col in zip(axes, ex, got, (BLUE, GRAY)):
        for r, m in enumerate(s):
            for a in m:
                ax.plot([a + 1, a + 2], [-r, -r], color=INK, lw=3, zorder=1)
            ax.scatter(range(1, 7), [-r] * 6, s=190, color="white", edgecolor=col, linewidth=2, zorder=2)
        ax.set_xlim(.5, 6.5); ax.set_ylim(-2.5, .6); ax.set_yticks([0, -1, -2]); ax.set_yticklabels(["動き1", "動き2", "動き3"]); ax.set_xticks(range(1, 7)); ax.set_xticklabels([f"{j}番目" for j in range(1, 7)], fontsize=9); ax.tick_params(length=0)
        for t in ax.spines.values():
            t.set_visible(False)
        ax.set_title(f"この3種類で行けるのは{g}通り", fontsize=12)
    fig.tight_layout(w_pad=3)
    save(fig, f"a{NO}_two_examples.png", SRC + "線でつないだ2か所を入れかえる。どちらも、隣どうしの5か所が1度は入れかわる")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
