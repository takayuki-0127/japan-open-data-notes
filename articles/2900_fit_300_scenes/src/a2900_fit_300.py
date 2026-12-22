"""2900 書く量の上限に収まる、選ぶ所の数と合流の間隔の組（分かれ道の物語）"""
import json, time
from common import *

NO = 2900
SRC = f"出典：作成者が置いた架空の物語（記事{NO}、乱数の種 {NO}）"


def band(t, nd=4):
    """（平均, 下, 上）を四捨五入して並べる"""
    return [round_half_up(z, nd) for z in t]


def R(x, nd=4):
    return round_half_up(x, nd)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


LIMIT, NS = 300, range(5, 13)


def closed(n, g, opts=2):
    """（式）始まりの1場面＋g回ごとのまとまりの場面＋余りの短いまとまりの場面"""
    part = lambda m: sum(opts ** i for i in range(1, m + 1))
    return 1 + (n // g) * part(g) + part(n % g)


def walk(n, g):
    """素朴な作り：たどれる道を全部たどり、読む場面の名前を集合に入れて数える"""
    seen = {(0, "")}
    for p in range(2 ** n):
        w = format(p, f"0{n}b")
        for k in range(1, n + 1):
            seen.add((k, w[(k - 1) // g * g:k]))
    return len(seen)


def share_band(k, n, z=1.96):
    """割合 k÷n の95%の幅（端の割合でも0〜100%からはみ出さない形）、％"""
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [R(100 * p, 2), R(100 * (c - h), 2), R(100 * (c + h), 2)]


def main():
    t0 = time.time(); out = {"field_check": field()}
    # ---- 式どおりの値（乱数を使わない） ----
    T = {(n, g): make_story("merge", n, every=g)["total"] for n in NS for g in range(1, n + 1)}
    out["formula_checks"] = {"closed_form_same": all(closed(n, g) == v for (n, g), v in T.items()), "walk_all_paths_same": all(walk(n, g) == v for (n, g), v in T.items()),
                             "longer_interval_always_more": all(T[n, g] < T[n, g + 1] for n in NS for g in range(1, n))}
    assert all(out["formula_checks"].values())
    fit = lambda L, X=T: sum(v <= L for v in X.values())
    longest = {n: max(g for g in range(1, n + 1) if T[n, g] <= LIMIT) for n in NS}
    U = {(n, g): make_story("merge", n, 3, every=g)["total"] for n, g in T}
    W = {(n, g): T[n, g] + (n - 1) // g for n, g in T}          # 合流1回につき、合流のための場面を1つ足す数え方
    X = {(n, g): closed(n, g) for n in range(1, 13) for g in range(1, n + 1)}
    f = {"pairs": len(T), "fit_300": fit(LIMIT), "fit_by_limit": {str(L): fit(L) for L in (30, 50, 100, 200, 300, 500, 1000)},
         "longest_interval_300": {str(n): {"interval": g, "scenes": T[n, g], "next_interval_scenes": T.get((n, g + 1))} for n, g in longest.items()},
         "fit_by_choices": {str(n): sum(T[n, g] <= LIMIT for g in range(1, n + 1)) for n in NS},
         "just_over": {str(L): sorted([v, n, g] for (n, g), v in T.items() if v > L)[0] for L in (LIMIT,)},
         "largest_fit": sorted([v, n, g] for (n, g), v in T.items() if v <= LIMIT)[-1],
         "three_options_fit_300": fit(LIMIT, U), "with_merge_scene_fit_300": fit(LIMIT, W),
         "choices_1_to_12": {"pairs": len(X), "fit_300": fit(LIMIT, X)}}
    out["formula"] = f
    write_csv(RES / "all_pairs.csv", [{"choices": n, "interval": g, "scenes": v, "fit_300": int(v <= LIMIT), "scenes_three_options": U[n, g]} for (n, g), v in T.items()])
    write_csv(DATA / "scenes_by_interval.csv", [{"interval": g, **{f"choices_{n}": T.get((n, g), "") for n in NS}} for g in range(1, 13)])

    # ---- 乱数で数えた分：30万字に収まる回の割合（5,000場面以上の組は、いちばん短い500字ずつでも30万字を超えるので数えない） ----
    rng = np.random.default_rng(NO); C = {}
    for k, v in T.items():
        if v < 5000:
            C[k] = int((rng.integers(LEN_LO, LEN_HI + 1, (RUNS, v)).sum(1) <= 300_000).sum())
    out["counted_300000_chars"] = {"runs": RUNS, "pairs_counted": len(C), "pairs_not_counted": [[n, g, T[n, g]] for n, g in T if (n, g) not in C],
                                   "fit_in_95%_of_runs": sum(c >= .95 * RUNS for c in C.values()), "same_pairs_as_formula": {k for k, c in C.items() if c >= .95 * RUNS} == {k for k, v in T.items() if v <= LIMIT},
                                   "always_fit": sum(c == RUNS for c in C.values()), "never_fit": sum(c == 0 for c in C.values()),
                                   "between": [{"choices": n, "interval": g, "scenes": T[n, g], "runs_fit": c, "share_%": share_band(c, RUNS)} for (n, g), c in C.items() if 0 < c < RUNS]}
    write_csv(RES / "chars_300000.csv", [{"choices": n, "interval": g, "scenes": T[n, g], "runs_fit_of_1000": c} for (n, g), c in C.items()])
    with open(RES / "a2900_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    FS = f"出典：作成者が置いた架空の物語（記事{NO}）。乱数を使わない、式どおりの値"

    # 図1：68組の書く場面の数
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    for (n, g), v in T.items():
        ok = v <= LIMIT; ax.add_patch(plt.Rectangle((g - .48, n - .46), .96, .92, color=LIGHT if ok else "#ecebe6")); ax.text(g, n, f"{v:,}", ha="center", va="center", fontsize=10, color=INK if ok else "#6b6a64")
    ax.set_xlim(.4, 12.6); ax.set_ylim(12.6, 4.4); ax.set_xticks(range(1, 13)); ax.set_yticks(list(NS)); ax.tick_params(length=0)
    for z in ax.spines.values():
        z.set_visible(False)
    ax.set_xlabel("合流の間隔（何回ごとに合流するか。選ぶ所の数と同じなら合流なし）"); ax.set_ylabel("選ぶ所の数（回）")
    ax.add_patch(plt.Rectangle((9.3, 4.62), .5, .5, color=LIGHT)); ax.text(9.95, 4.87, "300場面に収まる", va="center", fontsize=10)
    ax.add_patch(plt.Rectangle((9.3, 5.32), .5, .5, color="#ecebe6")); ax.text(9.95, 5.57, "収まらない", va="center", fontsize=10)
    ax.set_title(f"300場面に収まるのは{f['pairs']}組のうち{f['fit_300']}組（マスの数字は書く場面の数）"); save(fig, "a2900_all_pairs.png", FS)

    # 図2：間隔7回と8回
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for g, c in ((6, GRAY), (7, BLUE), (8, ORANGE)):
        ns = [n for n in NS if n >= g]; ys = [T[n, g] for n in ns]; ax.plot(ns, ys, "o-", color=c); ax.text(12.12, ys[-1], f"{g}回ごと", color=c, va="center", fontsize=10.5)
        for n, y in zip(ns, ys):
            up = g == 8 or y > LIMIT; ax.text(n, y + (13 if up else -13), str(y), ha="center", va="bottom" if up else "top", color=c, fontsize=9.5)
    ax.axhline(LIMIT, color=INK, lw=1.2, ls="--"); ax.text(5.6, LIMIT + 8, "上限300場面", fontsize=10.5)
    ax.set_xlim(5.5, 12.9); ax.set_ylim(0, 620); ax.set_xticks(range(6, 13)); ax.set_xlabel("選ぶ所の数（回）"); ax.set_ylabel("書く場面の数")
    ax.set_title("7回ごとなら選ぶ所を増やしても増え方は小さく、8回ごとにすると約2倍"); save(fig, "a2900_interval_7_vs_8.png", FS)

    # 図3：上限を変える
    fig, ax = plt.subplots(figsize=(8, 4.2)); Ls = list(f["fit_by_limit"]); v = list(f["fit_by_limit"].values())
    ax.bar(range(len(Ls)), v, color=[BLUE if L == "300" else LIGHT for L in Ls], width=.62)
    for i, z in enumerate(v):
        ax.text(i, z + 1, f"{z}組", ha="center", fontsize=10.5)
    ax.axhline(f["pairs"], color=GRAY, lw=1.2, ls="--"); ax.text(-.4, f["pairs"] + 1, f"全部で{f['pairs']}組", fontsize=10, color="#6b6a64")
    ax.set_xticks(range(len(Ls))); ax.set_xticklabels([f"{int(L):,}場面" for L in Ls]); ax.set_ylim(0, 76); ax.set_ylabel("収まる組の数"); ax.set_xlabel("書く量の上限")
    ax.set_title("上限を300から500場面にしても、収まる組は1組しか増えない"); save(fig, "a2900_by_limit.png", FS)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
