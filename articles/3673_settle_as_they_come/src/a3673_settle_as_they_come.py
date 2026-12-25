"""3673 会場に来た順に、輪ができしだい成立させるのと、全員そろってからまとめて決めるのとで、取りかえられる人の割合は何ポイント違うのか？（ほしい物の交換会）

共通の場（場の種3669）の1,000回の会を、1人来るごとに成立させる決まりと、50人そろってから決める決まりの2つで組む。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空のデータ（記事3673。場の乱数の種 3669）"


def r6(v):
    """書き出し用に小数6桁へ丸める（中の並びもまとめて）"""
    if isinstance(v, dict):
        return {str(k): r6(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [r6(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return c.round_half_up(v, 6) if isinstance(v, (float, np.floating)) else v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for row in rows:
            f.write(",".join(str(r6(x)) for x in row) + "\n")


def span(rows):
    """作り直しの平均の、いちばん小さい値といちばん大きい値"""
    m = [x[0] for x in rows]
    return [min(m), max(m)]


def whisker(ax, x, v, flat=False):
    """幅の線（INK の細い線）"""
    e = [[v[0] - v[1]], [v[2] - v[0]]]
    ax.errorbar([v[0]] if flat else [x], [x] if flat else [v[0]], **{("xerr" if flat else "yerr"): e}, fmt="none", ecolor=c.INK, elinewidth=1, capsize=3)


def field(kind="base", seed=c.FIELD_SEED, fairs=c.FAIRS, people=50, top=3):
    """置き方ごとの、ほしい品の一覧（会×人×順位）"""
    if kind == "hot40": return c.draw_wants(seed, fairs, people, top, 0.4)
    if kind == "hot60": return c.draw_wants(seed, fairs, people, top, 0.6)
    if kind == "wants2": return c.draw_wants(seed, fairs, people, 2)
    if kind == "wants4": return c.draw_wants(seed, fairs, people, 4)
    if kind == "people30": return c.draw_wants(seed, fairs, 30, top)
    if kind == "people100": return c.draw_wants(seed, min(fairs, 300), 100, top)
    if kind == "vary1to5":       # 書く数が人ごとに1〜5（平均3）
        w = c.draw_wants(seed, fairs, people, 5); k = np.random.default_rng([seed, 2]).integers(1, 6, (fairs, people))
        return [[row[:m] for row, m in zip(a, b)] for a, b in zip(w.tolist(), k)]
    if kind == "circles":        # 25人ずつ2つの好みの組。自分の組の品を9倍選びやすい
        g = np.random.default_rng([seed, 3]).random((fairs, people)).argsort(1).argsort(1) % 2
        wait = -np.log1p(-np.random.default_rng([seed, 0, people]).random((fairs, people, people)))
        wait /= np.where(g[:, :, None] == g[:, None, :], 9.0, 1.0)
        wait[:, np.arange(people), np.arange(people)] = np.inf
        return np.argsort(wait, 2, kind="stable")[:, :, :top]
    return c.draw_wants(seed, fairs, people, top)


CASES = [("base", "主な場"), ("hot40", "人気の品に票の40%"), ("hot60", "人気の品に票の60%"), ("wants2", "書く数2つ"), ("wants4", "書く数4つ"),
         ("people30", "30人"), ("people100", "100人（300回）"), ("vary1to5", "書く数が1〜5"), ("circles", "好みの組が2つ")]
REMAKE = [366901, 366902, 366903, 366904, 366905]


two = lambda w: c.people_in(c.best_short(w, 2))
three = lambda w: c.people_in(c.best_short(w, 3))
anyl = lambda w: c.people_in(c.rings_of(c.best_any(w)))
WAYS = [("two", "2人の組だけ", 2, two, c.BLUE), ("three", "3人の輪まで", 3, three, c.GREEN), ("any", "どんな長さの輪でも", None, anyl, c.ORANGE)]


def compare(W, ways=WAYS):
    """来た順とまとめて決めるのとの、取りかえられた人の割合（%）"""
    n = len(W[0]); o, raw = {}, {}
    for key, _, limit, fn, _ in ways:
        a = np.array([c.people_in(c.as_they_come(w, limit)) for w in W]) / n * 100
        b = np.array([fn(w) for w in W]) / n * 100
        o[key] = {"come": c.mean_band(a), "batch": c.mean_band(b), "diff": c.mean_band(b - a), "fairs_same": int((a == b).sum()),
                  "fairs_batch_more": int((b > a).sum()), "diff_min_max": [float((b - a).min()), float((b - a).max())],
                  "diff_q10_q50_q90": [float(c.q_inv(b - a, q)) for q in (.1, .5, .9)]}
        raw[key] = (a, b)
    return o, raw


def come_any_path(wants, rng):
    """来た順。輪を短い順でなく、でたらめにたどって最初に見つかった輪で成立させる"""
    waiting, tot = set(), 0
    for t in range(len(wants)):
        waiting.add(t); seen = {t}; path = []

        def go(i):
            path.append(i)
            nx = [int(j) for j in wants[i]]; rng.shuffle(nx)
            for j in nx:
                if j == t and i != t: return True
                if j in waiting and j not in seen:
                    seen.add(j)
                    if go(j): return True
            path.pop(); return False
        if go(t): tot += len(path); waiting -= set(path)
    return tot


def come_in_groups(wants, size):
    """size 人来るごとに、待っている人の中で、いちばん多く組める形を決めて成立させる"""
    left, tot = [], 0; n = len(wants)
    for s in range(0, n, size):
        left += range(s, min(n, s + size)); pos = {p: k for k, p in enumerate(left)}
        g = c.best_any([[pos[int(j)] for j in wants[p] if int(j) in pos] for p in left])
        tot += sum(g[k] != k for k in range(len(left))); left = [p for k, p in enumerate(left) if g[k] == k]
    return tot


def by_ten(W, rings_fn):
    """来た順の10人ずつに分けた、取りかえられた割合（%）"""
    m = np.mean([np.isin(np.arange(50), [p for r in rings_fn(w) for p in r]) for w in W], 0)
    return (m.reshape(5, 10).mean(1) * 100).tolist()


def main():
    got = c.rounded(c.field_check())
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    W = field(); base, raw = compare(W); a, b = raw["any"]
    out["main"] = base
    lens = [[len(r) for r in c.as_they_come(w)] for w in W]
    out["come_ring_length"] = c.mean_band([np.mean(r) for r in lens if r])
    rng = np.random.default_rng([3673, 0]); d = np.array([come_any_path(w, rng) * 2 for w in W])
    out["come_any_path"] = {"come": c.mean_band(d), "diff": c.mean_band(b - d), "fairs_batch_not_more": int((b <= d).sum())}
    sizes = [1, 2, 5, 10, 25, 50]; groups = {k: c.mean_band([come_in_groups(w, k) * 2 for w in W]) for k in sizes}
    out["groups"] = groups
    out["groups_closed_part"] = {k: (groups[k][0] - groups[1][0]) / (groups[50][0] - groups[1][0]) for k in sizes}
    tens = {"come": by_ten(W, c.as_they_come), "batch": by_ten(W, lambda w: c.rings_of(c.best_any(w)))}
    out["by_ten_people"] = tens
    print("主", r6(base["any"]), flush=True)
    re = [compare(field(seed=s))[0] for s in REMAKE]
    out["remake"] = {k: {x: span([r[k][x] for r in re]) for x in ("come", "batch", "diff")} for k in ("two", "three", "any")}
    out["remake"]["fairs_batch_more_any"] = [r["any"]["fairs_batch_more"] for r in re]
    cases = {k: base if k == "base" else compare(field(k))[0] for k, _ in CASES}
    out["cases"] = cases
    with open(c.RES / "a3673_main.json", "w", encoding="utf-8") as f:
        json.dump(r6(out), f, ensure_ascii=False, indent=1)
    write_csv(c.RES / "groups.csv", ["people_per_group", "pct", "low", "high", "closed_part"], [[k, *groups[k], out["groups_closed_part"][k]] for k in sizes])
    write_csv(c.RES / "cases.csv", ["case", "limit", "come_pct", "batch_pct", "diff_pt", "diff_low", "diff_high"],
              [[nm, lb, cases[k][w]["come"][0], cases[k][w]["batch"][0], *cases[k][w]["diff"]] for k, nm in CASES for w, lb, *_ in WAYS])
    write_csv(c.DATA / "fairs.csv", ["fair", "come_two", "batch_two", "come_three", "batch_three", "come_any", "batch_any"],
              [[i + 1] + [int(round(raw[k][s][i] / 2)) for k in ("two", "three", "any") for s in (0, 1)] for i in range(len(W))])

    # ---- 図1：3つの決まりで、来た順とまとめて ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for i, (k, lb, _, _, col) in enumerate(WAYS):
        v, u = base[k]["come"], base[k]["batch"]
        ax.bar(i - .2, v[0], .38, color="white", edgecolor=col, hatch="///", linewidth=1.3); ax.bar(i + .2, u[0], .38, color=col, edgecolor=col, linewidth=1.3)
        whisker(ax, i - .2, v); whisker(ax, i + .2, u)
        ax.text(i - .2, v[2] + 1.5, f"{c.round_half_up(v[0], 1)}%", ha="center", fontsize=10); ax.text(i + .2, u[2] + 1.5, f"{c.round_half_up(u[0], 1)}%", ha="center", fontsize=10)
    ax.bar(0, 0, color="white", edgecolor=c.GRAY, hatch="///", label="来た順に成立させる"); ax.bar(0, 0, color=c.GRAY, label="全員そろってからまとめて決める")
    ax.set_xticks(range(3)); ax.set_xticklabels([w[1] for w in WAYS]); ax.set_ylim(0, 108); ax.set_ylabel("取りかえられた人の割合（%）")
    ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_title("来た順の損が大きいのは、長い輪も組める会")
    c.save(fig, "a3673_three_rules.png", SRC + "。会1,000回の平均。縦の細い線は幅")

    # ---- 図2：会ごとの差 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); x = b - a
    ax.hist(x, bins=np.arange(-1, x.max() + 3, 4), color=c.LIGHT, edgecolor="white", label="会1回ずつ")
    ax.axvline(x.mean(), color=c.ORANGE, lw=2, label=f"平均 {c.round_half_up(x.mean(), 1)}ポイント")
    ax.set_xlim(0, None); ax.set_xlabel("まとめて決める割合−来た順の割合（ポイント。どんな長さの輪でも）"); ax.set_ylabel("会の数（1,000回のうち）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("どの会でも、まとめて決めるほうが多い")
    c.save(fig, "a3673_gap_per_fair.png", SRC)

    # ---- 図3：何人ずつまとめるか ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, k in enumerate(sizes):
        last = k == 50
        ax.bar(i, groups[k][0], .6, color=c.ORANGE if last else "white", edgecolor=c.ORANGE, hatch=None if last else "///", linewidth=1.3); whisker(ax, i, groups[k])
        ax.text(i, groups[k][2] + 1.5, f"{c.round_half_up(groups[k][0], 1)}%", ha="center", fontsize=10)
    ax.bar(0, 0, color="white", edgecolor=c.ORANGE, hatch="///", label="来た人から何人かずつ"); ax.bar(0, 0, color=c.ORANGE, label="50人そろってから")
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels([f"{k}人ごと" for k in sizes]); ax.set_ylim(0, 112); ax.set_ylabel("取りかえられた人の割合（%）")
    ax.legend(frameon=False, loc="upper left", fontsize=10, ncol=2); ax.set_title("10人ごとにまとめても、全員そろった会には遠い")
    c.save(fig, "a3673_group_sizes.png", SRC + "。どんな長さの輪でもよい会。そのつど、いちばん多く組める形で成立させる")

    # ---- 図4：置き方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, (k, nm) in enumerate(CASES):
        v = cases[k]["any"]["diff"]; ax.barh(-i, v[0], .62, color=c.ORANGE if k == "base" else c.GRAY); whisker(ax, -i, v, True)
        ax.text(v[2] + .6, -i, f"{c.round_half_up(v[0], 1)}", va="center", fontsize=10)
    ax.barh(0, 0, color=c.ORANGE, label="主な場"); ax.barh(0, 0, color=c.GRAY, label="1つだけ変えた場")
    ax.set_yticks([-i for i in range(len(CASES))]); ax.set_yticklabels([nm for _, nm in CASES]); ax.set_xlim(0, 52)
    ax.set_xlabel("まとめて決める割合−来た順の割合（ポイント）"); ax.legend(frameon=False, loc="lower right", fontsize=10); ax.set_title("場を1つ変えても、差は約29〜37ポイント")
    c.save(fig, "a3673_cases.png", SRC + "。どんな長さの輪でもよい会。横の細い線は幅")


if __name__ == "__main__":
    main()
