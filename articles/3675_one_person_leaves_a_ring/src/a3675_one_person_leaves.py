"""3675 いちばん多く組める輪で決めたあとに1人が抜けると、同じ輪のほかの何人が取りかえられなくなり、組み直すと何人で済むのか？（ほしい物の交換会）

共通の場（場の種3669）の会を1回組んでから、でたらめに選んだ10人を1人ずつ別々に抜けさせる。抜けた人の品も会場からなくなる。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c

SRC = "出典：作成者が置いた架空のデータ（記事3675。場の乱数の種 3669、抜ける人の乱数の種 3675）"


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


def split_short(wants, get):
    """同じ人数のまま輪を短く分ける：同じ輪の2人が互いの受け取る品もほしいなら、受け取る品を入れかえて輪を2つにする"""
    w = [set(map(int, x)) for x in wants]; get = list(get); go = True
    while go:
        go = False
        for ring in sorted(c.rings_of(get), key=len, reverse=True):
            best = None
            for x, y in itertools.combinations(range(len(ring)), 2):
                i, j = ring[x], ring[y]
                if get[j] in w[i] and get[i] in w[j] and get[j] != i and get[i] != j:
                    k = min(y - x, len(ring) - y + x)
                    if best is None or k > best[0]: best = (k, i, j)
            if best:
                _, i, j = best; get[i], get[j] = get[j], get[i]; go = True; break
    return get


def others(get):
    """人ごとの、同じ輪のほかの人の数（輪に入っていなければ0）"""
    size = [0] * len(get)
    for r in c.rings_of(get):
        for p in r: size[p] = len(r) - 1
    return size


def leave(W, seed=0, each=10):
    """1つの会で each 人を1人ずつ別々に抜けさせ、会ごとに平均する"""
    n = len(W[0]); order = np.random.default_rng([3675, seed]).random((len(W), n)).argsort(1)[:, :each]; row, every = [], []
    for f, (w, ps) in enumerate(zip(W, order)):
        g = c.best_any(w); tot = sum(x != i for i, x in enumerate(g)); h = split_short(w, g)
        assert sum(x != i for i, x in enumerate(h)) == tot and all(x == i or x in list(map(int, w[i])) for i, x in enumerate(h))
        size, size2, v = others(g), others(h), []
        for p in map(int, ps):
            g2 = c.best_any([[int(j) for j in x if int(j) != p] if i != p else [] for i, x in enumerate(w)])
            v.append((size[p], tot - (g[p] != p) - sum(x != i for i, x in enumerate(g2)), size2[p],
                      sum(g2[i] != g[i] and g[i] != i for i in range(n) if i != p), g[p] == p))
        row.append(np.mean(v, 0)); every += [(f + 1, p + 1, *x) for p, x in zip(map(int, ps), v)]
    a, L = np.array(row), np.array(every); u, k = np.unique(L[:, 3], return_counts=True)
    return {"others_in_ring": c.mean_band(a[:, 0]), "after_redo": c.mean_band(a[:, 1]), "redo_over_others": c.ratio_band(a[:, 1], a[:, 0]),
            "others_in_short_ring": c.mean_band(a[:, 2]), "receive_changes": c.mean_band(a[:, 3]), "left_person_not_in_ring_pct": 100 * float(L[:, 6].mean()),
            "others_q10_q50_q90": [int(c.q_inv(L[:, 2], q)) for q in (.1, .5, .9)], "receive_changes_q10_q50_q90": [int(c.q_inv(L[:, 5], q)) for q in (.1, .5, .9)],
            "receive_changes_zero_pct": 100 * float((L[:, 5] == 0).mean()),
            "redo_same_as_leaving_pct": 100 * float((L[:, 2] == L[:, 3]).mean()), "redo_worse_than_leaving_pct": 100 * float((L[:, 2] < L[:, 3]).mean()),
            "redo_loss_pct": dict(zip(u.astype(int).tolist(), (100 * k / len(L)).tolist()))}, L


def other_numbering(W):
    """品の番号を付けかえてから組み、同じ人数の別の組み方を1つ採る。だれが抜けるかを50人全部で平均した「同じ輪のほかの人」を、もとの組み方と比べる"""
    rng = np.random.default_rng([3675, 0, 1]); a, b = [], []
    for w in W:
        n = len(w); new = rng.permutation(n); x = [None] * n
        for i in range(n): x[new[i]] = [int(new[int(j)]) for j in w[i]]
        g, h = c.best_any(w), c.best_any(x); assert sum(v != i for i, v in enumerate(g)) == sum(v != i for i, v in enumerate(h))
        a.append(np.mean(others(g))); b.append(np.mean(others(h)))
    a, b = np.array(a), np.array(b)
    return {"first_way": c.mean_band(a), "other_way": c.mean_band(b), "gap_per_fair": c.mean_band(np.abs(a - b)), "fairs_gap_5_or_more": int((np.abs(a - b) >= 5).sum())}


def main():
    got = c.rounded(c.field_check())
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    assert out["field_check"]["all_equal"]
    W = field(); base, L = leave(W); out["main"] = base; out["other_numbering"] = other_numbering(W)
    print("主", r6(base), r6(out["other_numbering"]), flush=True)
    re = [leave(field(seed=s), 101 + k, 5)[0] for k, s in enumerate(REMAKE)]
    out["remake"] = {k: span([r[k] for r in re]) for k in ("others_in_ring", "after_redo", "redo_over_others", "others_in_short_ring", "receive_changes")}
    cases = {k: base if k == "base" else leave(field(k), 0, 3)[0] for k, _ in CASES}; out["cases"] = cases
    with open(c.RES / "a3675_main.json", "w", encoding="utf-8") as f:
        json.dump(r6(out), f, ensure_ascii=False, indent=1)
    write_csv(c.RES / "cases.csv", ["case", "others_in_ring", "others_low", "others_high", "after_redo", "after_redo_low", "after_redo_high", "others_in_short_ring", "receive_changes"],
              [[nm, *cases[k]["others_in_ring"], *cases[k]["after_redo"], cases[k]["others_in_short_ring"][0], cases[k]["receive_changes"][0]] for k, nm in CASES])
    write_csv(c.DATA / "each_leave.csv", ["fair", "person", "others_in_ring", "loss_after_redo", "others_in_short_ring", "receive_changes", "not_in_ring"], L.astype(int).tolist())

    # ---- 図1：困る人の数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for i, (k, lb, st) in enumerate((("others_in_ring", "そのまま\n（この選び方の輪）", {"color": c.ORANGE}), ("others_in_short_ring", "そのまま\n（輪を短く分けた）", {"color": "white", "edgecolor": c.ORANGE, "hatch": "///"}),
                                     ("after_redo", "残った49人で\n組み直す", {"color": "white", "edgecolor": c.ORANGE}))):
        v = base[k]; ax.bar(i, v[0], .55, linewidth=1.4, label=lb.replace("\n", ""), **st); whisker(ax, i, v)
        ax.text(i, v[2] + .6, f"{c.round_half_up(v[0], 1)}人", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["そのまま\n（この選び方の輪）", "そのまま\n（輪を短く分けた）", "残った49人で\n組み直す"]); ax.set_xlim(-.6, 2.6)
    ax.set_ylim(0, 28); ax.set_ylabel("抜けた人のほかに減る人（人）"); ax.legend(frameon=False, fontsize=10); ax.set_title("1人抜けると20人あまりが止まり、組み直せば1人未満")
    c.save(fig, "a3675_people_stopped.png", SRC + "。縦の細い線は幅")

    # ---- 図2：抜けた1回ごとの分かれ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2)); n = len(L)
    axes[0].hist(L[:, 2], bins=np.arange(-.5, 50, 5), weights=np.full(n, 100 / n), color=c.LIGHT, edgecolor="white", label="抜けた1回ずつ"); m = base["others_in_ring"][0]
    axes[0].axvline(m, color=c.ORANGE, lw=2, label=f"平均 {c.round_half_up(m, 1)}人"); axes[0].set_xlabel("同じ輪のほかの人（人）"); axes[0].set_ylabel("抜けた回の割合（%）"); axes[0].set_title("そのままなら、数人から40人あまり", fontsize=12); axes[0].legend(frameon=False, fontsize=9.5); axes[0].set_ylim(0, 25)
    p = base["redo_loss_pct"]; ks = sorted(p)
    axes[1].bar(range(len(ks)), [p[k] for k in ks], .6, color="white", edgecolor=c.ORANGE, linewidth=1.4, label="組み直したあと")
    for i, k in enumerate(ks): axes[1].text(i, p[k] + 1.2, f"{c.round_half_up(p[k], 2)}%", ha="center", fontsize=9)
    axes[1].set_xticks(range(len(ks))); axes[1].set_xticklabels([f"{k}人" if k >= 0 else "1人増" for k in ks]); axes[1].set_ylim(0, 85); axes[1].set_xlabel("減る人（抜けた本人は数えない）"); axes[1].set_title("組み直せば、7割あまりの回で0人", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5)
    c.save(fig, "a3675_each_leave.png", SRC)

    # ---- 図3：組み直しの裏側 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.hist(L[:, 5], bins=np.arange(-.5, 50, 1), weights=np.full(n, 100 / n), color=c.LIGHT, label="抜けた1回ずつ"); m = base["receive_changes"][0]
    ax.axvline(m, color=c.BROWN, lw=2, label=f"平均 {c.round_half_up(m, 1)}人"); ax.set_xlim(-1, 49); ax.set_xlabel("受け取る品が変わるか、なくなる人（人。抜けた本人は数えない）"); ax.set_ylabel("抜けた回の割合（%）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("組み直すと、受け取る品は10人あまりで変わる")
    c.save(fig, "a3675_changed_items.png", SRC)

    # ---- 図4：置き方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, key, tt, lim in ((axes[0], "others_in_ring", "そのまま：同じ輪のほかの人", 50), (axes[1], "after_redo", "組み直したあとに減る人", 1.1)):
        for i, (k, nm) in enumerate(CASES):
            v = cases[k][key]; col = c.ORANGE if k == "base" else c.GRAY
            ax.barh(-i, v[0], .62, color=col if ax is axes[0] else "white", edgecolor=col, linewidth=1.4); whisker(ax, -i, v, True); ax.text(v[2] + lim * .015, -i, f"{c.round_half_up(v[0], 1 if lim > 5 else 2)}", va="center", fontsize=9.5)
        ax.set_xlim(0, lim); ax.set_xlabel("人（左右で目盛りが違う）"); ax.set_title(tt, fontsize=12)
    axes[0].barh(0, 0, color=c.ORANGE, label="主な場"); axes[0].barh(0, 0, color=c.GRAY, label="1つだけ変えた場"); axes[0].legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.3), ncol=2)
    axes[0].set_yticks([-i for i in range(len(CASES))]); axes[0].set_yticklabels([nm for _, nm in CASES])
    c.save(fig, "a3675_cases.png", SRC + "。横の細い線は幅", y=-0.12)


if __name__ == "__main__":
    main()
