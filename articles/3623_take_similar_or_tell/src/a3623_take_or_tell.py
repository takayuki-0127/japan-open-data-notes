"""3623 自分の傘がなかった人が、似た傘を取らずに受付へ言うと、違う傘の人と傘のない人の合計は何%減るのか（傘の取り違え）

共通の場で、自分の傘がない人の決まりだけを「似た傘を必ず取る」と「取らずに受付へ言う」に変え、同じ回どうしで比べる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（記事3623、乱数の種 3621）"
REMAKE = (362101, 362102, 362103, 362104, 362105)

def pc(x):
    """1回の集まりごとの割合（%）"""
    return 100 * x.mean(1)


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def by_hand(d, group, slip, tell, runs):
    """残った傘の一覧から1本ずつ除く、別の作り（照らし合わせ用）。slip・tell は人ごとの表"""
    out = np.full((runs, group.shape[1]), -1)
    for r in range(runs):
        left = list(range(group.shape[1]))
        for i in d["order"][r]:
            like = [u for u in left if group[r, u] == group[r, i] and u != i]
            if i in left:
                j = i if not like or d["slip"][r, i] >= slip[r, i] else like[int(d["pick"][r, i] * len(like))]
            elif tell[r, i] or not like:
                continue
            else:
                j = like[int(d["pick"][r, i] * len(like))]
            out[r, i] = j; left.remove(j)
    return out


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def share(x):
    """割合（%）と幅。真ん中の値は全部の人をまとめた平均（端数の扱いを共通の場の確かめとそろえる）"""
    return (float(100 * x.mean()), *band(pc(x))[1:])


def compare(d, g, **kw):
    """取る決まりと言う決まりを、同じ回で比べる"""
    w = is_wrong(go_home(d, g, **kw)); t = go_home(d, g, tell=True, **kw); x = is_wrong(t); no = t < 0
    a, b = pc(w), pc(x | no); less = ratio_band(b, a)
    return {"take_pct": share(w), "tell_wrong_pct": share(x), "tell_none_pct": share(no), "tell_total_pct": share(x | no), "gap_pt": band(a - b),
            "less_pct": [100 - 100 * less[0], 100 - 100 * less[2], 100 - 100 * less[1]], "wrong_ratio": ratio_band(pc(x), a),
            "runs_less_pct": float(100 * (b < a).mean()), "runs_same_pct": float(100 * (b == a).mean()), "runs_more_pct": float(100 * (b > a).mean())}


def flat(m):
    r = {}
    for k, v in m.items():
        if isinstance(v, (list, tuple)):
            r[k], r[k + "_low"], r[k + "_high"] = map(float, v)
        else:
            r[k] = v
    return r


def main():
    out = {}; check_field(out)
    d = draws(); g = kinds_even(d); n = g.shape
    m = out["main"] = compare(d, g)
    t = go_home(d, g, tell=True); left = PEOPLE - (t >= 0).sum(1)
    out["left_equals_none"] = bool((left == (t < 0).sum(1)).all())        # 残る傘の数と傘のない人の数（作りどおり同じ）
    w = is_wrong(go_home(d, g)).sum(1); z = (is_wrong(t) | (t < 0)).sum(1)
    out["people"] = {"take_wrong": float(w.mean()), "tell_wrong": float(is_wrong(t).sum(1).mean()), "tell_none": float((t < 0).sum(1).mean()), "tell_total": float(z.mean()),
                     "take_q10_50_90": [int(q_inv(w, q)) for q in (.1, .5, .9)], "tell_q10_50_90": [int(q_inv(z, q)) for q in (.1, .5, .9)]}

    # ---- 受付へ言う人の割合 ----
    u = np.random.default_rng([FIELD_SEED, 9]).random(n); rows = []
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        t = go_home(d, g, tell=u < q); a, b = is_wrong(t), t < 0
        rows.append(flat({"tell_share_pct": 100 * q, "wrong_pct": share(a), "none_pct": share(b), "total_pct": share(a | b)}))
    out["by_share"] = rows; write_csv(DATA / "by_tell_share.csv", rows)

    # ---- 決まりを変える ----
    cases = []
    for name, h, kw in (("主な置き方", g, {}), ("取り違え2%", g, {"slip": .02}), ("取り違え10%", g, {"slip": .10}), ("見た目5種類", kinds_even(d, 5), {}),
                        ("見た目20種類", kinds_even(d, 20), {}), ("似た傘1本につき2%", g, {"per_similar": .02}), ("いちばん近い似た傘を取る", g, {"nearest": True}),
                        ("見た目1種類", np.zeros(n, np.int64), {}), ("見た目20種類・取り違え60%", kinds_even(d, 20), {"slip": .60}), ("見た目40種類・取り違え60%", kinds_even(d, 40), {"slip": .60})):
        cases.append({"case": name, **flat(compare(d, h, **kw))})
    out["cases"] = cases; write_csv(RES / "cases.csv", cases)

    # ---- 見た目の種類×取り違えの割合 ----
    grid = []
    for k in (1, 5, 10, 20, 40):
        for p in (.02, .05, .10, .30, .60):
            c = compare(d, kinds_even(d, k), slip=p)
            grid.append({"kinds": k, "slip_pct": 100 * p, **{f: v for f, v in flat(c).items() if f.split("_")[0] in ("take", "gap", "less") or f.startswith("tell_total")}})
    out["grid"] = grid; write_csv(DATA / "grid.csv", grid)
    out["grid_less_min_max"] = [min(r["less_pct"] for r in grid), max(r["less_pct"] for r in grid)]
    out["grid_gap_low_min"] = min(r["gap_pt_low"] for r in grid)

    # ---- 場の作り直し5通り ----
    redo = []
    for s in REMAKE:
        e = draws(s); c = compare(e, kinds_even(e)); c2 = compare(e, kinds_even(e, 40), slip=.60)
        redo.append({"seed": s, **{k: c[k][0] for k in ("take_pct", "tell_wrong_pct", "tell_none_pct", "tell_total_pct", "gap_pt", "less_pct")},
                     "kinds40_slip60_gap_pt": c2["gap_pt"][0], "kinds40_slip60_less_pct": c2["less_pct"][0]})
    out["remake"] = span([{k: v for k, v in r.items() if k != "seed"} for r in redo]); write_csv(RES / "remake.csv", redo)

    # ---- 別の作りとの照らし合わせ ----
    same = 0; part = {k: v[:300] for k, v in d.items()}; p = np.full(n, SLIP)
    for q in (False, True):
        same += int((by_hand(d, g, p, np.full(n, q), 300) == go_home(part, g[:300], tell=q)).all())
    out["by_hand"] = {"runs": 300, "settings": 2, "settings_all_equal": same}; assert same == 2
    write_json("a3623_main.json", out)
    f2 = lambda v: f"{round_half_up(v, 2):.2f}%"

    # ---- 図1：2つの決まり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar([0], [m["take_pct"][0]], .5, color=BLUE, label="違う傘の人（似た傘を取る）")
    ax.bar([1], [m["tell_wrong_pct"][0]], .5, color=ORANGE, label="違う傘の人（受付へ言う）")
    ax.bar([1], [m["tell_none_pct"][0]], .5, bottom=[m["tell_wrong_pct"][0]], color=PURPLE, label="傘のない人")
    for x, k in ((0, "take_pct"), (1, "tell_total_pct")):
        v = m[k]; ax.errorbar([x], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4); ax.text(x, v[2] + .25, ("" if x == 0 else "合計 ") + f2(v[0]), ha="center", fontsize=10.5)
    ax.text(1, m["tell_wrong_pct"][0] / 2, f2(m["tell_wrong_pct"][0]), ha="center", va="center", color="white", fontsize=10)
    ax.text(1, m["tell_wrong_pct"][0] + m["tell_none_pct"][0] / 2, f2(m["tell_none_pct"][0]), ha="center", va="center", color="white", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["似た傘を取る", "取らずに受付へ言う"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 13.5); ax.set_ylabel("60人のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center"); ax.set_title("合計は少し減り、違う傘の人は半分以下になる")
    save(fig, "a3623_two_rules.png", SRC + "。60人・見た目10種類・取り違え5%、20,000回の平均。線は平均の幅")

    # ---- 図2：言う人の割合 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(5); a = np.array([r["wrong_pct"] for r in rows]); b = np.array([r["none_pct"] for r in rows])
    ax.bar(x, a, .6, color=[BLUE] + [ORANGE] * 4); ax.bar(x, b, .6, bottom=a, color=PURPLE)
    for xi, r in zip(x, rows):
        ax.text(xi, r["total_pct"] + .2, f2(r["total_pct"]), ha="center", fontsize=10)
    for c, lab in ((BLUE, "違う傘の人（全員が似た傘を取る）"), (ORANGE, "違う傘の人（言う人がいる）"), (PURPLE, "傘のない人")):
        ax.bar([0], [0], color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['tell_share_pct']:.0f}%" for r in rows]); ax.set_xlabel("自分の傘がないとき、受付へ言う人の割合"); ax.set_ylabel("60人のうちの割合（%）"); ax.set_ylim(0, 13)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center"); ax.set_title("受付へ言う人が増えるほど、合計は少しずつ減る")
    save(fig, "a3623_tell_share.png", SRC + "。60人・見た目10種類・取り違え5%、20,000回の平均。棒の上は合計")

    # ---- 図3：減り方の表 ----
    ks, ps = (1, 5, 10, 20, 40), (2, 5, 10, 30, 60); v = np.array([r["less_pct"] for r in grid]).reshape(5, 5)
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); im = ax.imshow(v, cmap=LinearSegmentedColormap.from_list("o", ["#ffffff", ORANGE]), vmin=0, vmax=50, aspect="auto")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{round_half_up(v[i, j], 1):.1f}%".replace("-", "−"), ha="center", va="center", fontsize=10.5, color=INK, fontweight="bold" if (i, j) == (2, 1) or v[i, j] < 0 else None)
    ax.add_patch(plt.Rectangle((.5, 1.5), 1, 1, fill=False, ec=BLUE, lw=2.5))
    for i, j in zip(*np.nonzero(v < 0)):
        ax.add_patch(plt.Rectangle((j - .47, i - .47), .94, .94, fill=False, ec=BROWN, lw=2.5, ls="--"))
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{p}%" for p in ps]); ax.set_yticks(range(5)); ax.set_yticklabels([f"{k}種類" for k in ks]); ax.set_xlabel("1回の取り違えの割合"); ax.set_ylabel("見た目の種類")
    fig.colorbar(im, ax=ax, label="合計の減り方（%）"); ax.set_title("種類も間違いも多い場では減り方が小さく、逆に増える所もある")
    save(fig, "a3623_grid.png", SRC + "。60人、20,000回。青い枠は主な置き方、茶色の点線の枠は合計が増えた所")


if __name__ == "__main__":
    main()
