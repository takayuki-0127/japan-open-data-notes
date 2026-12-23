"""3576 増える所に多く空きを残すと、見込みが当たったときと外れたときで、ずらす本は同じ空きの棚の何倍になるか（棚の空き）

共通の場（場の種3573）の棚の空き1,200冊分を、見込んだ分野の割合で分け、同じ800冊を足す。この場面の乱数は引かない。
4つのよく増える分野のうち、いくつ当たれば同じ空きより少なくなるかも数える。
"""
import bisect, csv, json, time
from common import *

REMAKE = [357301, 357302, 357303, 357304, 357305]    # 場を作り直す5通りの種
SRC = "出典：作成者が置いた架空の棚（乱数の種 3573）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def places(kind="base", seed=FIELD_SEED):
    """置き方ごとの、増える本の番号の場所［棚×1,200冊］と、よく増える分野の並び"""
    order, u = draw_field(seed)
    if kind == "even":                 # 均等に増える
        return u, order
    if kind == "lump":                 # よく増える4つの分野が隣どうしに続く
        s = np.argsort(order, 1)[:, 0] % (FIELDS - HOT + 1); w = np.full(order.shape, (1 - HOT_SHARE) / (FIELDS - HOT))
        np.put_along_axis(w, s[:, None] + np.arange(HOT), HOT_SHARE / HOT, 1); return number_place(u, w), order
    if kind == "scatter":              # よく増える所が、1段ぶんずつ20か所に散らばる
        o = np.random.default_rng([seed, 2]).random((SHELVES, 100)).argsort(1); w = np.full(o.shape, (1 - HOT_SHARE) / 80)
        np.put_along_axis(w, o[:, :20], HOT_SHARE / 20, 1); return number_place(u, w), order
    if kind == "change":               # 400冊のあと、よく増える分野が別の4つに入れかわる
        x = number_place(u, field_weight(order)); x[:, 400:] = number_place(u[:, 400:], field_weight(order, skip=HOT)); return x, order
    return number_place(u, field_weight(order, share={"base": HOT_SHARE, "weak": .35, "strong": .65}[kind])), order


def naive_books(x, first):
    """別の作り：1つの棚を、番号の並んだ段ごとの一覧で持ち、1冊ずつ入れて、あふれたら実際に隣の段へ手渡していく。
    返り値：1冊ごとの、段から段へ移した本の数（番号の順が崩れていないことも確かめる）"""
    start = int(np.sum(first)); key = [(i + 1) / start for i in range(start)]; tiers, q = [], 0
    for c in first:
        tiers.append(key[q:q + int(c)]); q += int(c)
    out = []
    for v in x:
        a = max([t for t, b in enumerate(tiers) if b and b[0] <= v], default=0)
        b = min([t for t, c in enumerate(tiers) if c and c[-1] > v], default=TIERS - 1)
        free = [t for t in range(a, b + 1) if len(tiers[t]) < CAP]; moves = 0
        if free:
            bisect.insort(tiers[free[0]], v)
        else:
            room = [t for t in range(TIERS) if len(tiers[t]) < CAP]
            go = min(room, key=lambda t: (t - b if t > b else a - t, t < a))
            if go > b:
                bisect.insort(tiers[b], v)
                for t in range(b, go):
                    tiers[t + 1].insert(0, tiers[t].pop()); moves += 1
            else:
                bisect.insort(tiers[a], v)
                for t in range(a, go, -1):
                    tiers[t - 1].append(tiers[t].pop(0)); moves += 1
        out.append(moves)
    flat = [k for t in tiers for k in t]; assert flat == sorted(flat)
    return out


def span(v):
    return [float(min(v)), float(max(v))]


def spread(x):
    return {"min": float(np.min(x)), "p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(np.max(x))}


def tx(v, nd):
    """四捨五入して3桁ごとに区切った文字"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, x, v, nd=1, width=.6, size=10, unit="", up=.02, **kw):
    """幅の線と数字を付けた棒。v は（値・幅の下・幅の上）の並び"""
    top = max(t[2] for t in v); ax.bar(x, [t[0] for t in v], width, **kw)
    ax.errorbar(x, [t[0] for t in v], [[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + top * up, tx(t[0], nd) + unit, ha="center", fontsize=size)


NAMES = {"base": "主な置き方", "even": "均等に増える", "weak": "偏りが弱い（35%）", "strong": "偏りが強い（65%）", "lump": "4分野が隣どうし", "scatter": "20か所に散らばる", "change": "途中で入れかわる"}


NAMES6 = [k for k in NAMES if k not in ("even", "change")]


def plans(kind, seed, order, start=START):
    """空きの分け方ごとの、段ごとの始めの冊数。当たり・外れ・半分の見込みは、増え方の作りに合わせて置く"""
    if kind == "lump":                  # 続いた4分野。外れは8分野、半分は2分野だけ、空いている側へずらす
        first = np.argsort(order, 1)[:, 0] % (FIELDS - HOT + 1); w = []
        for move in (0, 8, 2):
            s = np.where(first + move <= FIELDS - HOT, first + move, first - move); v = np.full(order.shape, (1 - HOT_SHARE) / (FIELDS - HOT))
            np.put_along_axis(v, s[:, None] + np.arange(HOT), HOT_SHARE / HOT, 1); w.append(v)
    elif kind == "scatter":             # 1段ぶんずつ20か所。外れは別の20か所、半分は10か所だけ同じ
        o = np.random.default_rng([seed, 2]).random((SHELVES, 100)).argsort(1); w = []
        for q in (0, 20, 10):
            v = np.full(o.shape, (1 - HOT_SHARE) / 80); np.put_along_axis(v, o[:, q:q + 20], HOT_SHARE / 20, 1); w.append(v)
    else:
        share = {"weak": .35, "strong": .65}.get(kind, HOT_SHARE); w = [field_weight(order, share=share, skip=q) for q in (0, HOT, HOT // 2)]
    return {"same": even_start(start)} | {k: planned_start(v, start) for k, v in zip(("right", "wrong", "half"), w)}


def run(plan, x, start=START):
    r = insert_rank(x[:, :ADD], start); return {k: put_books(r, v)[0] for k, v in plan.items()}


def table(got):
    s = {k: total_moved(m) for k, m in got.items()}
    return {k: {"moved": mean_band(v), "ratio": ratio_band(v, s["same"])} for k, v in s.items()}


def main():
    t0 = time.time(); out = {"field_check": check()}; x, order = places(); plan = plans("base", FIELD_SEED, order)
    plan |= {"hit1": planned_start(field_weight(order, skip=3)), "hit3": planned_start(field_weight(order, skip=1)), "soft_right": planned_start(field_weight(order, share=.35)), "soft_wrong": planned_start(field_weight(order, share=.35, skip=HOT))}
    got = run(plan, x); s = {k: total_moved(m) for k, m in got.items()}; f = {k: first_full(m) for k, m in got.items()}
    out["main"] = table(got); out["same_over_right"] = ratio_band(s["same"], s["right"])
    for k in got:
        g = got[k]; out["main"][k] |= {"first": mean_band(f[k]), "overflow_pct": 100 * float((g > 0).mean()), "per_overflow": float(g[g > 0].mean())}
    out["hits"] = [dict(hit=h, plan=k, moved=out["main"][k]["moved"], ratio=out["main"][k]["ratio"], less_shelves=int((s[k] < s["same"]).sum()), more_shelves=int((s[k] > s["same"]).sum())) for h, k in enumerate(("wrong", "hit1", "half", "hit3", "right"))]
    out["start_books_per_tier"] = [int(plan["right"].min()), int(plan["right"].max())]
    out["remake"] = []
    for z in REMAKE:
        y, o = places(seed=z); p = plans("base", z, o) | {"hit1": planned_start(field_weight(o, skip=3)), "hit3": planned_start(field_weight(o, skip=1))}
        t = table(run(p, y)); out["remake"].append(dict(seed=z, same=t["same"]["moved"][0], right=t["right"]["moved"][0], wrong=t["wrong"]["moved"][0], **{f"ratio_{k}": t[k]["ratio"][0] for k in ("right", "wrong", "hit1", "half", "hit3")}))
    out["remake_span"] = {k: span([r[k] for r in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    out["kinds"] = []
    for k in NAMES6:
        t = out["main"] if k == "base" else table(run(plans(k, FIELD_SEED, places(k)[1]), places(k)[0])); out["kinds"].append(dict(name=NAMES[k], **{c: {q: t[c][q] for q in ("moved", "ratio")} for c in ("same", "right", "half", "wrong")}))
    t = table(run(plans("base", FIELD_SEED, order, 2400), x, 2400)); out["kinds"].append(dict(name="始めの詰め60%", **{c: t[c] for c in ("same", "right", "half", "wrong")}))
    two = {k: plan[k] for k in ("same", "right")}
    out["against"] = {k: table(run(two, places(k)[0])) for k in ("even", "change")}    # 均等に増える棚／400冊のあとで分野が入れかわる棚に、偏りを見込んで空きを分ける
    g = run(two, places("change")[0]); out["change_by_half"] = {k: [float(m[:, :400].sum(1).mean()), float(m[:, 400:].sum(1).mean())] for k, m in g.items()}
    r = 0
    for k in ("right", "wrong"):
        r += sum(naive_books(x[q, :ADD], plan[k][q]) == got[k][q].tolist() for q in range(10))
    out["naive"] = {"shelves": 10, "plans": 2, "same": int(r)}
    dump(RES / "a3576_main.json", out)
    write_csv(RES / "hits.csv", [dict(hit=r["hit"], moved=r["moved"][0], ratio=r["ratio"][0], ratio_low=r["ratio"][1], ratio_high=r["ratio"][2], less_shelves=r["less_shelves"]) for r in out["hits"]])
    write_csv(RES / "kinds.csv", [{"name": r["name"]} | {f"{c}_{q}": r[c][q][0] for c in ("same", "right", "half", "wrong") for q in ("moved", "ratio")} for r in out["kinds"]])
    write_csv(DATA / "moved_by_shelf.csv", [dict(shelf=q + 1, **{k: int(s[k][q]) for k in ("same", "right", "hit3", "half", "hit1", "wrong")}) for q in range(SHELVES)])
    write_csv(DATA / "shelf1_start.csv", [dict(tier=q + 1, same=int(plan["same"][q]), right=int(plan["right"][0, q]), wrong=int(plan["wrong"][0, q])) for q in range(TIERS)])

    a = out["main"]; miss = dict(color="white", edgecolor=ORANGE, hatch="///", lw=1.4)
    # 図1：同じ空き・当たり・外れ
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    for i, (k, kw, l) in enumerate((("same", dict(color=BLUE), "どの段も同じ空き"), ("right", dict(color=ORANGE), "見込みが当たる"), ("wrong", miss, "見込みが外れる"))):
        v = a[k]["moved"]; bars(ax, [i], [v], nd=1, up=0, label=l, **kw); ax.texts[-1].remove(); ax.text(i, v[2] + 45, f"{tx(v[0], 1)}冊" + ("" if k == "same" else f"\n（{tx(a[k]['ratio'][0], 3 if k == 'right' else 2)}倍）"), ha="center", fontsize=10.5)
        ax.scatter([i + .38] * 5, [r[k] for r in out["remake"]], color=GRAY, s=16, label="作り直し5通り" if i == 2 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["どの段も同じ空き", "当たり\n（4分野とも合う）", "外れ\n（4分野とも違う）"]); ax.set_ylim(0, 2650); ax.set_ylabel("800冊を足すまでにずらす本（冊）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("空きを見込みで分けると、当たれば大きく減り、外れると約3倍", fontsize=12.5); save(fig, "a3576_right_and_wrong.png", SRC + "。棚1,000通りの平均。細い線は幅")
    # 図2：いくつ当たるか
    fig, ax = plt.subplots(figsize=(8, 4.7)); ax.axhline(1, color=BLUE, lw=2, label="どの段も同じ空き（1倍）")
    for r in out["hits"]:
        bars(ax, [r["hit"]], [r["ratio"]], nd=2 if r["hit"] < 4 else 3, up=0, **(miss if r["hit"] == 0 else dict(color=ORANGE))); ax.texts[-1].remove(); ax.text(r["hit"], r["ratio"][2] + .06, tx(r["ratio"][0], 2 if r["hit"] < 4 else 3) + "倍", ha="center", fontsize=10.5)
        ax.scatter([r["hit"] + .38] * 5, [q["ratio_" + r["plan"]] for q in out["remake"]], color=GRAY, s=14, label="作り直し5通り" if r["hit"] == 0 else None, zorder=4)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{h}つ" for h in range(5)]); ax.set_xlabel("よく増える4分野のうち、見込みが当たった数"); ax.set_ylabel("ずらす本（同じ空きの棚の何倍か）"); ax.set_ylim(0, 3.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("4分野が離ればなれのこの場では、3つ以上当たると同じ空きより少ない", fontsize=12.5); save(fig, "a3576_hits.png", SRC + "。棚1,000通りの平均。細い線は幅。0つは白抜き")
    # 図3：増え方を変える
    fig, ax = plt.subplots(figsize=(9, 4.9)); p = np.arange(len(out["kinds"]))
    for d, k, kw, l in ((-.27, "right", dict(color=ORANGE), "当たり"), (0, "half", dict(color="#f5b39a"), "半分だけ当たり"), (.27, "wrong", miss, "外れ")):
        for i, r in zip(p, out["kinds"]):
            v = r[k]["ratio"]; low = k == "half" and v[0] < 1; bars(ax, [i + d], [v], width=.25, nd=2, up=0, label=l if i == 0 else None, **(kw | dict(color=BROWN) if low else kw)); ax.texts[-1].remove(); ax.text(i + d, v[2] + .07, tx(v[0], 2 if v[0] >= .01 else 3), ha="center", fontsize=8.5)
    ax.axhline(1, color=BLUE, lw=1.8, label="どの段も同じ空き（1倍）"); ax.bar([0], [0], color=BROWN, label="半分の当たりでも1倍を下回る"); ax.set_xticks(p); ax.set_xticklabels([r["name"].replace("（", "\n（").replace("4分野が", "4分野が\n").replace("20か所に", "20か所に\n").replace("詰め60", "詰め\n60") for r in out["kinds"]], fontsize=9.5)
    ax.set_ylim(0, 5.4); ax.set_ylabel("ずらす本（同じ空きの棚の何倍か）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("半分だけ当たる見込みは、増え方の置き方で1倍の上にも下にもなる", fontsize=12.5); save(fig, "a3576_kinds.png", SRC + "。棚1,000通りの平均。細い線は幅")
    # 図4：1つ目の棚の始めの冊数
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True); t = np.arange(1, 101); hot = sorted((order[0, :HOT]).tolist())
    edge = lambda w: np.interp(np.arange(FIELDS + 1) / FIELDS * START, np.r_[0, np.cumsum(w)], np.arange(TIERS + 1))
    for ax, n, kw, l in ((axes[0], plan["same"], dict(color=BLUE), "どの段も同じ空き"), (axes[1], plan["right"][0], dict(color=ORANGE), "当たり"), (axes[2], plan["wrong"][0], dict(color="white", edgecolor=ORANGE, hatch="///", lw=.6), "外れ")):
        ax.bar(t, n, 1, **kw); e = edge(n)
        for i, h in enumerate(hot):
            ax.axvspan(e[h] + .5, e[h + 1] + .5, ymin=.93, ymax=.99, color=INK, label="よく増える分野の場所" if i == 0 and ax is axes[0] else None)
        ax.axhline(CAP, color=INK, lw=.8, ls=":"); ax.set_ylim(0, 48); ax.set_yticks([0, 20, 40]); ax.set_ylabel("始めの本（冊）"); ax.set_title(l, fontsize=10.5, loc="left")
    axes[2].set_xlabel("段（1〜100）"); axes[2].set_xlim(.5, 100.5); fig.suptitle("空きの分け方の例（1つ目の棚）", fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .98)); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.99, .96), frameon=False, fontsize=9.5)
    save(fig, "a3576_shelf1_start.png", SRC + "。1つ目の棚の例。点線は1段に入る40冊。黒い帯は、増える本の半分が入る4分野"); print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
