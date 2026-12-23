"""3574 どの段も同じ空きを残した棚で、増え方が番号で偏ると、最初にあふれる時期とずらす本は、均等に増えるときとどれだけ違うか（棚の空き）

共通の場（場の種3573）の、偏る増え方と均等な増え方を比べる。増える本1冊ごとに同じ乱数を使う。この場面の乱数は引かない。
偏りの強さが同じでも、よく増える所が続くか散らばるかで、ずらす本がどれだけ違うかも数える。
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


STEPS = tuple(range(100, ADD + 1, 100))


def run(kind="base", seed=FIELD_SEED, start=START):
    x, _ = places(kind, seed); return x[:, :ADD], put_books(insert_rank(x[:, :ADD], start), even_start(start))[0]


def compare(e, m):
    fe, fm, se, sm = first_full(e), first_full(m), total_moved(e), total_moved(m)
    return {"first_even": mean_band(fe), "first": mean_band(fm), "first_ratio": ratio_band(fm, fe), "moved_even": mean_band(se), "moved": mean_band(sm), "moved_ratio": ratio_band(sm, se)}


def inside(m):
    """ずらす本の内わけ：あふれた本の割合（%）、あふれた1回に送った本の平均、いちばん多く送った1回"""
    return {"overflow_pct": 100 * float((m > 0).mean()), "per_overflow": float(m[m > 0].mean()), "max_push": int(m.max())}


def main():
    t0 = time.time(); out = {"field_check": check()}; xe, e = run("even"); x, m = run(); fe, f, se, s = first_full(e), first_full(m), total_moved(e), total_moved(m)
    out["main"] = compare(e, m) | {"formula": [formula_first([.01] * 100, 12), formula_first([.025] * 20 + [.00625] * 80, 12)]}
    out["inside"] = {"even": inside(e), "uneven": inside(m)}
    out["shelves"] = {"uneven_not_earlier": int((f >= fe).sum()), "uneven_not_more_moved": int((s <= se).sum()), "even_never": int((fe > ADD).sum()), "even_zero_moved": int((se == 0).sum()), "first_even": spread(fe), "first_uneven": spread(f), "moved_even": spread(se), "moved_uneven": spread(s)}
    out["steps"] = [dict(added=k, even=mean_band(total_moved(e, k)), uneven=mean_band(total_moved(m, k))) for k in STEPS]
    out["remake"] = []
    for z in REMAKE:
        c = compare(run("even", z)[1], run(seed=z)[1]); out["remake"].append({"seed": z} | {k: v[0] for k, v in c.items()})
    out["remake_span"] = {k: span([r[k] for r in out["remake"]]) for k in ("first_even", "first", "first_ratio", "moved_even", "moved", "moved_ratio")}
    out["kinds"] = []
    for k in NAMES:
        if k != "even":
            g = m if k == "base" else run(k)[1]; out["kinds"].append({"name": NAMES[k]} | compare(e, g) | inside(g))
    g, h = run("even", start=2400)[1], run(start=2400)[1]; out["kinds"].append({"name": "始めの詰め60%"} | compare(g, h) | inside(h))
    k = {r["name"]: r for r in out["kinds"]}; out["lump_over_scatter"] = k[NAMES["lump"]]["moved"][0] / k[NAMES["scatter"]]["moved"][0]
    same = sum(naive_books(a[q], even_start()) == b[q].tolist() for a, b in ((xe, e), (x, m)) for q in range(10)); out["naive"] = {"shelves": 10, "growth": 2, "same": int(same)}
    dump(RES / "a3574_main.json", out)
    write_csv(RES / "kinds.csv", [{"name": r["name"]} | {f"{c}{t}": r[c][i] for c in ("first_even", "first", "first_ratio", "moved_even", "moved", "moved_ratio") for i, t in enumerate(("", "_low", "_high"))} | {c: r[c] for c in ("overflow_pct", "per_overflow", "max_push")} for r in out["kinds"]])
    write_csv(RES / "by_added.csv", [dict(added=r["added"], even=r["even"][0], uneven=r["uneven"][0]) for r in out["steps"]])
    write_csv(DATA / "by_shelf.csv", [dict(shelf=q + 1, first_even=int(fe[q]), first_uneven=int(f[q]), moved_even=int(se[q]), moved_uneven=int(s[q])) for q in range(SHELVES)])

    # 図1：時期とずらす本（分けて並べる）
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6)); a = out["main"]
    for ax, c, y, t in ((axes[0], "first", "最初に段があふれる冊目", "最初にあふれる時期"), (axes[1], "moved", "800冊を足すまでにずらす本（冊）", "ずらす本の合計")):
        nd, u = (1, "冊目") if c == "first" else (1, "冊"); top = max(a[c + "_even"][2], a[c][2])
        for i, (key, col, l) in enumerate(((c + "_even", GREEN, "均等に増える"), (c, BLUE, "増え方が偏る"))):
            v = a[key]; bars(ax, [i], [v], nd=nd, color=col, label=l, up=0); ax.texts[-1].remove(); ax.text(i, v[2] + top * .02, tx(v[0], nd) + u, ha="center", fontsize=10.5)
            ax.scatter([i + .37] * 5, [r[key] for r in out["remake"]], color=GRAY, s=16, label="作り直し5通り" if i else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["均等に増える", "偏って増える"]); ax.set_ylabel(y); ax.set_ylim(0, top * 1.16); ax.set_title(f"{t}：{tx(a[c + '_ratio'][0], 2 if c == 'first' else 1)}倍", fontsize=12)
    axes[1].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.suptitle("増え方が偏ると、あふれる時期は半分、ずらす本は十数冊から700冊ほどに", fontsize=12.5); fig.tight_layout()
    save(fig, "a3574_two_growths.png", SRC + "。棚1,000通りの平均。細い線は幅")
    # 図2：棚ごと
    fig, ax = plt.subplots(figsize=(6.8, 5.4)); r = f >= fe; ax.scatter(fe[~r], f[~r], s=12, color=LIGHT, label="偏る棚が先にあふれた棚"); ax.scatter(fe[r], f[r], s=46, color=BROWN, marker="D", label=f"遅いか同じだった棚（{int(r.sum())}通り）", zorder=4)
    ax.plot([0, 820], [0, 820], color=INK, ls="--", lw=1, label="同じ冊目"); ax.set_xlim(200, 820); ax.set_ylim(100, 480); ax.set_xlabel("均等に増える棚で、最初にあふれる冊目"); ax.set_ylabel("偏って増える棚で、最初にあふれる冊目"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("ほとんどの棚で偏るほうが先にあふれるが、逆もある", fontsize=12); save(fig, "a3574_by_shelf.png", SRC + "。棚1,000通り。縦と横の軸は0から始めていない")
    # 図3：偏りの置き方
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); v = [r for r in out["kinds"] if r["name"] in [NAMES[k] for k in ("base", "weak", "strong", "lump", "scatter")]]; y = np.arange(len(v))[::-1]; col = [BLUE] + [GRAY] * 4
    axes[0].barh(y, [r["first"][0] for r in v], .6, color=col); axes[1].barh(y, [r["moved"][0] for r in v], .6, color=col)
    for i, r in zip(y, v):
        for ax, c, u in ((axes[0], "first", "冊目"), (axes[1], "moved", "冊")):
            ax.errorbar(r[c][0], i, xerr=[[r[c][0] - r[c][1]], [r[c][2] - r[c][0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.text(r[c][2] + (8 if c == "first" else 40), i, tx(r[c][0], 1) + u, va="center", fontsize=10)
    axes[0].axvline(fe.mean(), color=GREEN, lw=2, label=f"均等に増える（{tx(fe.mean(), 1)}冊目）"); axes[1].axvline(se.mean(), color=GREEN, lw=2, label=f"均等に増える（{tx(se.mean(), 1)}冊）")
    axes[0].set_yticks(y); axes[0].set_yticklabels([r["name"] for r in v]); axes[0].set_xlim(0, 680); axes[1].set_xlim(0, 2800); axes[0].set_xlabel("最初に段があふれる冊目"); axes[1].set_xlabel("800冊を足すまでにずらす本（冊）")
    for ax in axes:
        ax.legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, 1))
    fig.suptitle("あふれる時期が同じころでも、よく増える所が続くか散らばるかで、ずらす本は大きく違う", fontsize=12.5); fig.tight_layout(); save(fig, "a3574_kinds.png", SRC + "。棚1,000通りの平均。細い線は幅")
    # 図4：足した冊数ごと
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for c, col, l in (("uneven", BLUE, "偏って増える"), ("even", GREEN, "均等に増える")):
        ax.plot([0] + list(STEPS), [0] + [r[c][0] for r in out["steps"]], color=col, marker="o", lw=2.2, label=l)
    for r in out["steps"][3:]:
        ax.text(r["added"] - 12, r["uneven"][0] + 14, tx(r["uneven"][0], 1), ha="right", fontsize=9.5)
    ax.set_xlabel("足した本（冊）"); ax.set_ylabel("それまでにずらした本の合計（冊）"); ax.set_ylim(-10, 760); ax.set_xlim(0, 830); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("ずらす本は、足した冊数が増えるほど急に増える", fontsize=12.5)
    save(fig, "a3574_by_added.png", SRC + "。棚1,000通りの平均"); print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
