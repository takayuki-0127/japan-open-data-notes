"""3573 増え方が偏る棚で、始めの詰めを60%・70%・80%にすると、最初に段があふれるのは足し始めてから何冊目ずつか（棚の空き）

共通の場（場の種3573）の棚の、始めの本の数だけを変えて、最初に段があふれる冊目を数える。この場面の乱数は引かない。
平均は段ごとの割合からの計算でも近い値が出るので、計算の値を並べる。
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


STARTS = (2400, 2800, 3200)          # 始めの本の数（棚全体の60・70・80%）


def run(kind="base", seed=FIELD_SEED):
    x, _ = places(kind, seed); x = x[:, :ADD]; before = insert_rank(x, START) - np.floor(x * START).astype(np.int64); out = {}
    for st in STARTS:
        r = before + np.floor(x * st).astype(np.int64); out[st] = (put_books(r, even_start(st))[0], r)
    return x, out


def formula(kind, st):
    h = {"weak": .35, "strong": .65}.get(kind, HOT_SHARE)
    share = [.01] * TIERS if kind == "even" else [h / 20] * 20 + [(1 - h) / 80] * 80
    return formula_first(share, CAP - st // TIERS)


def main():
    t0 = time.time(); out = {"field_check": check()}; x, got = run(); F = {st: first_full(got[st][0]) for st in STARTS}; out["main"] = {}
    for st in STARTS:
        f, m = F[st], got[st][0]
        out["main"][str(st)] = {"start_pct": st / 40, "room_per_tier": CAP - st // TIERS, "first": mean_band(f), "formula": formula("base", st), "shelf_fill_pct": float((st + f.mean()) / 40),
                                "empty_places": float(4000 - st - f.mean()), "spread": spread(f), "never": int((f > ADD).sum()), "moved800": mean_band(total_moved(m)), "moved400": mean_band(total_moved(m, 400))}
    a = out["main"]
    out["compare"] = {"70_over_60": ratio_band(F[2800], F[2400]), "80_over_60": ratio_band(F[3200], F[2400]), "80_over_70": ratio_band(F[3200], F[2800]), "60_minus_70": mean_band(F[2400] - F[2800]), "70_minus_80": mean_band(F[2800] - F[3200]),
                      "shelves_70_not_earlier_than_60": int((F[2800] >= F[2400]).sum()), "shelves_80_not_earlier_than_70": int((F[3200] >= F[2800]).sum()), "shelves_80_not_earlier_than_60": int((F[3200] >= F[2400]).sum())}
    # 同じ冊数まで足したとき、もうあふれた棚の割合
    out["share_full_by"] = [dict(added=k, **{str(st): 100 * float((F[st] <= k).mean()) for st in STARTS}) for k in (100, 150, 200, 250, 300, 400, 500)]
    # 最初にあふれたとき、ほかの段はどうなっているか（あふれさせた本を入れる直前の冊数）
    out["at_first"] = {}
    for st in STARTS:
        r = got[st][1]; full = np.zeros(SHELVES); half = np.zeros(SHELVES); one = None
        for s in range(SHELVES):
            i = int(F[st][s]) - 1; n = put_books(r[s:s + 1, :i], even_start(st))[2][0]; full[s] = (n == CAP).sum(); half[s] = (n <= CAP - (CAP - st // TIERS) / 2).sum()
            if s == 0:
                one = n.tolist()
        out["at_first"][str(st)] = {"full_tiers": mean_band(full), "tiers_with_half_or_more_left": mean_band(half), "shelf1": one, "shelf1_first": int(F[st][0])}
    out["remake"] = [dict(seed=s, **{str(st): float(first_full(m).mean()) for st, (m, _) in run(seed=s)[1].items()}) for s in REMAKE]
    out["remake_span"] = {str(st): span([r[str(st)] for r in out["remake"]]) for st in STARTS}
    out["kinds"] = []
    for k in NAMES:
        g = got if k == "base" else run(k)[1]
        out["kinds"].append(dict(name=NAMES[k], **{str(st): mean_band(first_full(g[st][0])) for st in STARTS}, never={str(st): int((first_full(g[st][0]) > ADD).sum()) for st in STARTS}, formula=None if k == "change" else [formula(k, st) for st in STARTS]))
    same = sum(naive_books(x[s, :ADD], even_start(st)) == got[st][0][s].tolist() for s in range(10) for st in STARTS); out["naive"] = {"shelves": 10, "starts": 3, "same": int(same)}
    dump(RES / "a3573_main.json", out)
    write_csv(RES / "kinds.csv", [dict(name=r["name"], **{f"{st}{s}": r[str(st)][i] for st in STARTS for i, s in enumerate(("", "_low", "_high"))}) for r in out["kinds"]])
    write_csv(RES / "share_full_by.csv", out["share_full_by"])
    write_csv(DATA / "first_full_by_shelf.csv", [dict(shelf=s + 1, **{f"start{st}": int(F[st][s]) for st in STARTS}) for s in range(SHELVES)])
    write_csv(DATA / "shelf1_at_first.csv", [dict(tier=t + 1, **{f"start{st}": out["at_first"][str(st)]["shelf1"][t] for st in STARTS}) for t in range(TIERS)])

    lab = ["60%（空き16冊）", "70%（空き12冊）", "80%（空き8冊）"]; pos = np.arange(3)
    # 図1：最初にあふれる冊目
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); bars(ax, pos, [a[str(st)]["first"] for st in STARTS], unit="冊目", color=BLUE, label="数えた平均（1,000通り）")
    for i, st in enumerate(STARTS):
        ax.plot([i - .36, i + .36], [a[str(st)]["formula"]] * 2, color=INK, ls=":", lw=1.8, label="計算の値" if i == 0 else None)
        ax.scatter([i + .41] * 5, [r[str(st)] for r in out["remake"]], color=GRAY, s=16, label="作り直し5通り" if i == 0 else None)
        ax.text(i, 22, f"棚全体の詰め\n{tx(a[str(st)]['shelf_fill_pct'], 1)}%", ha="center", color="white", fontsize=9.5)
    ax.set_xticks(pos); ax.set_xticklabels(lab); ax.set_xlabel("始めの詰め（1段の空き）"); ax.set_ylabel("最初に段があふれる冊目"); ax.set_ylim(0, 500); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("増え方が偏る棚で、最初に段があふれるのは足して何冊目か", fontsize=12.5); save(fig, "a3573_first_full.png", SRC + "。棒の中は、あふれたときの棚全体の詰め。細い線は幅")
    # 図2：棚ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, st, l in zip(axes, STARTS, lab):
        s = a[str(st)]["spread"]; ax.hist(F[st], np.arange(0, 721, 20), color=LIGHT, edgecolor="white", label="棚1,000通り"); ax.axvline(F[st].mean(), color=BLUE, lw=2, label="平均")
        ax.axvline(s["p10"], color=INK, lw=1, ls="--", label="10%点と90%点"); ax.axvline(s["p90"], color=INK, lw=1, ls="--"); ax.set_title("始めの詰め" + l, fontsize=10.5, loc="left"); ax.set_ylabel("棚の数")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[2].set_xlabel("最初に段があふれる冊目"); axes[2].set_xlim(0, 720); fig.suptitle("同じ詰めでも、最初にあふれる時期は棚ごとに散らばる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3573_by_shelf.png", SRC)
    # 図3：1つ目の棚の、最初にあふれる直前
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    for ax, st, l in zip(axes, STARTS, lab):
        n = np.array(out["at_first"][str(st)]["shelf1"]); t = np.arange(1, 101); ax.bar(t, n, 1, color=LIGHT, label="入っている本"); ax.bar(t[n == CAP], n[n == CAP], 1, color=BLUE, label="いっぱいの段")
        ax.axhline(CAP, color=INK, lw=.8, ls=":"); ax.set_ylim(0, 44); ax.set_yticks([0, 20, 40]); ax.set_ylabel("本（冊）"); ax.set_title(f"始めの詰め{l}：{out['at_first'][str(st)]['shelf1_first']}冊目であふれる直前", fontsize=10.5, loc="left")
    axes[2].set_xlabel("段（1〜100）"); axes[2].set_xlim(.5, 100.5); h, k = axes[0].get_legend_handles_labels(); fig.suptitle("1つ目の棚の、最初にあふれる直前。空きのある段が多く残っている", fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .98))
    fig.legend(h, k, loc="upper right", bbox_to_anchor=(.99, .955), ncol=2, frameon=False, fontsize=9.5); save(fig, "a3573_shelf1.png", SRC + "。1つ目の棚の1回だけの例。点線は1段に入る40冊")
    # 図4：置き方を変える
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); ls = {"weak": ("--", "o"), "strong": ("--", "s"), "lump": (":", "^"), "scatter": (":", "D"), "change": ("-.", "v")}
    for k, r in zip(NAMES, out["kinds"]):
        y = [r[str(st)][0] for st in STARTS]
        if k in ls:
            ax.plot(pos, y, color=GRAY, ls=ls[k][0], marker=ls[k][1], lw=1.4, ms=6, label=NAMES[k])
        else:
            ax.plot(pos, y, color=BLUE if k == "base" else GREEN, marker="o", lw=2.4, label=NAMES[k], zorder=5)
    ax.set_xticks(pos); ax.set_xticklabels(lab); ax.set_xlim(-.2, 2.2); ax.set_ylim(0, 850); ax.set_xlabel("始めの詰め（1段の空き）"); ax.set_ylabel("最初に段があふれる冊目（平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("増え方を変えた7通りとも、詰めるほど早くあふれる", fontsize=12.5); save(fig, "a3573_kinds.png", SRC + "。均等で始め60%の点は、800冊まであふれなかった675通りを801冊目と数えた平均")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
