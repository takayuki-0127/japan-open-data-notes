"""3601 3m角の組が初めて断られるのは何組目で、そのとき2m角の組ならまだ何か所に敷けて、あと何枚入るか（敷物の場所取り）

共通の場（場の種3597）の芝生に、2m角の組と3m角の組が半分ずつ来る。来る順だけ、この場面の乱数（種3601）で決める。
断られた組は帰り、次の組が来る。断られた組も乱数を1つ使う。
"""
import csv, json, time
from matplotlib.patches import Patch, Rectangle
from common import *

REMAKE = [359701, 359702, 359703, 359704, 359705]    # 場を作り直す5通りの種
SRC = "出典：作成者が置いた架空の芝生（乱数の種 3597）"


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


def num(v, nd=1):
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b):
    return [100 * v for v in b]


def span(bands):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    v = [b[0] for b in bands]
    return [min(v), max(v)]


def bars(ax, x, v, width=.6, nd=1, unit="", up=None, size=10, **kw):
    """幅の線と数字を付けた棒。v は（平均・幅の下・幅の上）の列"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, num(t[0], nd) + unit, ha="center", va="bottom", fontsize=size)


def draw_lawn(ax, mats, sizes, colors, width=WIDTH, depth=DEPTH, late=None):
    """芝生を上から見た図（1マス10cmをmに直す）。late 番目より後の敷物は白抜きにする"""
    ax.add_patch(Rectangle((0, 0), width / 10, depth / 10, facecolor="none", edgecolor=INK, lw=1.4, zorder=3))
    for i, (x, y, k) in enumerate(mats):
        a, b = sizes[k]; white = late is not None and i >= late
        ax.add_patch(Rectangle((x / 10, y / 10), a / 10, b / 10, facecolor="white" if white else colors[k], edgecolor=INK, lw=.5, zorder=2))
    ax.set_xlim(-.3, width / 10 + .3); ax.set_ylim(-.3, depth / 10 + .3); ax.set_aspect("equal"); ax.set_yticks(range(0, depth // 10 + 1, 5)); ax.set_xticks(range(0, width // 10 + 1, 5)); ax.set_xlabel("横（m）"); ax.set_ylabel("奥行き（m）")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


SIZES = ((20, 20), (30, 30))           # 2m角・3m角
FINE = ((40, 40), (60, 60))            # 5cm刻みのとき
SRC1 = "出典：作成者が置いた架空の芝生（乱数の種 3597・3601）"
YELLOW = "#f1dc93"                     # 新しい2m角の敷物の真ん中を置ける所
KEYS = ("order", "entered_big", "entered_small", "empty_pct", "spots", "open_pct", "more", "estimate", "closed_mats", "wait")


def order_big(groups, k=0, n_big=None):
    """groups 組のうち n_big 組（ふつうは半分）が3m角（True）。来る順はでたらめ。k は作り直しの番号"""
    return np.random.default_rng([3601, 100 + k if k else 0]).random((RUNS, groups)).argsort(1) < (groups // 2 if n_big is None else n_big)


def sort_order(big, first):
    """3m角（big）か2m角（small）の組を先に並べる"""
    f = np.sort(big, axis=1)[:, ::-1]
    return f if first == "big" else f[:, ::-1]


def until_first(u, big, sizes=SIZES, **kw):
    """3m角の組が初めて断られるまで敷く。返り値：芝生、断られたのが何組目か（断られなければ None）、3m角の入る所がなくなったときの枚数"""
    lawn = Lawn(sizes=sizes, **kw); closed = None
    for i, k in enumerate(big):
        if closed is None and len(lawn.free(1)) == 0:
            closed = len(lawn.mats)
        if not lawn.pick(lawn.free(int(k)), u[i], int(k)):
            if not k:                                         # 次の3m角が来る前に、2m角も入らなくなった回
                continue
            return lawn, i + 1, closed
    return lawn, None, closed


def first_refused(u, big, sizes=SIZES, **kw):
    """回ごとの、3m角の組が初めて断られた時点の値［回×KEYS］。断られなかった回は空（nan）"""
    out = np.full((len(big), len(KEYS)), np.nan)
    for r in range(len(big)):
        lawn, n, closed = until_first(u[r], big[r], sizes, **kw)
        if n is None:
            continue
        b = sum(k for _, _, k in lawn.mats); m = len(lawn.mats)
        a2, a3 = (sizes[0][0] ** 2, sizes[1][0] ** 2); empty = lawn.width * lawn.depth - a2 * (m - b) - a3 * b; spots = len(lawn.free(0))
        fill(u[r], lawn=lawn, start=n)                        # 次の組からは2m角だけが来るとして、満員まで敷く
        out[r] = (n, b, m - b, 100 * empty / (lawn.width * lawn.depth), spots, 100 * spots / lawn.cover[0].size, len(lawn.mats) - m, empty / a2, closed, m - closed)
    return out


def by_hand(u, big):
    """別の作り：断られた時点の芝生で、2m角・3m角の置ける位置を1か所ずつ全部の敷物と照らして数える"""
    lawn, n, _ = until_first(u, big); out = []
    for a in (20, 30):
        y, x = np.mgrid[0:DEPTH - a + 1, 0:WIDTH - a + 1]; ok = np.ones(x.shape, bool)
        for p, q, k in lawn.mats:
            b = SIZES[k][0]; ok &= (x + a <= p) | (p + b <= x) | (y + a <= q) | (q + b <= y)
        out.append(int(ok.sum()))
    return [n, out[0], out[1]]


def summary(v):
    ok = v[~np.isnan(v[:, 0])]
    return {k: mean_band(ok[:, i]) for i, k in enumerate(KEYS)} | {"runs": len(v), "no_refusal_runs": int(len(v) - len(ok)), "small_refused_earlier_runs": int((ok[:, 1] + ok[:, 2] < ok[:, 0] - 1).sum())} | {k + "_range": [float(ok[:, KEYS.index(k)].min()), float(q_inv(ok[:, KEYS.index(k)], .1)), float(q_inv(ok[:, KEYS.index(k)], .9)), float(ok[:, KEYS.index(k)].max())] for k in ("order", "empty_pct", "spots", "more")}


def come(u, big):
    """80組が来終わるまで敷く。返り値：断られた印［回×組］"""
    ref = np.zeros(big.shape, bool)
    for r in range(len(big)):
        lawn = Lawn(sizes=SIZES)
        for i in range(big.shape[1]):
            k = int(big[r, i]); ref[r, i] = not lawn.pick(lawn.free(k), u[r, i], k)
    return ref


def shares(ref, big):
    """脇の値：大きさごとの断られた割合"""
    a = 100 * (ref & big).sum(1) / big.sum(1); b = 100 * (ref & ~big).sum(1) / (~big).sum(1)
    return {"big": mean_band(a), "small": mean_band(b), "diff": mean_band(a - b), "times": ratio_band(a, b) if b.any() else None}


def main():
    t0 = time.time(); out = {"field_check": check()}; u = draw_field(); big = order_big(80); v = first_refused(u, big); out["main"] = summary(v)
    ok = ~np.isnan(v[:, 0]); out["corr_order_more"] = float(np.corrcoef(v[ok, 0], v[ok, KEYS.index("more")])[0, 1])
    out["by_hand_runs_1_to_20"] = [by_hand(u[r], big[r]) for r in range(20)]; assert all(h == [v[r, 0], v[r, 4], 0] for r, h in enumerate(out["by_hand_runs_1_to_20"]))      # 3m角の置ける位置は0
    out["order"] = {k: summary(first_refused(u, sort_order(big, k))) for k in ("big", "small")}
    out["groups"] = {str(g): summary(first_refused(u, order_big(g))) for g in (60, 70, 90, 100)}
    out["mix"] = {str(n): summary(first_refused(u, order_big(80, n_big=n))) for n in (20, 60)}
    out["checks"] = {"no_edge": summary(first_refused(u, big[:300], wrap=True)), "grid_5cm": summary(first_refused(u, big[:200], FINE, width=600, depth=400)), "lawn_40x15": summary(first_refused(u, big, width=400, depth=150)), "lawn_20x30": summary(first_refused(u, big, width=200, depth=300))}
    out["remake"] = {}
    for k, e in enumerate(REMAKE, 1):
        w = draw_field(e); b = order_big(80, k); out["remake"][str(e)] = {"mixed": summary(first_refused(w, b)), "big_first": summary(first_refused(w, sort_order(b, "big"))), "small_first": summary(first_refused(w, sort_order(b, "small")))}
    out["remake_span"] = {n: {k: span([r[n][k] for r in out["remake"].values()]) for k in KEYS} for n in ("mixed", "big_first", "small_first")}
    # 脇の値：80組が来終わったときの、断られた割合
    ref = come(u, big); f = sort_order(big, "big"); g = sort_order(big, "small")
    out["side_refused_share"] = {"mixed": shares(ref, big), "big_first": shares(come(u, f), f), "small_first": shares(come(u, g), g)}
    out["by_10"] = [dict(come_from=i + 1, come_to=i + 10, big_pct=100 * float((ref & big)[:, i:i + 10].sum() / big[:, i:i + 10].sum()), small_pct=100 * float((ref & ~big)[:, i:i + 10].sum() / (~big)[:, i:i + 10].sum())) for i in range(0, 80, 10)]
    dump(RES / "a3601_main.json", out)
    row = lambda name, s: dict(name=name, runs=s["runs"], no_refusal_runs=s["no_refusal_runs"], order=s["order"][0], order_low=s["order"][1], order_high=s["order"][2], empty_pct=s["empty_pct"][0], spots_2m=s["spots"][0], open_pct_2m=s["open_pct"][0], more_2m=s["more"][0], more_low=s["more"][1], more_high=s["more"][2])
    c = out["checks"]; rows = [("半分ずつまざって80組（主な置き方）", out["main"]), ("3m角の40組が先", out["order"]["big"]), ("2m角の40組が先", out["order"]["small"])] + [(f"半分ずつまざって{k}組", s) for k, s in out["groups"].items()] + [(f"80組のうち3m角が{k}組", s) for k, s in out["mix"].items()]
    rows += [("端のない芝生（300回）", c["no_edge"]), ("5cm刻み（200回）", c["grid_5cm"]), ("40m×15m", c["lawn_40x15"]), ("20m×30m", c["lawn_20x30"])] + [(f"作り直し（種 {e}）{n}", r[k]) for k, n in (("mixed", ""), ("big_first", "・3m角の40組が先"), ("small_first", "・2m角の40組が先")) for e, r in out["remake"].items()]
    write_csv(RES / "first_refused.csv", [row(*r) for r in rows]); write_csv(RES / "by_come_order.csv", out["by_10"])
    write_csv(DATA / "first_refused_per_run.csv", [dict(run=i + 1, order=int(v[i, 0]), entered_3m=int(v[i, 1]), entered_2m=int(v[i, 2]), empty_pct=float(v[i, 3]), spots_2m=int(v[i, 4]), more_2m=int(v[i, 6])) for i in range(RUNS) if ok[i]])

    # 図1：1回目の芝生
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6)); from matplotlib.colors import ListedColormap
    lawn, n, _ = until_first(u[0], big[0]); m = len(lawn.mats); s = np.where(lawn.cover[0] == 0, 1., np.nan)
    draw_lawn(axes[0], lawn.mats, SIZES, (BLUE, PURPLE)); axes[0].imshow(s, origin="lower", extent=(.95, 29.05, .95, 19.05), cmap=ListedColormap([YELLOW]), interpolation="nearest", zorder=1, aspect="equal"); axes[0].set_xlim(-.3, 30.3); axes[0].set_ylim(-.3, 20.3)
    axes[0].set_title(f"{n}組目の3m角が断られた時点（2m角なら{int(np.nansum(s)):,}か所）", fontsize=11.5)
    fill(u[0], lawn=lawn, start=n); draw_lawn(axes[1], lawn.mats, SIZES, (BLUE, PURPLE), late=m); axes[1].set_title(f"そのあと2m角だけを敷くと、あと{len(lawn.mats) - m}枚で満員", fontsize=11.5)
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, label="2m角の敷物"), Patch(facecolor=PURPLE, edgecolor=INK, label="3m角の敷物"), Patch(facecolor=YELLOW, edgecolor=INK, lw=.5, label="新しい2m角の真ん中を置ける所"), Patch(facecolor="white", edgecolor=INK, label="あとから敷いた2m角")], frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, .97), fontsize=10)
    save(fig, "a3601_lawn.png", SRC1 + "。1,000回のうち1回目の芝生")

    # 図2：何組目か
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x, h = np.unique(v[ok, 0].astype(int), return_counts=True); a = out["main"]["order"][0]
    ax.bar(x, h, .85, color=LIGHT, label="1回ずつの芝生（1,000回）"); ax.axvline(a, color=INK, lw=1.3, ls="--", label=f"平均 {num(a)}組目"); ax.set_xlabel("3m角の組が初めて断られたのは何組目か"); ax.set_ylabel("回の数"); ax.set_ylim(0, h.max() * 1.25); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("3m角の組が初めて断られる時期は、回ごとに散らばる", fontsize=12.5)
    save(fig, "a3601_when_first.png", SRC1 + "。半分ずつまざって80組来る場")

    # 図3：来る順で変わる
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5)); q = [out["order"]["big"], out["main"], out["order"]["small"]]; lab = ["3m角の\n40組が先", "まざって\n来る", "2m角の\n40組が先"]; x = np.arange(3)
    bars(axes[0], x, [i["order"] for i in q], .55, unit="組目", up=.8, size=10.5, color=PURPLE); axes[0].set_title("3m角の組が初めて断られるのは何組目か", fontsize=12); axes[0].set_ylabel("何組目か"); axes[0].set_ylim(0, max(i["order"][2] for i in q) * 1.18)
    bars(axes[1], x, [i["more"] for i in q], .55, unit="枚", up=.5, size=10.5, color=BLUE); axes[1].set_title("そのあと、2m角ならあと何枚入るか", fontsize=12); axes[1].set_ylabel("満員までに入った2m角の枚数"); axes[1].set_ylim(0, max(i["more"][2] for i in q) * 1.18)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(lab)
    save(fig, "a3601_order.png", SRC1 + "。1,000回の平均。細い線は幅")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
