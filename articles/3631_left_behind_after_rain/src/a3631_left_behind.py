"""3631 雨がやんで2割の人が傘を置いて帰ると、違う傘を持ち帰る人の割合は上がるのか下がるのか、置いて帰らないときの何割になるのか？（傘の取り違え）

同じ集まりを、だれも置いて帰らないときと2割が置いて帰るときで比べ、割る数を2つ並べる。
場の乱数の種は3621、置いて帰る人を決める乱数の種は3631。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3631）。乱数の種 3621・3631"
REMAKE = [362101, 362102, 362103, 362104, 362105]      # 場を作り直す種

def rnd(no, k, shape):
    """この場面で引く0〜1の乱数"""
    return np.random.default_rng([no, k]).random(shape)


def ways(d):
    """決まりを1つだけ変えた置き方（見た目の番号の表と、帰り方の変え方）"""
    g = kinds_even(d)
    return {"主な場": (g, {}), "取り違え2%": (g, {"slip": .02}), "取り違え10%": (g, {"slip": .10}),
            "見た目5種類": (kinds_even(d, 5), {}), "見た目20種類": (kinds_even(d, 20), {}),
            "似た傘1本につき2%で間違える": (g, {"per_similar": .02}), "いちばん近い似た傘を取る": (g, {"nearest": True}),
            "自分の傘がない人の半分は受付へ言う": (g, {"tell": rnd(3621, 9, g.shape) < .5})}


def by_hand(d, group, r, slip=SLIP, stays=None):
    """別の作り：1回分を、残った傘の一覧から1本ずつ除いてたどる（照らし合わせ用）"""
    n = group.shape[1]; left = list(range(n)); took = [-1] * n
    for i in (int(v) for v in d["order"][r]):
        if stays is not None and stays[r, i]:
            continue
        like = [j for j in left if j != i and group[r, j] == group[r, i]]
        if i in left and (not like or d["slip"][r, i] >= slip):
            took[i] = i
        elif like:
            took[i] = like[int(d["pick"][r, i] * len(like))]
        if took[i] >= 0:
            left.remove(took[i])
    return took


def table(folder, name, rows):
    """割合と幅の3つ組は、値・幅の下・幅の上の3列に分けて書く"""
    flat = []
    for r in rows:
        x = {}
        for k, v in r.items():
            x.update({k: v[0], k + "_low": v[1], k + "_high": v[2]} if isinstance(v, (list, tuple)) else {k: v})
        flat.append(x)
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for r in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def span(rows):
    """作り直した場の、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]

SHARE = 0.2                    # 自分の番に、傘を取らずに帰る人の割合


def leave(d, g, u, share=SHARE, after=0, **kw):
    """置いて帰る人の表と、置いて帰らないとき・置いて帰るときに取った傘。
    after：この人数が帰ったあとに雨がやむ（合わせて同じ人数になるように割合を上げる）"""
    n = g.shape[1]; turn = np.argsort(d["order"], 1)
    st = (u < share * n / (n - after)) & (turn >= after)
    return st, go_home(d, g, **kw), go_home(d, g, stays=st, **kw)


def numbers(st, ta, tb):
    """割る数2つ（全員と、置いて帰らなかった人）でそろえた値。3つ目は、傘を手にして帰った人だけで割る"""
    a, b, k = is_wrong(ta), is_wrong(tb), (~st).sum(1); same = (a & ~st).sum(1)
    return {"all_before_pct": band(100 * a.mean(1)), "all_after_pct": band(100 * b.mean(1)), "all_times": ratio_band(b.sum(1), a.sum(1)),
            "stayed_in_before_pct": ratio_band(100 * same, k), "stayed_in_after_pct": ratio_band(100 * b.sum(1), k),
            "stayed_in_diff": ratio_band(100 * (b.sum(1) - same), k), "stayed_in_times": ratio_band(b.sum(1), same),
            "with_umbrella_before_pct": float(100 * same.sum() / ((ta >= 0) & ~st).sum()), "with_umbrella_after_pct": float(100 * b.sum() / (tb >= 0).sum()),
            "no_umbrella_before_pct": float(100 * ((ta < 0) & ~st).sum() / k.sum()), "no_umbrella_after_pct": float(100 * ((tb < 0) & ~st).sum() / k.sum())}


def inside(d, st, t):
    """置いて帰らなかった人を100%として、自分で間違えた人と、自分の傘がなくて違う傘を取った人"""
    w, gone, k = is_wrong(t) & ~st, own_gone(d, t), (~st).sum()
    return {"mistook_pct": float(100 * (w & ~gone).sum() / k), "gone_pct": float(100 * (w & gone).sum() / k)}


def main():
    out = {"field_check": checked()}
    d = draws(); g = kinds_even(d); u = rnd(3631, 16, g.shape); r = leave(d, g, u); st, ta, tb = r; M = numbers(*r); out["main"] = M
    out["left_behind"] = {"left_people_pct": float(100 * st.mean()), "own_already_gone_pct": float(100 * own_gone(d, tb)[st].mean()), "umbrellas_in_stand_per_run": float((PEOPLE - (tb >= 0).sum(1)).mean())}
    out["down"] = {"all_down_pct": 100 * (1 - M["all_times"][0]), "fewer_people_pct": float(100 * st.mean()), "stayed_in_down_pct": 100 * (1 - M["stayed_in_times"][0])}
    out["inside"] = {"before": inside(d, st, ta), "after": inside(d, st, tb)}
    told = leave(d, g, u, tell=True); out["all_tell"] = numbers(*told); out["inside_all_tell"] = {"before": inside(d, st, told[1]), "after": inside(d, st, told[2])}
    rows = []
    for sh in (.1, .2, .4, .6, .8):
        for lab, kw in (("似た傘を取る", {}), ("全員が受付へ言う", {"tell": True})):
            rows.append({"rule": lab, "share_pct": int(round(100 * sh)), **numbers(*leave(d, g, u, sh, **kw))})
    out["shares"] = rows; table(RES, "shares.csv", rows)
    way = [{"way": k, **numbers(*leave(d, x, u, **kw))} for k, (x, kw) in ways(d).items()] + [{"way": "見た目1種類", **numbers(*leave(d, np.zeros_like(g), u))}]
    out["ways"] = way; table(RES, "ways.csv", way)
    late = [{"after_people": af, "left_pct": float(100 * leave(d, g, u, after=af)[0].mean()), **numbers(*leave(d, g, u, after=af))} for af in (0, 20, 40)]
    out["stops_later"] = late; table(RES, "stops_later.csv", late)
    oa, ob, os = by_turn(d, is_wrong(ta)), by_turn(d, is_wrong(tb)), by_turn(d, st); tens = []
    for k in range(0, 60, 10):
        s = slice(k, k + 10); n = (~os[:, s]).sum()
        tens.append({"from_turn": k + 1, "to_turn": k + 10, "all_before_pct": float(100 * oa[:, s].mean()), "stayed_in_before_pct": float(100 * (oa & ~os)[:, s].sum() / n), "stayed_in_after_pct": float(100 * ob[:, s].sum() / n)})
    out["by_turn"] = tens; table(DATA, "by_turn.csv", tens)
    remade = []
    for s in REMAKE:
        e = draws(s); h = kinds_even(e); v = rnd(s, 16, h.shape); a, b = numbers(*leave(e, h, v)), numbers(*leave(e, h, v, tell=True))
        f = lambda x: x[0] if isinstance(x, tuple) else x
        remade.append({**{k: f(a[k]) for k in ("all_before_pct", "all_after_pct", "all_times", "stayed_in_after_pct", "stayed_in_diff", "stayed_in_times")}, "all_tell_diff": b["stayed_in_diff"][0]})
    out["remake"] = span(remade)
    out["by_hand"] = {"runs": 300, "same": all(by_hand(d, g, i, stays=st) == tb[i].tolist() for i in range(300))}

    # 図1：割る数2つ
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (p, q) in enumerate((("all_before_pct", "all_after_pct"), ("stayed_in_before_pct", "stayed_in_after_pct"))):
        for dx, key, col, lab in ((-.2, p, BLUE, "だれも置いて帰らない"), (.2, q, ORANGE, "2割の人が置いて帰る")):
            m, lo, hi = M[key]; ax.bar(i + dx, m, .38, color=col, label=lab if i == 0 else None); ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2); ax.text(i + dx, hi + .2, show(m, 4) + "%", ha="center", fontsize=10.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["60人全員で割る", "置いて帰らなかった人で割る"]); ax.set_ylim(0, 13); ax.set_ylabel("違う傘を持ち帰る人の割合（%）")
    ax.set_title("2割が置いて帰ると、どちらで割っても下がる"); ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=10); save(fig, "a3631_two_bases.png", SRC + "。細い線は平均の幅")

    # 図2：帰る順
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(6)
    for dx, key, col, lab in ((-.2, "stayed_in_before_pct", BLUE, "だれも置いて帰らない"), (.2, "stayed_in_after_pct", ORANGE, "2割の人が置いて帰る")):
        y = [r[key] for r in tens]; ax.bar(x + dx, y, .38, color=col, label=lab)
        for a, b in zip(x + dx, y):
            ax.text(a, b + .2, show(b), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['from_turn']}〜{r['to_turn']}番目" for r in tens]); ax.set_ylim(0, 19); ax.set_xlabel("帰る順"); ax.set_ylabel("違う傘を持ち帰る人の割合（%）")
    ax.set_title("あとに帰る人ほど、下がり方が大きい"); ax.legend(frameon=False, loc="upper left", fontsize=10); save(fig, "a3631_by_turn.png", SRC + "。割合は、置いて帰らなかった人で割った値")

    # 図3：受付へ言う決まりでは向きが逆
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lab, col, mk, tt in (("似た傘を取る", ORANGE, "o", "自分の傘がない人は、似た傘を取る（主な場）"), ("全員が受付へ言う", BROWN, "s", "自分の傘がない人は、全員が受付へ言う")):
        s = [r for r in rows if r["rule"] == lab]; x = [0] + [r["share_pct"] for r in s]; y = [0] + [r["stayed_in_diff"][0] for r in s]; ax.plot(x, y, mk + "-", color=col, ms=7, label=tt)
        for a, b in zip(x[1:], y[1:]):
            ax.text(a, b + .22, ("＋" if b > 0 else "−") + show(abs(b)), ha="center", fontsize=9.5)
    ax.axhline(0, color=INK, lw=1); ax.set_ylim(-5, 2.2); ax.set_xlim(-2, 86); ax.set_xticks([0, 10, 20, 40, 60, 80]); ax.set_xlabel("置いて帰る人の割合（%）"); ax.set_ylabel("違う傘の割合の変わり方（ポイント）")
    ax.set_title("置いて帰らなかった人の割合は、全員が受付へ言う決まりなら上がる"); ax.legend(frameon=False, loc="lower left", fontsize=10); save(fig, "a3631_direction.png", SRC + "。置いて帰らなかった同じ人どうしで比べた差")
    finish("a3631_main.json", out)


if __name__ == "__main__":
    main()
