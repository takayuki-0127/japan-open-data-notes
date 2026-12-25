"""3632 同じ60人が毎回の集まりのあとも手もとの傘を使い続けると、10回目のあとに自分の傘を持っている人は何%残るのか？（傘の取り違え）

集まりを10回続け、1回目に持って来た傘を持っている人を数える。
1回目の乱数の種は3621、2〜10回目は363202〜363210（60回まで続ける確かめは363260まで）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3632）。乱数の種 3621・363202〜363210"
REMAKE = [362101, 362102, 362103, 362104, 362105]      # 場を作り直す種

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

GATHER, TIMES = 5_000, 10      # くり返し（1回＝10回続く集まり）と、集まりの回数


def keep_using(seed, times=TIMES, kinds=KINDS, runs=GATHER, **kw):
    """毎回、手もとの傘を持って来て帰る。その人の手もとの傘を「自分の傘」と思っている。
    返す値：回ごとの、1回目に持って来た傘を持つ人の割合・1度も離していない人の割合（1回ごと）と、見た目の表"""
    first = draws(seed, runs=runs); g = kinds_even(first, kinds); me = np.arange(PEOPLE)
    hold = np.broadcast_to(me, g.shape).copy(); away = np.zeros(g.shape, bool); own, never = [], []
    for k in range(1, times + 1):
        d = first if k == 1 else draws((363200 if seed == FIELD_SEED else seed * 100) + k, runs=runs)
        hold = np.take_along_axis(hold, go_home(d, g, **kw), 1); away |= hold != me
        own.append(100 * (hold == me).mean(1)); never.append(100 * (~away).mean(1))
    return np.array(own), np.array(never), g


def slow(runs):
    """別の作り：1本ずつ除く作りで10回続ける（照らし合わせ用）"""
    ds = [draws(runs=GATHER)] + [draws(363200 + k, runs=GATHER) for k in range(2, TIMES + 1)]; g = kinds_even(ds[0]); out = []
    for r in range(runs):
        hold = list(range(PEOPLE))
        for d in ds:
            hold = [hold[j] for j in by_hand(d, g, r)]
        out.append(100 * sum(h == i for i, h in enumerate(hold)) / PEOPLE)
    return out


def main():
    out = {"field_check": checked()}
    own, never, g = keep_using(FIELD_SEED); back = own - never; one = own[0].mean() / 100; rows = []
    for k in range(TIMES):
        rows.append({"gathering": k + 1, "own_pct": band(own[k]), "multiplied_pct": float(100 * one ** (k + 1)), "never_away_pct": band(never[k]), "came_back_pct": band(back[k])})
    out["by_gathering"] = rows; table(RES, "by_gathering.csv", rows); last = own[-1]
    out["main"] = {"own_pct": band(last), "multiplied_pct": rows[-1]["multiplied_pct"], "more_than_multiplied": rows[-1]["own_pct"][0] - rows[-1]["multiplied_pct"],
                   "never_away_pct": rows[-1]["never_away_pct"], "came_back_pct": rows[-1]["came_back_pct"], "own_people": float(last.mean() * PEOPLE / 100),
                   "came_back_people": float(back[-1].mean() * PEOPLE / 100), "q10": float(q_inv(last, .1)), "q50": float(q_inv(last, .5)), "q90": float(q_inv(last, .9))}
    out["remake"] = span([{**{f"own_{k}": float(a[k - 1].mean()) for k in (1, 5, 10)}, "came_back_10": float((a - b)[-1].mean()), "never_away_10": float(b[-1].mean()),
                           "more_than_multiplied": float(a[-1].mean() - 100 * (a[0].mean() / 100) ** 10)} for a, b, _ in (keep_using(s) for s in REMAKE)])
    way = []
    for lab, kw in (("主な場", {}), ("取り違え2%", {"slip": .02}), ("取り違え10%", {"slip": .10}), ("似た傘1本につき2%で間違える", {"per_similar": .02}), ("いちばん近い似た傘を取る", {"nearest": True}),
                    ("見た目1種類", {"kinds": 1}), ("見た目5種類", {"kinds": 5}), ("見た目20種類", {"kinds": 20})):
        a, b, _ = keep_using(FIELD_SEED, **kw)
        way.append({"way": lab, "own_1": float(a[0].mean()), "own_5": float(a[4].mean()), "own_10": band(a[-1]), "multiplied_10": float(100 * (a[0].mean() / 100) ** 10), "came_back_10": band((a - b)[-1])})
    out["ways"] = way; table(RES, "ways.csv", way)
    a, b, h = keep_using(FIELD_SEED, times=60, runs=1_000); kinds_seen = np.array([len(set(r)) for r in h.tolist()])
    out["long_run"] = {"runs": 1_000, "own_pct": {str(k): band(a[k - 1]) for k in (10, 20, 30, 40, 50, 60)}, "never_away_60": float(b[-1].mean()), "settles_at_pct": float(100 * kinds_seen.mean() / PEOPLE)}
    out["settles_at_pct_5000"] = float(100 * np.mean([len(set(r)) for r in g.tolist()]) / PEOPLE)
    lines = [{"gathering": k + 1, "own_pct": float(a[k].mean()), "never_away_pct": float(b[k].mean()), "multiplied_pct": float(100 * (a[0].mean() / 100) ** (k + 1))} for k in range(60)]; table(DATA, "sixty_gatherings.csv", lines)
    out["by_hand"] = {"runs": 100, "same": bool(np.allclose(slow(100), last[:100]))}

    # 図1：10回までの残り方と、掛け算の見込み
    x = np.arange(0, TIMES + 1); y, z = [100] + [r["own_pct"][0] for r in rows], [100] + [r["multiplied_pct"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(x, y, "o-", color=GREEN, ms=7, label="自分の傘を持っている人（数えた値）"); ax.plot(x, z, ":", color=INK, lw=2, label="1回目の割合を回数だけ掛けた見込み")
    for k in (1, 3, 5):
        ax.text(k + .12, y[k] + 2.5, show(y[k]) + "%", fontsize=10)
    ax.text(10.15, y[10] + 1.5, show(y[10], 4) + "%", fontsize=10.5, va="center"); ax.text(10.15, z[10] - 1.5, show(z[10], 4) + "%", fontsize=10.5, va="center")
    ax.set_xlim(0, 11.6); ax.set_ylim(0, 105); ax.set_xticks(x); ax.set_xlabel("集まりの回数"); ax.set_ylabel("60人のうちの割合（%）"); ax.set_title("10回目のあと、自分の傘を持っているのは約4割")
    ax.legend(frameon=False, loc="lower left", fontsize=10); save(fig, "a3632_ten_gatherings.png", SRC)

    # 図2：1度も離していない人と、戻って来た人
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(1, TIMES + 1); n, c = np.array([r["never_away_pct"][0] for r in rows]), np.array([r["came_back_pct"][0] for r in rows])
    ax.bar(x, n, .65, color=GREEN, edgecolor=GREEN, label="自分の傘を1度も離していない人"); ax.bar(x, c, .65, bottom=n, color="white", edgecolor=GREEN, hatch="////", lw=1, label="離れたことがあり、戻って来た人")
    for a, b, e, m in zip(x, n, c, z[1:]):
        ax.plot([a - .42, a + .42], [m, m], ":", color=INK, lw=2, label="1回目の割合を回数だけ掛けた見込み" if a == 1 else None)
        if a > 1:
            ax.text(a, b + e + 1.5, "＋" + show(e), ha="center", fontsize=9.5)
    ax.set_ylim(0, 105); ax.set_xticks(x); ax.set_xlabel("集まりの回数"); ax.set_ylabel("60人のうちの割合（%）"); ax.set_title("掛け算より多いのは、おもに自分の傘が戻って来た人の分")
    ax.legend(frameon=False, loc="upper right", fontsize=10); save(fig, "a3632_came_back.png", SRC + "。棒の上の数は、戻って来た人の割合（%）")

    # 図3：60回まで
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = range(0, 61); y = [100] + [r["own_pct"] for r in lines]
    ax.plot(x, y, "-", color=GREEN, lw=2.2, label="自分の傘を持っている人（数えた値）"); ax.plot(x, [100] + [r["multiplied_pct"] for r in lines], ":", color=INK, lw=2, label="1回目の割合を回数だけ掛けた見込み")
    s = out["long_run"]["settles_at_pct"]; ax.axhline(s, color=INK, ls="--", lw=1, label="見た目の種類の数÷人数")
    for k in (10, 20, 40, 60):
        ax.plot(k, y[k], "o", color=GREEN); ax.text(k, y[k] + 3, show(y[k]) + "%", ha="left" if k < 60 else "right", fontsize=10)
    ax.set_xlim(0, 62); ax.set_ylim(0, 105); ax.set_xlabel("集まりの回数"); ax.set_ylabel("60人のうちの割合（%）"); ax.set_title("続けても0にはならず、2割弱で止まる"); ax.legend(frameon=False, loc="upper right", fontsize=10)
    save(fig, "a3632_sixty_gatherings.png", SRC.replace("363210", "363260") + "。60回まで続けたのは1,000通り")
    finish("a3632_main.json", out)


if __name__ == "__main__":
    main()
