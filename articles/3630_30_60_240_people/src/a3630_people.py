"""3630 傘の見た目が10種類のまま、人数が30人・60人・240人と増えると、違う傘を持ち帰る人の割合は何%ずつになるのか？（傘の取り違え）

人数だけを変えた場と、見た目の種類も人数に合わせて増やした場を比べる。
場の乱数の種は3621。傘立てを4つに分ける確かめだけ、種3630の乱数を使う。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3630）。乱数の種 3621"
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

PLAN = ((30, 20_000), (60, 20_000), (120, 10_000), (240, 5_000))      # 人数と、くり返しの回数


def wrong(d, g, **kw):
    return is_wrong(go_home(d, g, **kw))


def pct(w):
    return 100 * w.mean(1)


def main():
    out = {"field_check": checked()}
    rows, six, kept, other = [], [], [], []
    for n, runs in PLAN:
        d = draws(people=n, runs=runs); g = kinds_even(d); t = go_home(d, g); w = is_wrong(t); gone = own_gone(d, t); c = w.sum(1)
        rows.append({"people": n, "runs": runs, "per_kind": n / KINDS, "wrong_pct": band(pct(w)), "formula_pct": float(expected_pct(people=n)), "wrong_people": band(c),
                     "people_q10": int(q_inv(c, .1)), "people_q50": int(q_inv(c, .5)), "people_q90": int(q_inv(c, .9)),
                     "mistook_pct": float(100 * (w & ~gone).mean()), "gone_pct": float(100 * gone.mean()), "no_wrong_runs_pct": float(100 * (c == 0).mean())})
        k = n // 6; six.append({"people": n, "kinds": k, "per_kind": n / k, "wrong_pct": band(pct(wrong(d, kinds_even(d, k)))), "formula_pct": float(expected_pct(people=n, kinds=k))})
        for lab, kw in (("取り違え2%", {"slip": .02}), ("取り違え10%", {"slip": .10}), ("似た傘1本につき2%で間違える", {"per_similar": .02}),
                        ("いちばん近い似た傘を取る", {"nearest": True}), ("自分の傘がない人の半分は受付へ言う", {"tell": rnd(3621, 9, g.shape) < .5})):
            other.append({"way": lab, "people": n, "wrong_pct": band(pct(wrong(d, g, **kw)))})
        for kk in (5, 20):
            other.append({"way": f"見た目{kk}種類", "people": n, "wrong_pct": band(pct(wrong(d, kinds_even(d, kk))))})
        if n == 240:
            stand = (rnd(3630, 11, g.shape) * 4).astype(np.int64)
            out["four_stands_240"] = {"wrong_pct": band(pct(wrong(d, stand * 100 + g))), "formula_pct": float(expected_pct(people=240, kinds=40))}
        if n == 60:
            out["by_hand"] = {"runs": 300, "same": all(by_hand(d, g, r) == t[r].tolist() for r in range(300))}
    out["by_people"], out["six_per_kind"], out["ways"] = rows, six, other
    a, b = rows[0], rows[-1]
    out["from_30_to_240"] = {"people_times": 8.0, "wrong_people_times": b["wrong_people"][0] / a["wrong_people"][0], "wrong_pct_times": b["wrong_pct"][0] / a["wrong_pct"][0],
                             "wrong_pct_diff": b["wrong_pct"][0] - a["wrong_pct"][0]}
    out["remake"] = {str(n): span([{"wrong_pct": float(100 * wrong(e, kinds_even(e)).mean())} for e in (draws(s, n, runs) for s in REMAKE)])["wrong_pct"] for n, runs in PLAN}
    line = [{"people": n, "formula_pct": float(expected_pct(people=n))} for n in range(10, 241, 10)]
    table(DATA, "formula_line.csv", line); table(RES, "by_people.csv", rows); table(RES, "six_per_kind.csv", six); table(RES, "ways.csv", other)

    # 図1：人数ごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(4)
    for i, r in enumerate(rows):
        m, lo, hi = r["wrong_pct"]; ax.bar(i, m, .55, color=BLUE, label="数えた値（見た目は10種類のまま）" if i == 0 else None); ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
        ax.text(i, hi + .3, show(m, 4) + "%", ha="center", fontsize=11); ax.text(i, m / 2, f"1種類に\n平均{int(r['per_kind'])}本", ha="center", va="center", color="white", fontsize=10)
        ax.plot([i - .36, i + .36], [r["formula_pct"]] * 2, ":", color=INK, lw=1.8, label="足し合わせる計算の値" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['people']}人" for r in rows]); ax.set_ylim(0, 16); ax.set_ylabel("違う傘を持ち帰る人の割合（%）")
    ax.set_title("10種類のまま人が増えると、違う傘の割合も上がる"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    save(fig, "a3630_by_people.png", SRC + "。細い線は平均の幅")

    # 図2：1種類あたりの本数をそろえる
    fig, ax = plt.subplots(figsize=(8, 4.5)); n = [r["people"] for r in rows]; y1, y2 = [r["wrong_pct"][0] for r in rows], [r["wrong_pct"][0] for r in six]
    ax.plot([r["people"] for r in line], [r["formula_pct"] for r in line], ":", color=INK, lw=1.5, label="10種類のままの、足し合わせる計算の値")
    ax.plot(n, y1, "o-", color=BLUE, ms=7, label="見た目は10種類のまま"); ax.plot(n, y2, "s-", color=ORANGE, ms=7, label="見た目の種類も増やす（1種類に平均6本）")
    for a, b, c, k in zip(n, y1, y2, six):
        if a != 60:
            ax.text(a + (0 if a > 60 else 4), b + (.55 if a > 60 else -.35), show(b) + "%", ha="center" if a > 60 else "left", va="bottom" if a > 60 else "top", fontsize=9.5, color=BLUE)
        ax.text(a, c - 1.0 if a > 60 else c + .6, f"{show(c)}%\n（{k['kinds']}種類）" if a != 60 else f"{show(c)}%", ha="center", va="top" if a > 60 else "bottom", fontsize=9.5, color=ORANGE if a != 60 else INK)
    ax.set_xlim(0, 255); ax.set_ylim(0, 16); ax.set_xticks(n); ax.set_xlabel("人数（傘の本数も同じ）"); ax.set_ylabel("違う傘を持ち帰る人の割合（%）")
    ax.set_title("1種類あたりの本数をそろえると、人が増えてもほぼ変わらない"); ax.legend(frameon=False, loc="lower right", fontsize=9.5); save(fig, "a3630_six_per_kind.png", SRC)

    # 図3：取り違えの決まりを変える
    fig, ax = plt.subplots(figsize=(9, 4.8)); marks = {"取り違え2%": "v", "取り違え10%": "^", "似た傘1本につき2%で間違える": "D", "いちばん近い似た傘を取る": "s", "自分の傘がない人の半分は受付へ言う": "P"}
    lift = {"取り違え2%": -1.4, "取り違え10%": 0, "似た傘1本につき2%で間違える": 0, "いちばん近い似た傘を取る": .3, "自分の傘がない人の半分は受付へ言う": -.4}
    for lab, mk in marks.items():
        y = [r["wrong_pct"][0] for r in other if r["way"] == lab]; ax.plot(n, y, mk + "-", color=GRAY, ms=6); ax.text(247, y[-1] + lift[lab], f"{lab}　{show(y[-1])}%", va="center", fontsize=9)
    ax.plot(n, y1, "o-", color=BLUE, ms=7); ax.text(247, y1[-1] + 1.0, f"主な場（5%・でたらめに取る）　{show(y1[-1])}%", va="center", fontsize=9, color=BLUE)
    ax.set_xlim(0, 245); ax.set_ylim(0, 55); ax.set_xticks(n); ax.set_xlabel("人数（傘の本数も同じ）"); ax.set_ylabel("違う傘を持ち帰る人の割合（%）")
    ax.set_title("似た傘の数で間違えやすくなる決まりだと、急に上がる"); save(fig, "a3630_ways.png", SRC + "。青は主な場、灰色は決まりを1つ変えた場。右の%は240人の値")
    finish("a3630_main.json", out)


if __name__ == "__main__":
    main()
