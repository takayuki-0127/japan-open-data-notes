"""3682 卓が9・12・15・18と増えると、相手の声が聞こえる卓の割合は何%ずつになるのか？（会場の話し声）

架空の部屋2,000通りで、卓の数を6〜18に変え、相手の声がまわりの声より3デシベル以上大きい卓を数える。
この記事だけの乱数は使わない（部屋の乱数の種は3681）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3682）。架空の部屋2,000通り（乱数の種 3681）"
# 置き方を1つだけ変える確かめ（場の種は同じ）
PLACES = {
    "主な置き方": {}, "上げ方を4割にする": {"slope": 0.4}, "上げ方を6割にする": {"slope": 0.6}, "上げ始めを50デシベルにする": {"start": 50.0},
    "はね返る分を2倍にする": {"even_at": EVEN_AT / 2 ** 0.5}, "はね返る分を半分にする": {"even_at": EVEN_AT * 2 ** 0.5},
    "卓の間を1.7m以上にする": {"gap": 1.7}, "相手までを0.7mにする": {"listen": 0.7}, "部屋を18m×12mにする": {"size": (18.0, 12.0)},
}
BASE = dict(slope=SLOPE, start=START, even_at=EVEN_AT, gap=GAP, listen=LISTEN, size=SIZE)
REMAKE = [368101, 368102, 368103, 368104, 368105]


def solve(xy, c, slope=None, **kw):
    """卓の場所 xy で、上げ合いが落ち着いた所（まわりの声・話し声）"""
    return settle(reach(xy, xy, c["even_at"]), slope=c["slope"] if slope is None else slope, start=c["start"], **kw)


def percent(a, v, c, line=LINE):
    """部屋ごとの、聞こえる卓の割合（%）"""
    return heard(a, v, line, c["listen"]).mean(1) * 100


def by_hand(xy, quiet, slope=SLOPE):
    """別の作り：1つの部屋を、1卓ずつの足し算だけで解く（照らし合わせ用）"""
    n = len(xy); voice = [float(q) for q in quiet]
    for _ in range(200):
        around = []
        for i in range(n):
            s = 0.0
            for j in range(n):
                if j != i:
                    d2 = (xy[i][0] - xy[j][0]) ** 2 + (xy[i][1] - xy[j][1]) ** 2
                    s += 10 ** (voice[j] / 10) * (1 / d2 + 1 / EVEN_AT ** 2)
            around.append(10 * float(np.log10(s)))
        voice = [min(quiet[i] + slope * max(around[i] - START, 0.0), CAP) for i in range(n)]
    return np.array(around), np.array(voice)


def table(folder, name, rows):
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r.values()) + "\n")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def remade(scene):
    """場を作り直した5通りの、いちばん小さい値といちばん大きい値"""
    rows = [scene(BASE, s, 101 + i) for i, s in enumerate(REMAKE)]
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def placed(scene):
    return [{"place": k, **scene({**BASE, **c}, FIELD_SEED, 0)} for k, c in PLACES.items()]


def finish(out):
    with open(RES / "a3682_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]
COUNTS = (9, 12, 15, 18)


def scene(c, seed, _):
    xy = place_tables(draw_field(seed), 18, c["gap"], c["size"]); o = {}
    for n in COUNTS:
        a, v = solve(xy[:, :n], c); o[f"heard_{n}"] = float(percent(a, v, c).mean())
    return o


def main():
    out = {"field_check": checked()}
    xy = place_tables(draw_field(), 18); rows, P, A = [], {}, {}
    for n in range(6, 19):
        a, v = solve(xy[:, :n], BASE); p = percent(a, v, BASE); P[n], A[n] = p, a; m, lo, hi = mean_band(p)
        rows.append({"tables": n, "heard": m, "heard_low": lo, "heard_high": hi, "heard_tables": int(round(p.sum() * n / 100)), "all_tables": n * ROOMS,
                     "line2": float(percent(a, v, BASE, 2.0).mean()), "line4": float(percent(a, v, BASE, 4.0).mean()),
                     "around": float(a.mean()), "around_q10": float(q_inv(a, .1)), "around_q90": float(q_inv(a, .9)),
                     "gap_in_room": float(np.ptp(a, 1).mean()), "all_heard_rooms": int((p == 100).sum()), "none_heard_rooms": int((p == 0).sum()),
                     "voice_max": float(v.max())})
    out["by_tables"] = rows; out["main"] = {str(n): mean_band(P[n]) for n in COUNTS}; table(DATA, "by_tables.csv", rows)
    out["limit_around"] = {str(l): float(limit_around(float(l))) for l in (2, 3, 4)}
    out["room_goes_up"] = {f"{p}→{q}": int((P[q] > P[p]).sum()) for p, q in ((9, 12), (12, 15), (15, 18), (11, 12))}
    out["room_same"] = {f"{p}→{q}": int((P[q] == P[p]).sum()) for p, q in ((9, 12), (12, 15), (15, 18), (11, 12))}
    first = [int((heard(*solve(xy[:, :n], BASE))[:, :9]).sum()) for n in COUNTS]
    out["first_nine_tables_heard"] = {str(n): 100 * f / (9 * ROOMS) for n, f in zip(COUNTS, first)}
    out["remake"] = remade(scene); out["places"] = placed(scene)
    c2 = {**BASE, "even_at": EVEN_AT / 2 ** .5}; out["bounce_double_by_tables"] = {str(n): float(percent(*solve(xy[:, :n], c2), c2).mean()) for n in range(6, 13)}
    table(RES, "places.csv", out["places"])
    a, v = solve(xy[:20, :15], BASE); h = [by_hand(xy[r, :15], [QUIET] * 15) for r in range(20)]
    out["by_hand"] = {"rooms": 20, "tables": 15, "same_within_1e-9": bool(max(np.abs(h[r][0] - a[r]).max() for r in range(20)) < 1e-9),
                      "heard_same": bool(all((heard(*h[r]) == heard(a[r], v[r])).all() for r in range(20)))}

    # 図1：聞こえる卓の割合
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); x = [r["tables"] for r in rows]
    for key, st, lab in (("line2", "--", "線2"), ("heard", "-", "線3（主な線）"), ("line4", ":", "線4")):
        ax.plot(x, [r[key] for r in rows], st, color=BLUE, lw=2.2 if key == "heard" else 1.6, label=lab)
    for n, dx, dy, ha in ((9, 0, 3, "center"), (12, -.2, -3, "right"), (15, .25, 2, "left"), (18, 0, 4, "center")):
        m, lo, hi = out["main"][str(n)]; ax.plot(n, m, "o", color=BLUE, ms=8); ax.plot([n, n], [lo, hi], color=INK, lw=1.2)
        ax.text(n + dx, m + dy, f"{round_half_up(m, 4):.4f}%" if m else "0%", ha=ha, fontsize=9.5)
    ax.text(14.35, 92, "線2", color=INK, fontsize=10); ax.text(10.35, 50, "線4", color=INK, fontsize=10, ha="right")
    ax.set_xticks(range(6, 19)); ax.set_ylim(0, 107); ax.set_xlabel("話す卓の数"); ax.set_ylabel("相手の声が聞こえる卓の割合（%）")
    ax.set_title("聞こえる卓の割合は、線3では11卓から15卓の間で急に落ちる")
    ax.legend(frameon=False, fontsize=9, title="相手の声がまわりより何デシベル大きければよいか", title_fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    save(fig, "a3682_heard.png", SRC, y=-.1)

    # 図2：まわりの声の散らばりと式の線
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.fill_between(x, [r["around_q10"] for r in rows], [r["around_q90"] for r in rows], color=LIGHT, alpha=.7, lw=0, label="卓の8割が入る範囲（10%点〜90%点）")
    ax.plot(x, [r["around"] for r in rows], "-o", color=BLUE, ms=5, label="平均")
    ax.axhline(out["limit_around"]["3"], color=INK, ls=":", lw=1.6, label="式の線：これ以下の卓が聞こえる（線3）")
    ax.text(6, out["limit_around"]["3"] + .3, f"{round_half_up(out['limit_around']['3'], 4):.4f}デシベル", fontsize=9.5)
    ax.set_xticks(range(6, 19)); ax.set_xlabel("話す卓の数"); ax.set_ylabel("まわりの声（デシベル）")
    ax.set_title("まわりの声はなだらかに上がり、多くの卓が続けて線を越える"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3682_around.png", SRC)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 4.8)); Q = out["places"]; marks = dict(zip(PLACES, "osD^vP*Xh"))
    for i, p in enumerate(Q[::-1]):
        main_ = p["place"] == "主な置き方"
        ax.plot(COUNTS, [p[f"heard_{n}"] for n in COUNTS], "-", marker=marks[p["place"]], color=BLUE if main_ else GRAY, lw=2.4 if main_ else 1.2, ms=8 if main_ else 6.5,
                label=p["place"] + ("（主と同じ）" if "50デシベル" in p["place"] else ""), markeredgecolor="white", markeredgewidth=.6, zorder=3 if main_ else 2)
    ax.set_xticks(COUNTS); ax.set_ylim(0, 105); ax.set_xlabel("話す卓の数"); ax.set_ylabel("聞こえる卓の割合（%）")
    hd, lb = ax.get_legend_handles_labels(); ax.legend(hd[::-1], lb[::-1], frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, .5))
    ax.set_title("落ちる所は、部屋と相手までの距離で動く（線3）"); save(fig, "a3682_places.png", SRC)
    finish(out)


if __name__ == "__main__":
    main()
