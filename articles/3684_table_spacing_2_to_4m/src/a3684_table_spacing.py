"""3684 12卓の間を2m・2.5m・4mと広げると、まわりの声は何デシベルずつ下がるのか？（会場の話し声）

12卓を横4列・縦3行にそろえて置き、間を2〜4mに変える。確かめに、卓を±0.25mの間ででたらめにずらす
（乱数の種は3684、2,000通り。作り直しは場面の乱数だけを替える）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3684）。架空の15m×10mの部屋"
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
    with open(RES / "a3684_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]
from matplotlib.lines import Line2D

SPACE = (2.0, 2.5, 3.0, 3.5, 4.0)


def grid(s, size=SIZE, rows=3, cols=4):
    """横4列・縦3行。真ん中を部屋の真ん中に合わせる。返り値［1×12×2］"""
    return np.array([[[size[0] / 2 + (i - (cols - 1) / 2) * s, size[1] / 2 + (j - (rows - 1) / 2) * s] for i in range(cols) for j in range(rows)]])


def shifts(extra):
    """卓ごとのずらし方：横と縦へ±0.25mの間ででたらめ"""
    return (np.random.default_rng([3684, extra]).random((ROOMS, 12, 2)) - 0.5) * 0.5


def scene(c, _, extra):
    o = {}; j = shifts(extra)
    for s in (2.0, 2.5, 4.0):
        a, v = solve(grid(s, c["size"]), c); b, w = solve(grid(s, c["size"]) + j, c)
        o.update({f"around_{s:g}": float(a.mean()), f"heard_{s:g}": float(percent(a, v, c).mean()), f"shift_around_{s:g}": float(b.mean()), f"shift_heard_{s:g}": float(percent(b, w, c).mean())})
    o["drop_2_to_2.5"] = o["around_2"] - o["around_2.5"]; o["drop_2.5_to_4"] = o["around_2.5"] - o["around_4"]; o["drop_2_to_4"] = o["around_2"] - o["around_4"]
    return o


def main():
    out = {"field_check": checked()}; j = shifts(0); rows, A, V, B = [], {}, {}, {}
    for s in SPACE:
        a, v = solve(grid(s), BASE); a0, _ = solve(grid(s), BASE, 0.0); b, w = solve(grid(s) + j, BASE); A[s], V[s], B[s] = a[0], v[0], b
        g1 = reach(grid(s), grid(s), 1e9)[0].sum(1).mean()                       # 直接届く分だけの足し算（1mの声の強さの何倍か）
        m, p = mean_band(b.mean(1)), mean_band(percent(b, w, BASE))
        rows.append({"space": s, "around": float(a.mean()), "around_no_raise": float(a0.mean()), "voice": float(v.mean()), "gap_in_room": float(np.ptp(a)),
                     "heard": float(percent(a, v, BASE)[0]), "heard_line2": float(percent(a, v, BASE, 2.0)[0]), "heard_line4": float(percent(a, v, BASE, 4.0)[0]),
                     "shift_around": m[0], "shift_around_low": m[1], "shift_around_high": m[2], "shift_heard": p[0], "shift_heard_low": p[1], "shift_heard_high": p[2],
                     "bounce_share": float(100 * (11 / EVEN_AT ** 2) / (11 / EVEN_AT ** 2 + g1))})
    out["by_space"] = rows; table(DATA, "by_space.csv", rows)
    out["main"] = {"drop_2_to_2.5": rows[0]["around"] - rows[1]["around"], "drop_2.5_to_4": rows[1]["around"] - rows[4]["around"], "drop_2_to_4": rows[0]["around"] - rows[4]["around"],
                   "no_raise_2_to_2.5": rows[0]["around_no_raise"] - rows[1]["around_no_raise"], "no_raise_2.5_to_4": rows[1]["around_no_raise"] - rows[4]["around_no_raise"],
                   "no_raise_2_to_4": rows[0]["around_no_raise"] - rows[4]["around_no_raise"],
                   "each_half_meter": [rows[i]["around"] - rows[i + 1]["around"] for i in range(4)],
                   "shift_drop_2_to_2.5": mean_band(B[2.0].mean(1) - B[2.5].mean(1)), "shift_drop_2.5_to_4": mean_band(B[2.5].mean(1) - B[4.0].mean(1))}
    out["formula_only_bounce"] = float(2 * (QUIET - SLOPE * START + 10 * np.log10(11 / EVEN_AT ** 2)))
    out["not_down_rooms"] = [int((B[p].mean(1) <= B[q].mean(1)).sum()) for p, q in zip(SPACE, SPACE[1:])]
    out["not_down_tables"] = [int((A[p] <= A[q]).sum()) for p, q in zip(SPACE, SPACE[1:])]
    each = [{"space": s, "column": i // 3 + 1, "row": i % 3 + 1, "around": float(A[s][i]), "heard": int(heard(A[s], V[s])[i])} for s in SPACE for i in range(12)]
    table(DATA, "each_table.csv", each)
    out["middle_two_2.5"] = [r for r in each if r["space"] == 2.5 and not r["heard"]]
    out["remake"] = {k: v for k, v in remade(scene).items() if k.startswith("shift")}
    out["places"] = [p for p in placed(scene) if p["place"] not in ("卓の間を1.7m以上にする", "部屋を18m×12mにする")]
    out["places"].append({"place": "はね返る分をなくす", **scene({**BASE, "even_at": 1e9}, 0, 0)}); table(RES, "places.csv", out["places"])
    h = [by_hand(grid(s)[0], [QUIET] * 12) for s in SPACE]; out["by_hand"] = {"spaces": 5, "same_within_1e-9": bool(max(np.abs(h[i][0] - A[s]).max() for i, s in enumerate(SPACE)) < 1e-9)}

    # 図1：置き方の見取り図
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for x, s in zip(ax, (2.0, 2.5, 4.0)):
        p = grid(s)[0]; z = heard(A[s], V[s]); x.add_patch(plt.Rectangle((0, 0), 15, 10, fill=False, ec=INK, lw=1.2))
        x.scatter(p[z, 0], p[z, 1], s=130, color=BLUE); x.scatter(p[~z, 0], p[~z, 1], s=130, facecolor="white", edgecolor=BLUE, lw=1.8)
        for q, t in zip(p, A[s]): x.text(q[0], q[1] + (.62 if q[1] < 2 else -.62), f"{round_half_up(t, 1):.1f}", ha="center", va="bottom" if q[1] < 2 else "top", fontsize=7.5)
        x.set_xlim(-.3, 15.3); x.set_ylim(-.3, 10.3); x.set_aspect("equal"); x.set_title(f"間{s:g}m：平均{round_half_up(A[s].mean(), 4):.4f}", fontsize=11); x.set_xticks([0, 5, 10, 15]); x.set_yticks([0, 5, 10]); x.tick_params(labelsize=8)
        x.set_xlabel("横（m）", fontsize=9)
    ax[0].set_ylabel("縦（m）", fontsize=9)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=BLUE, label="相手の声が聞こえる卓（線3）"), Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=BLUE, mew=1.8, label="聞こえない卓")],
               loc="lower center", bbox_to_anchor=(.5, -.03), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("12卓の置き方と、卓ごとのまわりの声（デシベル）", y=.97); save(fig, "a3684_layout.png", SRC, y=-.03)

    # 図2：間とまわりの声
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, col, lab in (("around", BLUE, "超えた分の半分だけ声を上げる"), ("around_no_raise", GREEN, "だれも声を上げない")):
        ax.plot(SPACE, [r[key] for r in rows], "-o", color=col, label=lab)
        for r in rows: ax.text(r["space"], r[key] + .8, f"{round_half_up(r[key], 4):.4f}", ha="center", fontsize=9)
    f = out["formula_only_bounce"]; ax.axhline(f, color=INK, ls=":", lw=1.4, label="式：はね返る声だけのとき（声を上げる）"); ax.text(1.8, f + .4, f"{round_half_up(f, 4):.4f}", fontsize=9)
    ax.set_xlim(1.75, 4.25); ax.set_ylim(56, 90); ax.set_xticks(SPACE); ax.set_xlabel("卓の真ん中どうしの間（m）"); ax.set_ylabel("まわりの声の平均（デシベル）")
    ax.set_title("間を広げるとまわりの声は下がるが、下がり方は小さくなる"); ax.legend(frameon=False, fontsize=9, loc="upper right"); save(fig, "a3684_by_space.png", SRC)

    # 図3：下がり方と、はね返る分
    P = [p for p in out["places"] if p["place"] not in ("上げ始めを50デシベルにする", "相手までを0.7mにする")][::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25], "wspace": .62})
    d = out["main"]["each_half_meter"]; ax[0].bar(range(4), d, .6, color=BLUE)
    for i, q in enumerate(d): ax[0].text(i, q + .05, f"{round_half_up(q, 4):.4f}", ha="center", fontsize=9)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["2→\n2.5m", "2.5→\n3m", "3→\n3.5m", "3.5→\n4m"]); ax[0].set_ylabel("下がった分（デシベル）"); ax[0].set_title("0.5m広げるごとの下がり", fontsize=12); ax[0].set_ylim(0, 2.9)
    ax[1].barh(range(len(P)), [p["drop_2_to_4"] for p in P], .6, color=[BLUE if p["place"] == "主な置き方" else GRAY for p in P])
    for i, p in enumerate(P): ax[1].text(p["drop_2_to_4"] + .15, i, f"{round_half_up(p['drop_2_to_4'], 4):.4f}", va="center", fontsize=9)
    ax[1].set_yticks(range(len(P))); ax[1].set_yticklabels([p["place"] for p in P], fontsize=9.5); ax[1].set_xlim(0, 14); ax[1].set_xlabel("下がった分（デシベル）"); ax[1].set_title("2mから4mに広げたときの下がり", fontsize=12)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="主な置き方"), Patch(color=GRAY, label="置き方を1つ変える")], frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.12), ncol=2)
    save(fig, "a3684_drops.png", SRC, y=-.1); finish(out)


if __name__ == "__main__":
    main()
