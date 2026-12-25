"""3681 まわりの声が超えた分の半分だけ声を上げる会場で、話す卓を6卓から12卓に増やすと、まわりの声は、だれも声を上げないときの何倍のデシベル分上がるのか？（会場の話し声）

架空の部屋2,000通りで、6卓と12卓のまわりの声の差を、声を上げるときと上げないときで比べる。
この記事だけの乱数は使わない（部屋の乱数の種は3681）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3681）。架空の部屋2,000通り（乱数の種 3681）"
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
    with open(RES / "a3681_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]


def rooms(c, seed, n):
    return place_tables(draw_field(seed), n, c["gap"], c["size"])


def rise(xy, c, n, slope=None):
    """n卓を2n卓にしたときの、部屋ごとのまわりの声の平均の上がり"""
    return solve(xy[:, :2 * n], c, slope)[0].mean(1) - solve(xy[:, :n], c, slope)[0].mean(1)


def scene(c, seed, _):
    xy = rooms(c, seed, 12); a, b = rise(xy, c, 6), rise(xy, c, 6, 0.0)
    return {"rise": float(a.mean()), "rise_no_raise": float(b.mean()), "ratio": float(a.mean() / b.mean())}


def rounds(xy, k):
    """静かなときの声から始めて、声を k 回決め直したあとのまわりの声の平均"""
    g = reach(xy, xy); v = np.full(g.shape[:2], QUIET)
    for i in range(k + 1):
        a = to_db(np.einsum("rij,rj->ri", g, to_power(v))); v = np.minimum(QUIET + SLOPE * np.maximum(a - START, 0), CAP)
    return a.mean(1)


def main():
    out = {"field_check": checked()}
    xy = rooms(BASE, FIELD_SEED, 24)
    steps = []
    for n in (3, 6, 12):
        a, b = rise(xy, BASE, n), rise(xy, BASE, n, 0.0)
        steps.append({"from": n, "to": 2 * n, "rise": mean_band(a), "rise_no_raise": mean_band(b), "ratio": ratio_band(a, b),
                      "formula_no_raise_others": float(10 * np.log10((2 * n - 1) / (n - 1)))})
        if n == 6:
            out["main"] = steps[-1]
            out["each_room"] = {"rise_min": float(a.min()), "rise_max": float(a.max()), "no_raise_min": float(b.min()), "no_raise_max": float(b.max()),
                                "rise_zero_or_less_rooms": int((a <= 0).sum()), "ratio_q10": float(q_inv(a / b, .1)), "ratio_q50": float(q_inv(a / b, .5)),
                                "ratio_q90": float(q_inv(a / b, .9)), "ratio_over_2_rooms": int((a / b > 2).sum())}
            table(DATA, "per_room.csv", [{"room": i + 1, "rise": float(p), "rise_no_raise": float(q)} for i, (p, q) in enumerate(zip(a, b))]); ra, rb = a, b
    out["steps"] = steps
    curve = []
    for n in range(3, 25):
        a, v = solve(xy[:, :n], BASE); a0, _ = solve(xy[:, :n], BASE, 0.0)
        curve.append({"tables": n, "around": float(a.mean()), "around_no_raise": float(a0.mean()), "voice": float(v.mean()), "voice_max": float(v.max())})
    out["by_tables"] = curve; table(DATA, "by_tables.csv", curve)
    out["voice_max_24"] = curve[-1]["voice_max"]
    out["rounds"] = [{"times": k, "rise": float((rounds(xy[:, :12], k) - rounds(xy[:, :6], k)).mean()), "formula_times": 2 - 0.5 ** k} for k in (0, 1, 2, 3, 4, 5, 10)]
    out["remake"] = remade(scene); out["places"] = placed(scene)
    for p in out["places"]:
        p["formula_ratio"] = 1 / (1 - {**BASE, **PLACES[p["place"]]}["slope"])
    table(RES, "places.csv", out["places"]); table(RES, "rounds.csv", out["rounds"])
    a, v = solve(xy[:20, :12], BASE); h = [by_hand(xy[r, :12], [QUIET] * 12) for r in range(20)]
    out["by_hand"] = {"rooms": 20, "same_within_1e-9": bool(max(np.abs(h[r][0] - a[r]).max() for r in range(20)) < 1e-9)}

    # 図1：卓の数と、まわりの声
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = [r["tables"] for r in curve]
    for key, col, lab in (("around", BLUE, "超えた分の半分だけ声を上げる"), ("around_no_raise", GREEN, "だれも声を上げない")):
        y = [r[key] for r in curve]; ax.plot(x, y, "-o", color=col, ms=4, label=lab)
        lo, hi = y[3], y[9]
        ax.plot([6, 12.6], [lo, lo], ":", color=INK, lw=.8); ax.annotate("", (12.6, hi), (12.6, lo), arrowprops=dict(arrowstyle="->", color=INK))
        ax.text(12.9, lo + .4, f"6卓→12卓で＋{round_half_up(hi - lo, 4):.4f}", fontsize=9.5, va="center")
    ax.set_xticks(range(3, 25, 3)); ax.set_ylim(50, 88); ax.set_xlabel("話す卓の数"); ax.set_ylabel("まわりの声の平均（デシベル）")
    ax.set_title("声を上げ合う部屋では、まわりの声の上がり方がおよそ2倍"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    save(fig, "a3681_by_tables.png", SRC)

    # 図2：上がった分どうし
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, s in enumerate(steps):
        for dx, key, col in ((-.2, "rise", BLUE), (.2, "rise_no_raise", GREEN)):
            m, lo, hi = s[key]; ax.bar(i + dx, m, .38, color=col, label=("声を上げる" if dx < 0 else "だれも声を上げない") if i == 0 else None)
            ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2); ax.text(i + dx, hi + .12, f"＋{round_half_up(m, 4):.4f}", ha="center", fontsize=9)
        ax.text(i, 9.5, f"{round_half_up(s['ratio'][0], 4):.4f}倍", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{s['from']}卓→{s['to']}卓" for s in steps]); ax.set_ylim(0, 11.8)
    ax.set_ylabel("まわりの声の上がり（デシベル）"); ax.set_title("上がった分どうしの比は、試した3通りとも2倍に近い")
    ax.legend(frameon=False, loc="upper right", fontsize=9, ncol=2); save(fig, "a3681_steps.png", SRC + "。細い線は平均の幅")

    # 図3：置き方を変えた倍率
    fig, ax = plt.subplots(figsize=(8, 4.6)); P = out["places"][::-1]
    for i, p in enumerate(P):
        ax.plot(p["ratio"], i, "o", color=BLUE if p["place"] == "主な置き方" else GRAY, ms=8, label={8: "主な置き方", 0: "置き方を1つ変える"}.get(i))
        ax.plot([p["formula_ratio"]] * 2, [i - .32, i + .32], ":", color=INK, lw=1.8, label="式の値：1÷(1−上げ方)" if i == 0 else None)
        ax.text(p["ratio"] - .03, i, f"{round_half_up(p['ratio'], 4):.4f}", ha="right", va="center", fontsize=9)
    ax.set_yticks(range(len(P))); ax.set_yticklabels([p["place"] for p in P]); ax.set_xlim(1.4, 2.6)
    ax.set_xlabel("6卓→12卓の上がりが、だれも声を上げないときの何倍か"); ax.set_title("倍率を大きく動かすのは、声の上げ方の割合")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3); save(fig, "a3681_places.png", SRC, y=-.09)
    finish(out)


if __name__ == "__main__":
    main()
