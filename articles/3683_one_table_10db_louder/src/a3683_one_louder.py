"""3683 1卓だけが10デシベル大きい声で話すと、ほかの11卓のまわりの声と話し声は、それぞれ何デシベル上がるのか？（会場の話し声）

架空の部屋2,000通りの12卓のうち、1卓目の静かなときの声だけを70デシベルにし、ほかの11卓の上がり方を数える。
この記事だけの乱数は使わない（部屋の乱数の種は3681）。
"""
from common import *
import json

SRC = "出典：作成者が置いた架空のデータ（記事3683）。架空の部屋2,000通り（乱数の種 3681）"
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
    with open(RES / "a3683_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    assert out["field_check"]["all_equal"]
N = TABLES


def louder(up):
    q = np.full((ROOMS, N), QUIET); q[:, 0] += up
    return q


def scene(c, seed, _, cap=CAP, up=10.0):
    xy = place_tables(draw_field(seed), N, c["gap"], c["size"]); a, v = solve(xy, c, cap=cap); b, w = solve(xy, c, quiet=louder(up), cap=cap)
    return {"around_rise": float((b - a)[:, 1:].mean()), "voice_rise": float((w - v)[:, 1:].mean()),
            "heard_before": float(percent(a[:, 1:], v[:, 1:], c).mean()), "heard_after": float(percent(b[:, 1:], w[:, 1:], c).mean()),
            "loud_table_at_cap": float((w[:, 0] >= cap - 1e-9).mean() * 100)}


def main():
    out = {"field_check": checked()}
    xy = place_tables(draw_field(), N); a, v = solve(xy, BASE); a0, v0 = solve(xy, BASE, 0.0)
    ups = []
    for up in (5.0, 10.0, 15.0):
        b, w = solve(xy, BASE, quiet=louder(up)); b0, _ = solve(xy, BASE, 0.0, quiet=louder(up)); d = (b - a)[:, 1:]
        ups.append({"up": up, "around_rise": mean_band(d.mean(1)), "voice_rise": mean_band((w - v)[:, 1:].mean(1)), "around_rise_no_raise": mean_band((b0 - a0)[:, 1:].mean(1)),
                    "heard_before": mean_band(percent(a[:, 1:], v[:, 1:], BASE)), "heard_after": mean_band(percent(b[:, 1:], w[:, 1:], BASE)),
                    "loud_voice": float(w[:, 0].mean()), "loud_voice_rise": mean_band((w - v)[:, 0]), "loud_at_cap": float((w[:, 0] >= CAP - 1e-9).mean() * 100)})
        if up == 10:
            dist = np.sqrt(((xy[:, 1:] - xy[:, :1]) ** 2).sum(2)); k = dist.argsort(1, kind="stable"); s = np.take_along_axis(d, k, 1); ds = np.take_along_axis(dist, k, 1)
            s0 = np.take_along_axis((b0 - a0)[:, 1:], k, 1)
            order = [{"order": i + 1, "distance": float(ds[:, i].mean()), "rise": mean_band(s[:, i])[0], "rise_low": mean_band(s[:, i])[1], "rise_high": mean_band(s[:, i])[2],
                      "rise_no_raise": float(s0[:, i].mean())} for i in range(N - 1)]
            hb, ha = heard(a, v)[:, 1:], heard(b, w)[:, 1:]
            out["lines"] = [{"line": l, "before": mean_band(percent(a[:, 1:], v[:, 1:], BASE, l)), "after": mean_band(percent(b[:, 1:], w[:, 1:], BASE, l))} for l in (2.0, 3.0, 4.0)]
            out["each_table"] = {"tables": int(d.size), "smallest_rise": float(d.min()), "largest_rise": float(d.max()), "smallest_room_mean_rise": float(d.mean(1).min()),
                                 "heard_before_tables": int(hb.sum()), "heard_after_tables": int(ha.sum()), "rooms_with_heard_after": int(ha.any(1).sum())}
            out["loud_table"] = {"heard_before": float(heard(a, v)[:, 0].mean() * 100), "heard_after": float(heard(b, w)[:, 0].mean() * 100), "around_rise": mean_band((b - a)[:, 0])}
            out["around_after"] = float(b[:, 1:].mean()); out["around_before"] = float(a[:, 1:].mean())
            table(DATA, "per_room.csv", [{"room": i + 1, "around_rise": float(d[i].mean()), "voice_rise": float((w - v)[i, 1:].mean()), "loud_voice": float(w[i, 0])} for i in range(ROOMS)])
            out["by_hand"] = {"rooms": 20, "same_within_1e-9": bool(max(np.abs(by_hand(xy[r], louder(10.0)[r])[0] - b[r]).max() for r in range(20)) < 1e-9)}
    out["main"] = ups[1]; out["by_up"] = ups; out["by_order"] = order; table(DATA, "by_order.csv", order)
    out["remake"] = remade(scene); out["places"] = placed(scene)
    for cap in (85.0, 95.0, 200.0):
        name = {85.0: "声の上限を85デシベルにする", 95.0: "声の上限を95デシベルにする", 200.0: "声の上限をなくす"}[cap]
        out["places"].append({"place": name, **scene(BASE, FIELD_SEED, 0, cap=cap)})
    table(RES, "places.csv", out["places"])
    out["slope6_no_cap"] = scene({**BASE, "slope": 0.6}, FIELD_SEED, 0, cap=200.0)

    # 図1：上がり方。左がまわりの声、右が話し声
    m = out["main"]; fig, ax = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
    for x, key, col in ((0, "around_rise", ORANGE), (1, "around_rise_no_raise", GREEN)):
        q, lo, hi = m[key]; ax[0].bar(x, q, .55, color=col); ax[0].plot([x, x], [lo, hi], color=INK, lw=1.2); ax[0].text(x, hi + .1, f"＋{round_half_up(q, 4):.4f}", ha="center")
    q, lo, hi = m["voice_rise"]; ax[1].bar(0, q, .55, color=ORANGE); ax[1].plot([0, 0], [lo, hi], color=INK, lw=1.2); ax[1].text(0, hi + .1, f"＋{round_half_up(q, 4):.4f}", ha="center")
    ax[1].text(1, .1, "0（上げない）", ha="center"); ax[0].set_ylim(0, 5); ax[1].set_xlim(-.5, 1.5)
    for k in (0, 1):
        ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(["つられて\n声を上げる", "だれも\n声を上げない"]); ax[k].set_title(("ほかの11卓のまわりの声", "ほかの11卓の話し声")[k], fontsize=12)
    ax[0].set_ylabel("上がった分（デシベル）"); fig.suptitle("1卓だけが10デシベル大きい声で話すと、ほかの卓の話し声も上がる", y=1.03)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=ORANGE, label="声を上げ合う部屋"), Patch(color=GREEN, label="だれも声を上げない部屋")], frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3683_rise.png", SRC + "。細い線は平均の幅")

    # 図2：近い順
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = [r["order"] for r in order]
    ax.bar(x, [r["rise"] for r in order], .62, color=ORANGE, label="声を上げ合う部屋"); ax.plot(x, [r["rise_no_raise"] for r in order], "o--", color=GREEN, ms=5, label="だれも声を上げない部屋")
    for r in order: ax.plot([r["order"]] * 2, [r["rise_low"], r["rise_high"]], color=INK, lw=1); ax.text(r["order"], r["rise_high"] + .12, f"{round_half_up(r['rise'], 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['order']}\n{round_half_up(r['distance'], 1):.1f}m" for r in order], fontsize=9); ax.set_ylim(0, 7.4)
    ax.set_xlabel("大きい声の卓から近い順（下は平均の距離）"); ax.set_ylabel("まわりの声の上がり（デシベル）"); ax.set_title("近い卓は大きく上がり、遠い卓も平均3.5デシベルほど上がる")
    ax.legend(frameon=False, fontsize=9); save(fig, "a3683_by_distance.png", SRC + "。細い線は平均の幅", y=-.06)

    # 図3：聞こえる卓
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, r in enumerate(out["lines"]):
        for dx, key, col, lab in ((-.2, "before", BLUE, "12卓とも同じ声の決まり"), (.2, "after", ORANGE, "1卓だけ10デシベル大きい声")):
            q, lo, hi = r[key]; ax.bar(i + dx, q, .38, color=col, label=lab if i == 0 else None); ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2)
            ax.text(i + dx, hi + 1.5, f"{round_half_up(q, 4):.4f}%" if q else "0%", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["線2", "線3（主な線）", "線4"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("聞こえる卓の割合（%、ほかの11卓）")
    ax.set_xlabel("相手の声がまわりより何デシベル大きければ「聞こえる」とするか"); ax.set_title("ほかの11卓で聞こえる卓は、どの線でも大きく減る"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    save(fig, "a3683_heard.png", SRC + "。細い線は平均の幅")
    finish(out)


if __name__ == "__main__":
    main()
