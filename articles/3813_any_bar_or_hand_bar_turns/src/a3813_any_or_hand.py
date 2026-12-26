"""3813 長さ5〜20cmの棒4本をでたらめに選んで輪につなぐと、どれか1本が1回りできる組は何%で、手で回すと決めた1本が1回りできる組は何%なのか？（四つの棒の仕掛け）

でたらめな200,000組を条件に当てはめて数え、式の値（50%と25%）と比べる。50%にならない置き方も数える。
"""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_bars, some_bar_turns, hand_bar_turns, swings, field, swing, ends, turn, tight, share_band, median_band, median_ratio_band, q_inv,
                    field_check, rounded, FIELD_EXPECTED, FIELD_SEED, DRAWS, SETS, LOW, HIGH, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

NO = 3813
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の四つの棒の仕掛け、乱数の種 {FIELD_SEED}"
PLACES = {"長さ10〜20cm": dict(low=10., high=20.), "長さ2〜20cm": dict(low=2., high=20.), "短い棒ほど出やすい": dict(how="short"),
          "1cmおきの長さだけ": dict(how="whole"), "きつい角度のない組だけ": dict(only=True), "長さ8〜12cm": dict(low=8., high=12.)}


def med(x):
    return float(q_inv(x, .5)) if len(x) else float("nan")


def pc(h):
    return 100 * float(np.mean(h)) if len(h) else float("nan")


def nd(x, n=2):
    """図の字：四捨五入"""
    return f"{Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)}"


def sets_of(k=0, only=False, **kw):
    """主に見る組。k=0 は主な場、1〜5 は作り直し。only＝きつい角度（30度より小さいか150度より大きい所）のない組だけ"""
    more = bool(kw) or only
    q = field(FIELD_SEED * 100 + k if k else FIELD_SEED, draws=DRAWS * 2 if more else DRAWS, sets=10_000 if only else SETS, **kw)
    return q[~tight(q)] if only else q


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for x in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in x.values()])


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def span(rows, key):
    v = [r[key] for r in rows]
    return [min(v), max(v)]


def pins(q1, deg):
    """1組の、回す棒が deg 度のときの4つのピンの位置（台の左、回す棒の先、ゆれる棒の先、台の右）"""
    t, link, out = turn(q1[None, :], 720); i = int(round(deg * 2)) % 720; a, b, c, d = q1
    return np.array([[0, 0], [a * np.cos(t[i]), a * np.sin(t[i])], [d + c * np.cos(out[0, i]), c * np.sin(out[0, i])], [d, 0]])


def draw_set(ax, q1, deg, alpha=1.0, lw=6, names=False):
    p = pins(q1, deg)
    for i, (c, n) in enumerate(((ORANGE, "回す棒"), (GREEN, "つなぐ棒"), (BLUE, "ゆれる棒"), (BROWN, "台の棒"))):
        e = p[[i, (i + 1) % 4]]; ax.plot(e[:, 0], e[:, 1], color=c, lw=lw, alpha=alpha, solid_capstyle="round", label=n if names else None, zorder=2)
    ax.plot(p[:, 0], p[:, 1], "o", color="white", mec=INK, ms=6, alpha=alpha, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")


KINDS = ("回す棒", "つなぐ棒", "ゆれる棒", "台の棒")


def shares(q):
    """どれか1本・手で回す1本の割合と、いちばん短い棒ごとの内わけ（%）"""
    g = some_bar_turns(q); k = q.argmin(1)
    return {"any": pc(g), "hand": pc(hand_bar_turns(q)), "equal": pc(np.sort(q, 1)[:, [0, 3]].sum(1) == np.sort(q, 1)[:, [1, 2]].sum(1)),
            **{f"shortest_{n}": pc(g & (k == i)) for i, n in enumerate("abcd")}}


def reach_all(turned, link, other, base):
    """条件の式を使わない確かめ：turned を台に対して1回りさせたとき、先のピンと台の反対の端との間を、link と other がいつも結べるか（いちばん遠い所と近い所で見る）"""
    far, near = base + turned, np.abs(base - turned)
    return (far < link + other) & (near > np.abs(link - other))


def every(step):
    """長さが step cm おきの5〜20cm だけのとき、全部の並びを1つずつ数えた割合（%）"""
    v = np.arange(LOW, HIGH + step / 2, step); q = np.stack(np.meshgrid(v, v, v, v, indexing="ij"), -1).reshape(-1, 4); s = np.sort(q, 1)
    less, eq = s[:, 0] + s[:, 3] < s[:, 1] + s[:, 2], s[:, 0] + s[:, 3] == s[:, 1] + s[:, 2]
    return {"step_cm": float(step), "lengths": len(v), "orders": len(q), "any": pc(less), "equal": pc(eq), "opposite": pc(~less & ~eq), "hand": pc(hand_bar_turns(q))}


def main():
    out = {"field_check": checked()}; q = draw_bars(); g = some_bar_turns(q); k = q.argmin(1); a, b, c, d = q.T
    out["main"] = {"any": share_band(g), "hand": share_band(hand_bar_turns(q)), "swings": share_band(swings(q)),
                   **{f"shortest_{n}": share_band(g & (k == i)) for i, n in enumerate("abcd")},
                   "either_ground_bar": share_band(g & (k != 1)), "count_any": int(g.sum()), "count_hand": int(hand_bar_turns(q).sum()), "draws": len(q)}
    ha, hc = reach_all(a, b, c, d), reach_all(c, b, a, d)
    out["other_way"] = {"hand_same": int((ha == hand_bar_turns(q)).sum()), "swing_bar_turns_pct": pc(hc), "swing_bar_same": int((hc == (g & ((k == 2) | (k == 3)))).sum()),
                        "shortest_c_swing_bar_turns": int((g & (k == 2) & hc).sum()), "shortest_c": int((g & (k == 2)).sum()),
                        "shortest_b_any_ground_bar_turns": int((g & (k == 1) & (ha | hc)).sum()), "shortest_b": int((g & (k == 1)).sum())}
    u = np.random.default_rng([FIELD_SEED, 0]).random((DRAWS, 4)); r = HIGH - LOW; short = draw_bars(how="short")
    pl = {"主な場（5〜20cm）": q, "長さ10〜20cm": draw_bars(low=10., high=20.), "長さ2〜20cm": draw_bars(low=2., high=20.), "長さ8〜12cm": draw_bars(low=8., high=12.),
          "真ん中の長さほど出やすい": LOW + r * np.arccos(1 - 2 * u) / np.pi, "両端の長さほど出やすい": LOW + r * (1 - np.cos(np.pi * u)) / 2,
          "短い棒ほど出やすい": short, "長い棒ほど出やすい": LOW + HIGH - short, "1cmおきの長さだけ": draw_bars(how="whole")}
    out["places"] = {n: shares(x) for n, x in pl.items()}
    out["remake"] = [shares(draw_bars(FIELD_SEED * 100 + i)) for i in range(1, 6)]
    out["remake_range"] = {n: span(out["remake"], n) for n in out["remake"][0]}
    out["every_length"] = [every(s) for s in (0.5, 1.0, 2.5)]
    dump(out)
    wcsv(RES / "places.csv", [{"rule": n, **x} for n, x in out["places"].items()] + [{"rule": f"作り直し{i + 1}", **x} for i, x in enumerate(out["remake"])])
    wcsv(RES / "every_length.csv", out["every_length"])
    wcsv(DATA / "first_1000_draws.csv", [{"no": i + 1, **{n: float(q[i, j]) for j, n in enumerate(("hand_bar_cm", "link_bar_cm", "swing_bar_cm", "base_bar_cm"))}, "some_bar_turns": int(g[i]), "hand_bar_turns": int(ha[i])} for i in range(1000)])

    # ---- 図1：仕掛けと条件 ----
    q1 = field()[0]; fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for t in (150, 240):
        draw_set(ax, q1, t, alpha=.16)
    draw_set(ax, q1, 60, names=True); t = np.linspace(0, 2 * np.pi, 200); ax.plot(q1[0] * np.cos(t), q1[0] * np.sin(t), color=ORANGE, ls=":", lw=1.2)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.01), fontsize=10); ax.set_title("回す棒が1回りし、反対側がゆれる組", fontsize=12)
    o = np.argsort(q1); col = (ORANGE, GREEN, BLUE, BROWN)
    for y, pair, n in ((1, (o[0], o[3]), "いちばん短い＋いちばん長い"), (0, (o[1], o[2]), "残り2本")):
        x = 0
        for i in pair:
            bx.barh(y, q1[i], left=x, color=col[i], height=.42, edgecolor="white"); bx.text(x + q1[i] / 2, y, f"{KINDS[i]}\n{nd(q1[i])}cm", ha="center", va="center", color="white", fontsize=9.5); x += q1[i]
        bx.text(x + .25, y, f"合計{nd(x)}cm", va="center", fontsize=10.5); bx.text(0, y + .27, n, fontsize=10.5)
    bx.set_xlim(0, 23.5); bx.set_ylim(-.4, 1.6); bx.set_yticks([]); bx.spines["left"].set_visible(False); bx.set_xlabel("長さ（cm）"); bx.set_title("1回りできる条件：上の合計が、下の合計より短い", fontsize=12)
    fig.tight_layout(); save(fig, f"a{NO}_condition.png", SRC + "。長さは主に見る組の1組目")

    # ---- 図2：割合 ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(9.6, 4.6)); rows = [("どれか1本が\n1回りできる", m["any"], 50, BLUE), ("手で回す1本が\n1回りできる", m["hand"], 25, BLUE)] + \
        [(f"いちばん短いのが\n{n}", m[f"shortest_{s}"], 12.5, LIGHT) for n, s in zip(KINDS, "abcd")]
    for i, (n, x, f, c_) in enumerate(rows):
        ax.bar(i, x[0], color=c_, width=.6, label={0: "200,000組で数えた値", 2: "1回りできる組の内わけ"}.get(i)); ax.plot([i - .38, i + .38], [f, f], color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None); ax.text(i, x[0] + 1.3, f"{nd(x[0])}%", ha="center")
    ax.set_xticks(range(6)); ax.set_xticklabels([r_[0] for r_ in rows], fontsize=9.5); ax.set_ylim(0, 60); ax.set_ylabel("でたらめな組のうち（%）"); ax.legend(frameon=False)
    ax.set_title("どの長さも同じ出やすさなら、式どおり50%と25%（この場）"); save(fig, f"a{NO}_shares.png", SRC)

    # ---- 図3：50%にならない例 ----
    names = list(pl); fig, ax = plt.subplots(figsize=(9.2, 5))
    for i, n in enumerate(names):
        x = out["places"][n]; c_ = BLUE if i == 0 else GRAY
        ax.plot(x["any"], i, "o", color=c_, ms=9, label={0: "どれか1本が1回りできる（主な場）", 1: "同（決まりを変えた場）"}.get(i)); ax.plot(x["hand"], i, "o", mfc="white", mec=c_, mew=2, ms=8, label={0: "手で回す1本が1回りできる（主な場）", 1: "同（決まりを変えた場）"}.get(i))
        ax.text(x["any"], i - .28, nd(x["any"]), ha="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.8)); ax.text(x["hand"], i - .28, nd(x["hand"]), ha="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.8))
    for f in (25, 50):
        ax.axvline(f, color=INK, ls=":", lw=1.1, zorder=0)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.set_ylim(len(names) - .5, -.7); ax.set_xlim(0, 70); ax.set_xlabel("でたらめな組のうち（%）　点線は25%と50%"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2, fontsize=9.5)
    ax.set_title("50%から離れるのは、出やすさが片寄るときと、刻みがあるとき"); save(fig, f"a{NO}_places.png", SRC, y=-.1)


if __name__ == "__main__":
    main()
