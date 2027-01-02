"""4013 1本目の線に跡を付けた動物が、離れた平行な2本目の線にも跡を付けている割合（雪の足跡）

縦横2kmの架空の雪の原を、10匹の動物が一晩歩く。東西1kmの線を2本、南北にずらして置き、
1本目に跡を付けた動物のうち、2本目にも跡を付けた動物の割合を、20mごとの向きの変わり方3通りで数える。
"""
import csv
import json
import time
from common import *

NO = 4013
SRC = "出典：作成者が置いた架空のデータ（記事4013）"
NIGHTS = 20_000                                # 主な値の晩の数
TURNS = (STRAIGHT, TURN, WINDING)              # 20mごとの向きの変わり方（度）
NAME = {10.0: "ほぼまっすぐ（10度）", 25.0: "共通の場（25度）", 60.0: "よく曲がる（60度）"}
COLOR = {10.0: GREEN, 25.0: BLUE, 60.0: ORANGE}


def tally(fun, seed, nights=NIGHTS, **kw):
    """500晩のまとまりごとに fun を流す。返り値は（まとまり, 項目, 2）。項目ごとに（分子, 分母）"""
    return np.array([fun(w) for w in blocks(seed, nights, **kw)], float)


def summary(tab, labels, scale=100.0):
    """項目ごとの値と、1.96×標準誤差（500晩のまとまりを1つずつ抜いて出す）"""
    out = {}
    for i, lab in enumerate(labels):
        v, e = ratio(tab[:, i])
        out[lab] = {"value": scale * v, "pm": scale * e}
    return out


def remake(fun, labels, scale=100.0, **kw):
    """種を変えた5通り。いちばん小さい値と大きい値、5通りを合わせた値（10万晩）"""
    tabs = [tally(fun, [NO * 100 + j, 1], **kw) for j in range(1, 6)]
    each = [summary(t, labels, scale) for t in tabs]
    pool = summary(np.concatenate(tabs), labels, scale)
    return {lab: {"low": min(r[lab]["value"] for r in each), "high": max(r[lab]["value"] for r in each),
                  "pool": pool[lab]["value"], "pool_pm": pool[lab]["pm"], "each": [r[lab]["value"] for r in each]} for lab in labels}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})


def flat(rows_of, labels):
    """（名前の辞書, summary）の並びを、csv の行にする"""
    out = []
    for head, s in rows_of:
        r = dict(head)
        for lab in labels:
            r[lab] = s[lab]["value"]; r[lab + "_pm"] = s[lab]["pm"]
        out.append(r)
    return out


def hand_steps(w, m, a):
    """確かめ用の別の作り：座標を原の端で折り返しながら1歩ずつ歩かせる。（始め, 折り返す前の終わり）の並び"""
    x, y = w["x"][m, a], w["y"][m, a]; px, py, out = x[0] % WIDE, y[0] % WIDE, []
    for k in range(len(x) - 1):
        dx, dy = float(x[k + 1] - x[k]), float(y[k + 1] - y[k])
        if dx == 0 and dy == 0:
            break
        out.append((px, py, px + dx, py + dy)); px, py = (px + dx) % WIDE, (py + dy) % WIDE
    return out


def hand_cross(steps, length, y0=0.0, upright=False):
    """確かめ用：1歩ごとに線（と、原の端をまたいだ先の同じ線）を越えたかを見る。（線の上の場所, 北か東へ越えたか）の並び"""
    out = []
    for px, py, qx, qy in steps:
        if upright:
            px, py, qx, qy = py, px, qy, qx
        for wall in (y0 - WIDE, y0, y0 + WIDE):
            if (py < wall) != (qy < wall):
                at = (px + (wall - py) / (qy - py) * (qx - px)) % WIDE
                if at < length:
                    out.append((at, qy > py))
    return out


def field():
    got = field_check(); now = rounded(got)
    return {"expected": FIELD_EXPECTED, "got": got, "got_rounded": now, "all_equal": now == FIELD_EXPECTED}
DISTS = (50, 100, 200, 300, 500, 1000)


def count(w):
    """1まとまりの（分子, 分母）。a は1本目、b は2本目に跡を付けたか"""
    a = table(crossings(w), w) > 0; b = {d: table(crossings(w, y0=d), w) > 0 for d in DISTS}
    out = [((a & b[d]).sum(), a.sum()) for d in DISTS]
    out.append((a.sum(), a.size))                                             # どれか1匹が1本目に付ける割合
    for d in (100, 300):
        out.append(((b[d] & ~a).sum(), (~a).sum()))                           # 1本目に付けていない動物が2本目に付ける
        out.append(((a.sum() + b[d].sum()) / 100, (a | b[d]).sum()))          # 2本を足した匹数÷違う動物の数
    for d in (100, 300):
        south = table(crossings(w, y0=-d), w) > 0
        out.append(((a & (b[d] | south)).sum(), a.sum()))                     # 北か南のどちらか
    a2 = table(crossings(w, 2000), w) > 0
    for d in (100, 300):
        out.append(((a2 & (table(crossings(w, 2000, y0=d), w) > 0)).sum(), a2.sum()))
    return out


def light(w):
    """作り直しと置き方の確かめでは、100m・300mと、どれか1匹が付ける割合だけを数える"""
    a = table(crossings(w), w) > 0
    return [((a & (table(crossings(w, y0=d), w) > 0)).sum(), a.sum()) for d in (100, 300)] + [(a.sum(), a.size)]


LIGHT3 = ["d100", "d300", "base"]
LABELS = [f"d{d}" for d in DISTS] + ["base", "only2_100", "sum_over_distinct_100", "only2_300", "sum_over_distinct_300",
                                     "either_100", "either_300", "line2km_100", "line2km_300"]


def by_hand(nights=100):
    """別の作り：同じ道を1歩ずつ折り返して歩かせ、2本の線に跡を付けた動物を数えて比べる"""
    bad = seen = 0
    for turn in TURNS:
        w = walk(np.random.default_rng([NO, 1]), nights, turn=turn)
        T = {d: table(crossings(w, y0=d), w) for d in (0, 100, 300)}
        for m in range(nights):
            for a in range(ANIMALS):
                s = hand_steps(w, m, a)
                for d in T:
                    n = len(hand_cross(s, LINE, d)); bad += n != T[d][m, a]; seen += n
    return {"nights": nights * 3, "tracks": seen, "different": bad}


def main():
    t0 = time.process_time(); out = {"field_check": field(), "by_hand": by_hand()}
    out["main"] = {f"{t:g}": summary(tally(count, [NO, 1], turn=t), LABELS) for t in TURNS}
    out["remake"] = {f"{t:g}": remake(light, LIGHT3, turn=t) for t in TURNS}
    out["step"] = {f"{st}m_{t:g}": summary(tally(light, [NO, 1], n, turn=t, step=float(st)), LIGHT3)
                   for st, n in ((10, NIGHTS), (5, NIGHTS // 2)) for t in TURNS}
    out["double_walk"] = {f"{t:g}": summary(tally(light, [NO, 1], turn=t, short=600.0, long=5400.0), LIGHT3) for t in TURNS}
    out["same_walk"] = {f"{t:g}": summary(tally(light, [NO, 1], turn=t, short=1500.0, long=1500.0), LIGHT3) for t in TURNS}
    out["no_turn"] = summary(tally(light, [NO, 1], turn=0.0), LIGHT3)
    json.dump(out, open(RES / "a4013_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    M = out["main"]
    rows = [({"場": "主な値", "向きの変わり方": k}, v) for k, v in M.items()]
    rows += [({"場": "刻み" + k.split("_")[0], "向きの変わり方": k.split("_")[1]}, v) for k, v in out["step"].items()]
    rows += [({"場": "歩く長さ2倍", "向きの変わり方": k}, v) for k, v in out["double_walk"].items()]
    rows += [({"場": "歩く長さ全員1500m", "向きの変わり方": k}, v) for k, v in out["same_walk"].items()]
    rows.append(({"場": "曲がらない", "向きの変わり方": "0"}, out["no_turn"]))
    write_csv(RES / "variants.csv", flat(rows, LIGHT3))
    write_csv(DATA / "by_distance.csv", [{"線の間m": d, "向きの変わり方": k, "2本目にも付けた%": v[f"d{d}"]["value"], "幅±": v[f"d{d}"]["pm"]}
                                         for k, v in M.items() for d in DISTS[:5]])

    # 図1：一晩の跡と3本の線
    w = next(blocks([NO, 1], BLOCK)); T = [table(crossings(w, y0=d), w) > 0 for d in (0, 100, 300)]
    n1, n2, n3 = T[0].sum(1), (T[0] & T[1]).sum(1), (T[0] & T[2]).sum(1)
    m = int(np.nonzero((n1 == 3) & (n2 == 2) & (n3 == 1))[0][0]); who = int(np.nonzero(T[0][m] & T[1][m] & ~T[2][m])[0][0])
    fig, ax = plt.subplots(figsize=(6.6, 6.6)); col = [PURPLE if a == who else GRAY for a in range(ANIMALS)]
    draw_night(ax, w, m, col)
    for d, ls, lab in ((0, "-", "1本目の線"), (100, "--", "100m北の線"), (300, ":", "300m北の線")):
        ax.plot([0, LINE], [d, d], color=INK, lw=2, ls=ls, label=lab); c = crossings(w, y0=d); k = c["night"] == m
        ax.plot(c["at"][k], np.full(k.sum(), d), "o", color=BROWN, ms=6, zorder=5, label="線を横切った所" if d == 0 else None)
    ax.plot([], [], color=PURPLE, label="1本目と100mだけに付けた1匹"); ax.plot([], [], color=GRAY, label="ほかの9匹")
    ax.set_ylim(-20, WIDE); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
    ax.set_title(f"1本目に跡を付けた3匹のうち、100mに2匹、300mに1匹")
    save(fig, "a4013_night.png", SRC + f"。向きの変わり方25度。乱数の種4013の{m + 1}晩め（3匹・2匹・1匹となる最初の晩）", y=-0.08)
    out_night = {"night": m + 1, "line1": int(n1[m]), "also100": int(n2[m]), "also300": int(n3[m])}

    # 図2：線の間ごと
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); D = DISTS[:5]
    for t, mk in zip(TURNS, "o^s"):
        v = M[f"{t:g}"]
        ax.errorbar(D, [v[f"d{d}"]["value"] for d in D], [v[f"d{d}"]["pm"] for d in D], color=COLOR[t], marker=mk, capsize=3, label=NAME[t])
        ax.axhline(v["base"]["value"], color=COLOR[t], ls=":", lw=1.3)
    ax.plot([], [], color=INK, ls=":", label="点線：1匹が1本の線に跡を付ける割合（同じ色）")
    ax.set_ylim(0, 100); ax.set_xlim(0, 520); ax.set_xticks(D); ax.set_xlabel("1本目と2本目の間（m）"); ax.set_ylabel("2本目にも跡を付けた動物（%）")
    ax.legend(fontsize=9, frameon=False); ax.set_title("離すほど減り、よく曲がる動物ほど早く減る")
    save(fig, "a4013_by_distance.png", SRC + "。20,000晩ずつ。縦の細い線は95%の幅")

    # 図3：決まりを変える
    items = [("主な値", M["25"], "d100", "d300"), ("歩く長さ\n全員1,500m", out["same_walk"]["25"], "d100", "d300"), ("歩く長さ\n2倍", out["double_walk"]["25"], "d100", "d300"),
             ("線2km\n（端がない）", M["25"], "line2km_100", "line2km_300"), ("北か南の\nどちらか", M["25"], "either_100", "either_300")]
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = np.arange(len(items))
    for j, off in ((2, -0.2), (3, 0.2)):
        v = [i[1][i[j]]["value"] for i in items]; c = [BLUE] + [GRAY] * 4
        ax.bar(x + off, v, 0.38, color=c if j == 2 else "white", edgecolor=c, hatch=None if j == 2 else "///", yerr=[i[1][i[j]]["pm"] for i in items], ecolor=INK, capsize=3)
        for a, b, i in zip(x + off, v, items):
            ax.text(a, b + i[1][i[j]]["pm"] + 1.5, f"{round_half_up(b, 1):.1f}", ha="center", fontsize=9)
    ax.bar([0], [0], color=GRAY, label="100m（塗り）"); ax.bar([0], [0], color="white", edgecolor=GRAY, hatch="///", label="300m（斜線）")
    ax.set_xticks(x); ax.set_xticklabels([i[0] for i in items]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("2本目にも跡を付けた動物（%）")
    ax.legend(fontsize=9, frameon=False, loc="upper left", ncol=2); ax.set_title("決まりを1つずつ変えたとき（向きの変わり方25度）")
    save(fig, "a4013_variants.png", SRC + "。20,000晩ずつ。青が主な値、縦の細い線は95%の幅")
    out["figure_night"] = out_night
    json.dump(out, open(RES / "a4013_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("CPU 秒", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
