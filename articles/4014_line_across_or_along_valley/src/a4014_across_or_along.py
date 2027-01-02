"""4014 谷にそって歩きやすい原で、谷を横切る線の跡と谷にそう線の跡（雪の足跡）

縦横2kmの架空の雪の原を、10匹の動物が一晩歩く。谷は東西にのびる。進む向きの南北の分を半分・4分の1に縮め、
1歩の長さはもとにそろえる。東西1kmの線（谷にそう）と南北1kmの線（谷を横切る）の跡を数え、
横切る線の方が少なく出る晩の割合と、跡の倍を出す。
"""
import csv
import json
import time
from common import *

NO = 4014
SRC = "出典：作成者が置いた架空のデータ（記事4014）"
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
SHRINKS = (0.5, 0.25)                          # 南北の分に掛ける割合
SHRINK_NAME = {1.0: "縮めない", 0.75: "4分の3", 0.5: "半分", 0.25: "4分の1"}


def compare(al, ac, m):
    """晩ごと（または何晩かまとめた）本数から、横切る線が少ない・同じ・多い回の数"""
    return [((ac < al).sum(), m), ((ac == al).sum(), m), ((ac > al).sum(), m)]


def count(w):
    """1まとまりの（分子, 分母）。al は谷にそう線、ac は谷を横切る線の跡。倍と本数は、値がそのまま出るよう分母を100倍する"""
    ta, tc = table(crossings(w), w), table(crossings(w, upright=True), w); al, ac = ta.sum(1), tc.sum(1); m = len(al)
    out = [(ac.sum(), 100 * al.sum())] + compare(al, ac, m)
    out += [(((al == 0) & (ac == 0)).sum(), m), (al.sum(), 100 * m), (ac.sum(), 100 * m), ((tc > 0).sum(), 100 * (ta > 0).sum()),
            (animals_from_tracks(al + ac, 2000).sum(), 100 * m), (animals_from_tracks(al).sum(), 100 * m), (animals_from_tracks(ac).sum(), 100 * m)]
    for n in (5, 20):
        out += compare(al.reshape(-1, n).sum(1), ac.reshape(-1, n).sum(1), m // n)[:2]
    return out


LABELS = ["times", "fewer", "same", "more", "both_zero", "along", "across", "animal_times", "guess_two_lines", "guess_along", "guess_across",
          "fewer_5nights", "same_5nights", "fewer_20nights", "same_20nights"]


def count_lines(w):
    """線を2km・500mに変えたとき、横切る線の方が少ない晩"""
    out = []
    for ln in (2000, 500):
        al, ac = table(crossings(w, ln), w).sum(1), table(crossings(w, ln, upright=True), w).sum(1); out += compare(al, ac, len(al))[:2]
    return out


LINE_LABELS = ["fewer_2km", "same_2km", "fewer_500m", "same_500m"]


def by_formula(v):
    """向きのかたよりだけで決まる値：全部の向きで、東西の分の大きさの平均÷南北の分の大きさの平均、2本の線の跡の平均の数"""
    h = (np.arange(1_000_000) + 0.5) / 1_000_000 * 2 * np.pi; a, b = np.abs(np.cos(h)), v * np.abs(np.sin(h)); r = np.hypot(a, b)
    ew, ns = (a / r).mean(), (b / r).mean()
    return {"times": ew / ns, "along": tracks_by_formula() * ns * np.pi / 2, "across": tracks_by_formula() * ew * np.pi / 2}


def by_hand(nights=60):
    """別の作り：同じ道を1歩ずつ折り返して歩かせ、2本の線の跡を数えて比べる"""
    bad = seen = 0
    for turn in TURNS:
        for v in SHRINKS:
            w = walk(np.random.default_rng([NO, 1]), nights, turn=turn, valley=v)
            T = [table(crossings(w, upright=u), w) for u in (False, True)]
            for m in range(nights):
                for a in range(ANIMALS):
                    s = hand_steps(w, m, a)
                    for u in (0, 1):
                        n = len(hand_cross(s, LINE, upright=bool(u))); bad += n != T[u][m, a]; seen += n
    return {"nights": nights * 6, "tracks": seen, "different": bad}


def main():
    t0 = time.process_time(); out = {"field_check": field(), "by_hand": by_hand()}
    out["formula"] = {f"{v:g}": by_formula(v) for v in (1.0, 0.75, 0.5, 0.25)}
    both = lambda w: count(w) + count_lines(w)
    out["main"] = {f"{v:g}_{t:g}": summary(tally(both, [NO, 1], turn=t, valley=v), LABELS + LINE_LABELS) for v in (1.0, 0.75, 0.5, 0.25) for t in TURNS}
    out["remake"] = {f"{v:g}_{t:g}": remake(count, LABELS, turn=t, valley=v) for v in SHRINKS for t in TURNS}
    out["step"] = {f"{st}m_{v:g}_{t:g}": summary(tally(count, [NO, 1], n, turn=t, valley=v, step=float(st)), LABELS)
                   for st, n in ((10, NIGHTS), (5, NIGHTS // 2)) for v in SHRINKS for t in (TURN, WINDING)}
    pair = lambda w: [count(w)[k] for k in (0, 1)]                             # 刻み5mの、別の種5通り（1万晩ずつ、合わせて5万晩）
    out["step5m_other_seeds"] = {f"{v:g}_{WINDING:g}": [summary(np.concatenate(T), ["times", "fewer"]), [summary(q, ["times", "fewer"])["times"]["value"] for q in T]]
                                 for v in SHRINKS for T in [[tally(pair, [NO * 100 + j, 1], NIGHTS // 2, turn=WINDING, valley=v, step=5.0) for j in range(1, 6)]]}
    out["animals"] = {f"{a}_{v:g}": summary(tally(count, [NO, 1], valley=v, animals=a), LABELS) for a in (5, 20) for v in SHRINKS}
    M = out["main"]

    rows = [({"場": "主な種", "縮め方": SHRINK_NAME[float(k.split("_")[0])], "向きの変わり方": k.split("_")[1], "動物": 10}, v) for k, v in M.items()]
    rows += [({"場": "刻み" + k.split("_")[0], "縮め方": SHRINK_NAME[float(k.split("_")[1])], "向きの変わり方": k.split("_")[2], "動物": 10}, v) for k, v in out["step"].items()]
    rows += [({"場": "匹数を変える", "縮め方": SHRINK_NAME[float(k.split("_")[1])], "向きの変わり方": "25", "動物": int(k.split("_")[0])}, v) for k, v in out["animals"].items()]
    write_csv(RES / "variants.csv", flat(rows, LABELS))

    # 図1：一晩の跡と2本の線
    w = next(blocks([NO, 1], BLOCK, valley=0.5)); ca, cc = crossings(w), crossings(w, upright=True)
    al, ac = table(ca, w).sum(1), table(cc, w).sum(1); m = int(np.nonzero((al == 2) & (ac == 3))[0][0])
    fig, ax = plt.subplots(figsize=(6.6, 6.6)); draw_night(ax, w, m, [GRAY])
    ax.plot([0, LINE], [0, 0], color=INK, lw=2.6, ls="--", label="谷にそう線（東西1km）"); ax.plot([0, 0], [0, LINE], color=INK, lw=2.6, label="谷を横切る線（南北1km）")
    k = ca["night"] == m; ax.plot(ca["at"][k], np.zeros(k.sum()), "o", color=BROWN, ms=7, zorder=5, clip_on=False, label="線を横切った所")
    k = cc["night"] == m; ax.plot(np.zeros(k.sum()), cc["at"][k], "o", color=BROWN, ms=7, zorder=5, clip_on=False)
    ax.plot([], [], color=GRAY, label="動物の跡（10匹）"); ax.annotate("", (1950, 1900), (1450, 1900), arrowprops={"arrowstyle": "<->", "color": INK}); ax.text(1700, 1925, "谷の向き", ha="center", fontsize=10, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xlim(-25, WIDE); ax.set_ylim(-25, WIDE); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
    ax.set_title("この晩は、横切る線に3本、そう線に2本")
    save(fig, "a4014_night.png", SRC + f"。南北の分を半分に縮めた場、25度。乱数の種4014の{m + 1}晩め（平均に近い2本と3本になる最初の晩）", y=-0.08)
    out["figure_night"] = {"night": m + 1, "along": int(al[m]), "across": int(ac[m])}

    # 図2：横切る線の方が少ない晩
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); x = np.arange(3)
    for v, off in ((0.5, -0.2), (0.25, 0.2)):
        S = [M[f"{v:g}_{t:g}"]["fewer"] for t in TURNS]; c = [COLOR[t] for t in TURNS]; h = [s["value"] for s in S]
        ax.bar(x + off, h, 0.38, color=c if v == 0.5 else "white", edgecolor=c, hatch=None if v == 0.5 else "///", yerr=[s["pm"] for s in S], ecolor=INK, capsize=3)
        for a, b, s in zip(x + off, h, S):
            ax.text(a, b + s["pm"] + 0.7, f"{round_half_up(b, 1):.1f}", ha="center", fontsize=10)
    ax.bar([0], [0], color=GRAY, label="半分に縮める（塗り）"); ax.bar([0], [0], color="white", edgecolor=GRAY, hatch="///", label="4分の1に縮める（斜線）")
    ax.set_xticks(x); ax.set_xticklabels([NAME[t] for t in TURNS]); ax.set_ylim(0, 40); ax.set_ylabel("横切る線の方が少ない晩（%）"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("平均では横切る線が多い場でも、逆に出る晩がある")
    save(fig, "a4014_fewer_nights.png", SRC + "。20,000晩ずつ。同じ数の晩は入れない。縦の細い線は95%の幅")

    # 図3：何晩ぶんか足す
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); N = (1, 5, 20); xs = np.arange(3)
    for t, mk in zip(TURNS, "o^s"):
        for v in SHRINKS:
            S = [M[f"{v:g}_{t:g}"][k] for k in ("fewer", "fewer_5nights", "fewer_20nights")]
            ax.errorbar(xs, [s["value"] for s in S], [s["pm"] for s in S], color=COLOR[t], marker=mk, ls="-" if v == 0.5 else "--", mfc=COLOR[t] if v == 0.5 else "white", capsize=3, label=f"{NAME[t]}・{SHRINK_NAME[v]}")
    ax.set_xticks(xs); ax.set_xticklabels([f"{n}晩" for n in N]); ax.set_ylim(-0.6, 40); ax.set_xlabel("足し合わせた晩の数"); ax.set_ylabel("横切る線の方が少ない回（%）")
    ax.legend(fontsize=9, frameon=False); ax.set_title("何晩ぶんか足すと、逆に出る回は減る")
    save(fig, "a4014_more_nights.png", SRC + "。20,000晩を1晩・5晩・20晩ずつに分けた。縦の細い線は95%の幅")
    write_csv(DATA / "fewer_by_nights.csv", [{"縮め方": SHRINK_NAME[v], "向きの変わり方": f"{t:g}", "晩の数": n, "横切る線が少ない%": M[f"{v:g}_{t:g}"][k]["value"], "幅±": M[f"{v:g}_{t:g}"][k]["pm"]}
                                                  for v in SHRINKS for t in TURNS for n, k in zip(N, ("fewer", "fewer_5nights", "fewer_20nights"))])
    json.dump(out, open(RES / "a4014_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("CPU 秒", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
