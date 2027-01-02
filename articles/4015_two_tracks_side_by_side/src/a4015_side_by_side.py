"""4015 線の上で50m以内に並んだ2本の跡が、同じ1匹の跡である割合（雪の足跡）

縦横2kmの架空の雪の原を、10匹の動物が互いに関わらず一晩歩く。連れ立って歩く動物は1組もいない。
東西1kmの線の上で50m以内に並んだ2本の跡の組を全部数え、同じ1匹の跡だった割合を、向きが逆の組と同じ組に分けて出す。
"""
import csv
import json
import time
from common import *

NO = 4015
SRC = "出典：作成者が置いた架空のデータ（記事4015）"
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
NEAR = 50.0                                    # 並んだと見る近さ（m）


def pairs(c, near, only_next=False):
    """同じ晩の、線の上で near m 以内の2本の組。返り値は（晩, 同じ1匹か, 向きが逆か）。only_next なら、すぐ隣の2本だけ"""
    o = np.lexsort((c["at"], c["night"])); n, a, x, u = (c[k][o] for k in ("night", "animal", "at", "up")); out = []
    for k in range(1, len(n)):
        i = np.nonzero((n[k:] == n[:-k]) & (x[k:] - x[:-k] <= near))[0]
        if not len(i):
            break
        out.append(np.c_[n[i], a[i] == a[i + k], u[i] != u[i + k]].astype(int))
        if only_next:
            break
    return np.concatenate(out) if out else np.zeros((0, 3), int)


def shares(p):
    """向きが逆・向きが同じ・合わせての、同じ1匹の組と全部の組"""
    opp = p[:, 2] == 1
    return [(p[opp, 1].sum(), opp.sum()), (p[~opp, 1].sum(), (~opp).sum()), (p[:, 1].sum(), len(p))]


def light(w):
    p = pairs(crossings(w), NEAR)
    return shares(p) + [(len(p), 100 * w["sum"].shape[0])]


LIGHT4 = ["opposite", "same_way", "all", "pairs_per_night"]
WIDTHS = (10, 20, 100, 200)


def groups(c, near=NEAR):
    """隣との間が near m 以内の跡を順につないだ並び。並びごとの、跡の数と動物の数"""
    o = np.lexsort((c["at"], c["night"])); n, a, x = (c[k][o] for k in ("night", "animal", "at"))
    g = np.r_[0, np.cumsum((n[1:] != n[:-1]) | (x[1:] - x[:-1] > near))]; size = np.bincount(g)
    return size, np.bincount(np.unique(g * 100 + a) // 100)


def full(w):
    c = crossings(w); m = w["sum"].shape[0]; p = pairs(c, NEAR); out = shares(p) + [(len(p), 100 * m)]
    for q in (1, 0):                                                          # 1晩ごとの割合の平均（組のある晩だけ）
        s = p[p[:, 2] == q]; all_, one = np.bincount(s[:, 0], minlength=m), np.bincount(s[:, 0], s[:, 1], m); k = all_ > 0
        out.append(((one[k] / all_[k]).sum(), k.sum()))
    out += shares(pairs(c, NEAR, True))[:2]
    for d in WIDTHS:
        out += shares(pairs(c, d))[:2]
    size, kinds = groups(c); big = size >= 3
    out += [((big & (kinds == 1)).sum(), big.sum()), ((big & (kinds == 2)).sum(), big.sum()), ((big & (kinds >= 3)).sum(), big.sum()),
            (big.sum(), m), (size[big].sum(), 100 * big.sum()), (kinds[big].sum(), 100 * big.sum())]
    out.append((np.bincount(p[:, 0], minlength=m).astype(bool).sum(), m))
    return out


LABELS = LIGHT4 + ["opposite_night_mean", "same_way_night_mean", "opposite_next", "same_way_next"] + [f"{q}_{d}m" for d in WIDTHS for q in ("opposite", "same_way")] \
    + ["three_one_animal", "three_two_animals", "three_more_animals", "three_per_night", "three_tracks", "three_animals", "nights_with_pair"]


def by_hand(nights=100):
    """別の作り：同じ道を1歩ずつ折り返して歩かせ、線を越えた所の組を1つずつ全部比べる"""
    mine, first = np.zeros(4, int), np.zeros(4, int)
    for turn in TURNS:
        w = walk(np.random.default_rng([NO, 1]), nights, turn=turn); p = pairs(crossings(w), NEAR)
        for j, (q, s) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
            first[j] += ((p[:, 2] == q) & (p[:, 1] == s)).sum()
        for m in range(nights):
            T = [(at, up, a) for a in range(ANIMALS) for at, up in hand_cross(hand_steps(w, m, a), LINE)]
            for i in range(len(T)):
                for j in range(i):
                    if abs(T[i][0] - T[j][0]) <= NEAR:
                        mine[(0 if T[i][1] != T[j][1] else 2) + (T[i][2] != T[j][2])] += 1
    return {"nights": nights * 3, "order": "逆で同じ1匹・逆で別の2匹・同じ向きで同じ1匹・同じ向きで別の2匹", "by_hand": mine.tolist(), "used": first.tolist(), "different": int((mine != first).sum())}


def main():
    t0 = time.process_time(); out = {"field_check": field(), "by_hand": by_hand()}
    out["main"] = {f"{t:g}": summary(tally(full, [NO, 1], turn=t), LABELS) for t in TURNS}
    out["remake"] = {f"{t:g}": remake(light, LIGHT4, turn=t) for t in TURNS}
    out["step"] = {f"{st}m_{t:g}": summary(tally(light, [NO, 1], n, turn=t, step=st), LIGHT4)
                   for st, n in ((10.0, NIGHTS), (5.0, NIGHTS), (2.5, NIGHTS // 2)) for t in TURNS if st > 3 or t != STRAIGHT}
    out["animals"] = {f"{a}_{t:g}": summary(tally(light, [NO, 1], turn=t, animals=a), LIGHT4) for a in (2, 5, 20, 40) for t in TURNS if a < 40 or t == TURN}
    out["same_walk"] = {f"{t:g}": summary(tally(light, [NO, 1], turn=t, short=1500.0, long=1500.0), LIGHT4) for t in TURNS}
    M = out["main"]
    rows = [({"場": "主な値", "向きの変わり方": k, "動物": 10}, v) for k, v in M.items()]
    rows += [({"場": "刻み" + k.split("_")[0], "向きの変わり方": k.split("_")[1], "動物": 10}, v) for k, v in out["step"].items()]
    rows += [({"場": "匹数を変える", "向きの変わり方": k.split("_")[1], "動物": int(k.split("_")[0])}, v) for k, v in out["animals"].items()]
    rows += [({"場": "歩く長さ全員1500m", "向きの変わり方": k, "動物": 10}, v) for k, v in out["same_walk"].items()]
    write_csv(RES / "variants.csv", flat(rows, LIGHT4))

    # 図1：一晩の跡と、並んだ2本
    w = next(blocks([NO, 1], BLOCK)); c = crossings(w); p = pairs(c, NEAR); n = np.bincount(p[:, 0], minlength=BLOCK); one = np.bincount(p[:, 0], p[:, 1] * p[:, 2], BLOCK); tr = table(c, w)
    m = int(np.nonzero((n == 1) & (one == 1) & (tr.sum(1) == 3) & ((tr > 0).sum(1) == 2))[0][0]); k = c["night"] == m; at, an = c["at"][k], c["animal"][k]
    who = int(np.nonzero(np.bincount(an) == 2)[0][0]); two = np.sort(at[an == who])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"width_ratios": [1, 1]})
    col = [PURPLE if a == who else GRAY for a in range(ANIMALS)]; draw_night(axes[0], w, m, col); zoom = axes[1]
    for a in range(ANIMALS):                                                  # 線が真ん中に来るよう、南の側は原の上の端の続きを描く
        e = int(np.ceil(w["sum"][m, a] / STEP)) + 1; x, y = w["x"][m, a, :e] % WIDE, (w["y"][m, a, :e] + WIDE / 2) % WIDE - WIDE / 2
        cut = np.nonzero((np.abs(np.diff(x)) > WIDE / 2) | (np.abs(np.diff(y)) > WIDE / 2))[0] + 1
        zoom.plot(np.insert(x, cut, np.nan), np.insert(y, cut, np.nan), color=col[a], lw=2.6)
    for ax in axes:
        ax.plot([0, LINE], [0, 0], color=INK, lw=1.5); ax.plot(at, np.zeros(len(at)), "o", color=BROWN, ms=7, zorder=5)
    axes[0].set_ylim(-20, WIDE); axes[0].set_title("原の全体", fontsize=12); mid = two.mean()
    zoom.set_xlim(mid - 200, mid + 200); zoom.set_ylim(-200, 200); zoom.set_aspect("equal"); zoom.set_xlabel("東西（m）"); zoom.set_ylabel("線からの南北（m）")
    zoom.set_title(f"並んだ2本のまわり（間は{round_half_up(two[1] - two[0], 1):.1f}m）", fontsize=12)
    h = [plt.Line2D([], [], color=PURPLE, label="2本を付けた1匹"), plt.Line2D([], [], color=GRAY, label="ほかの9匹"), plt.Line2D([], [], color=INK, lw=1.5, label="人が歩く線（1km）"), plt.Line2D([], [], color=BROWN, marker="o", ls="", label="線を横切った所")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.03)); fig.suptitle("向きが逆の2本が並ぶ。付けたのは同じ1匹だった", y=0.99)
    save(fig, "a4015_night.png", SRC + f"。向きの変わり方25度。乱数の種4015の{m + 1}晩め（2匹の跡が3本あり、並んだ組は1つだけで、それが同じ1匹だった最初の晩）", y=-0.05)
    out["figure_night"] = {"night": m + 1, "gap_m": float(two[1] - two[0])}

    # 図2：向きごと
    def bars(ax, x, S, c, off, solid):
        v = [s["value"] for s in S]
        ax.bar(x + off, v, 0.38, color=c if solid else "white", edgecolor=c, hatch=None if solid else "///", yerr=[s["pm"] for s in S], ecolor=INK, capsize=3)
        for a, s in zip(x + off, S):
            ax.text(a, s["value"] + s["pm"] + 1.5, f"{round_half_up(s['value'], 1):.1f}", ha="center", fontsize=9.5)
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); x = np.arange(3); c3 = [COLOR[t] for t in TURNS]
    bars(ax, x, [M[f"{t:g}"]["opposite"] for t in TURNS], c3, -0.2, True); bars(ax, x, [M[f"{t:g}"]["same_way"] for t in TURNS], c3, 0.2, False)
    ax.bar([0], [0], color=GRAY, label="向きが逆の2本（塗り）"); ax.bar([0], [0], color="white", edgecolor=GRAY, hatch="///", label="向きが同じ2本（斜線）")
    ax.set_xticks(x); ax.set_xticklabels([NAME[t] for t in TURNS]); ax.set_ylim(0, 105); ax.set_ylabel("同じ1匹の跡だった組（%）"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("並んだ2本が同じ1匹の跡だった割合は、曲がり方で大きく動く")
    save(fig, "a4015_by_turn.png", SRC + "。10匹・50m以内・20,000晩ずつ。縦の細い線は95%の幅")

    # 図3：匹数ごと
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); A = (2, 5, 10, 20); xs = np.arange(4)
    for t, mk in zip(TURNS, "o^s"):
        for q, ls in (("opposite", "-"), ("same_way", "--")):
            S = [(M[f"{t:g}"] if a == 10 else out["animals"][f"{a}_{t:g}"])[q] for a in A]
            ax.errorbar(xs, [s["value"] for s in S], [s["pm"] for s in S], color=COLOR[t], marker=mk, ls=ls, mfc=COLOR[t] if ls == "-" else "white", capsize=3, label=f"{NAME[t]}・向きが{'逆' if ls == '-' else '同じ'}")
    ax.set_xticks(xs); ax.set_xticklabels([f"{a}匹" for a in A]); ax.set_ylim(0, 103); ax.set_xlabel("原にいる動物の数"); ax.set_ylabel("同じ1匹の跡だった組（%）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_title("動物が少ないほど、同じ1匹の跡が多い")
    save(fig, "a4015_by_animals.png", SRC + "。50m以内・20,000晩ずつ。縦の細い線は95%の幅")
    write_csv(DATA / "by_animals.csv", [{"動物": a, "向きの変わり方": f"{t:g}", "2本の向き": "逆" if q == "opposite" else "同じ", "同じ1匹の組%": s["value"], "幅±": s["pm"]}
                                            for t in TURNS for q in ("opposite", "same_way") for a in A for s in [(M[f"{t:g}"] if a == 10 else out["animals"][f"{a}_{t:g}"])[q]]])
    json.dump(out, open(RES / "a4015_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("CPU 秒", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
