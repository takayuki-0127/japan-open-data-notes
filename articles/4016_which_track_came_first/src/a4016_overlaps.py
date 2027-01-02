"""4016 2匹の足跡が重なる組の割合と、だれの跡とも重ならない動物の割合（雪の足跡）

縦横2kmの架空の雪の原を、10匹の動物が一晩歩く。原の全部を見て、跡どうしが交わる所を数え、
45組のうち重なる組の割合、だれの跡とも重ならない動物の割合、場所によって上下が入れかわる組の割合を出す。
"""
import csv
import json
import time
from common import *

NO = 4016
SRC = "出典：作成者が置いた架空のデータ（記事4016）"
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
WAY_NIGHTS = 5_000                             # 重なりを数える晩の数
PART = 100                                     # 一度に作る晩の数


def overlaps(w):
    """PART晩ぶんの、跡どうしが交わる所の一覧（晩, 動物i, 動物j, iの歩いた長さ, jの歩いた長さ）。i＜j。
    歩いた1歩ずつを、1歩の2倍の幅のマスに入れ、同じマスと隣のマスにある2歩だけを比べる"""
    x, y, tot, st = w["x"], w["y"], w["sum"], w["step"]; side = 2 * st; cells = int(round(WIDE / side))
    m, who, k = np.nonzero(st * np.arange(x.shape[2] - 1) < tot[..., None])
    px, py = x[m, who, k], y[m, who, k]; ux, uy = x[m, who, k + 1] - px, y[m, who, k + 1] - py
    cx, cy = (np.floor((v % WIDE) / side).astype(int) % cells for v in (px, py))
    code = (m * cells + cx) * cells + cy; o = np.argsort(code, kind="stable"); s_code = code[o]; I, J = [], []
    for ax in (-1, 0, 1):
        for ay in (-1, 0, 1):
            goal = (m[o] * cells + (cx[o] + ax) % cells) * cells + (cy[o] + ay) % cells
            lo, hi = np.searchsorted(s_code, goal, "left"), np.searchsorted(s_code, goal, "right"); n = hi - lo
            i = np.repeat(np.arange(len(o)), n); j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
            i, j = o[i], o[j]; ok = who[i] < who[j]; I.append(i[ok]); J.append(j[ok])
    i, j = np.concatenate(I), np.concatenate(J)
    dx = (px[j] - px[i] + WIDE / 2) % WIDE - WIDE / 2; dy = (py[j] - py[i] + WIDE / 2) % WIDE - WIDE / 2
    cr = ux[i] * uy[j] - uy[i] * ux[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (dx * uy[j] - dy * ux[j]) / cr; t = (dx * uy[i] - dy * ux[i]) / cr
    ok = (s >= 0) & (s < 1) & (t >= 0) & (t < 1); i, j, s, t = i[ok], j[ok], s[ok], t[ok]; size = np.hypot(ux, uy)
    return m[i], who[i], who[j], k[i] * st + s * size[i], k[j] * st + t * size[j]


def reach(D):
    """矢印をたどって行ける相手（晩, 動物, 動物）"""
    T = D | np.eye(D.shape[1], dtype=bool)
    for _ in range(5):                                                        # 2の5乗＝32歩先まで。動物は20匹まで
        T = np.matmul(T.astype(np.float32), T.astype(np.float32)) > 0
    return T


def count(w):
    """1晩ごとの値と、組の数"""
    nights, A = w["sum"].shape; m, i, j, si, sj = overlaps(w); up = np.triu(np.ones((A, A), bool), 1); P = A * (A - 1) / 2
    early = si / w["sum"][m, i] < sj / w["sum"][m, j]                         # i が先に通った（下になる）。どの動物も一晩に均して歩く
    code = (m * A + i) * A + j; n = np.bincount(code, minlength=nights * A * A).reshape(nights, A, A)
    e = np.bincount(code, early, nights * A * A).reshape(nights, A, A)
    C = n > 0; S = C | C.transpose(0, 2, 1); alone = ~S.any(2)
    D = (e > 0) | ((n - e) > 0).transpose(0, 2, 1)                            # D[先, あと]：先の跡があとの跡の下にある所がある
    link, order = reach(S), reach(D); one = order & ~order.transpose(0, 2, 1)
    night = np.c_[C.sum((1, 2)) / P, alone.mean(1), (link & up).sum((1, 2)) / P, alone.any(1), n.sum((1, 2)) / P / 100,
                  ((one | one.transpose(0, 2, 1)) & up).sum((1, 2)) / P, (C & ((e == 0) | (e == n))).sum((1, 2)) / P]
    pair = [(n > 1).sum(), ((e > 0) & (e < n)).sum(), C.sum(), n.sum()]
    return night, pair


NIGHT_LABELS = ["overlap_pairs", "alone", "linked", "nights_with_alone", "overlaps_per_pair", "order_by_links", "order_direct"]
PAIR_LABELS = ["two_or_more", "mixed_order", "mixed_among_two_or_more"]


def run(seed, nights=WAY_NIGHTS, animals=ANIMALS, raw=False, **kw):
    """［　］は、1晩ごとの値は平均±1.96×標準誤差、組の割合は100晩のまとまりを1つずつ抜いて出す"""
    rng = np.random.default_rng(seed); N, Q = [], []
    for _ in range(nights // PART):
        a, b = count(walk(rng, PART, animals, **kw)); N.append(a); Q.append(b)
    N, Q = np.concatenate(N), np.array(Q, float); out = {}
    for c, lab in enumerate(NIGHT_LABELS):
        out[lab] = {"value": 100 * N[:, c].mean(), "pm": 196 * N[:, c].std() / np.sqrt(len(N))}
    for lab, cols in zip(PAIR_LABELS, ([0, 2], [1, 2], [1, 0])):
        v, e = ratio(Q[:, cols]); out[lab] = {"value": 100 * v, "pm": 100 * e}
    out["nights"] = nights
    return (out, N) if raw else out


ALL = NIGHT_LABELS + PAIR_LABELS


def spread(turn):
    """種を変えた5通り"""
    R = [run([NO * 100 + j, 1], turn=turn, raw=True) for j in range(1, 6)]
    out = {lab: {"low": min(r[0][lab]["value"] for r in R), "high": max(r[0][lab]["value"] for r in R)} for lab in ALL}
    N = np.concatenate([r[1] for r in R])
    for c, lab in enumerate(NIGHT_LABELS):
        out[lab]["pool"] = 100 * N[:, c].mean(); out[lab]["pool_pm"] = 196 * N[:, c].std() / np.sqrt(len(N))
    return out


def side(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def cuts(P, Q):
    """確かめ用：1歩ずつの線分の並び P と Q が交わる数。線分の両端が相手の線の反対側にあるかだけで決め、原をずらした9枚を全部見る"""
    n = 0; p = P[:, None]
    for ox in (-WIDE, 0, WIDE):
        for oy in (-WIDE, 0, WIDE):
            q = (Q + (ox, oy, ox, oy))[None]; a, b, c, d = p[..., 0], p[..., 1], p[..., 2], p[..., 3]; e, f, g, h = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
            n += int(((side(a, b, c, d, e, f) * side(a, b, c, d, g, h) < 0) & (side(e, f, g, h, a, b) * side(e, f, g, h, c, d) < 0)).sum())
    return n


def by_hand(nights=10):
    """別の作り：同じ道を折り返して1歩ずつ歩かせ、全部の線分の組を9枚の原で見る"""
    bad = seen = 0
    for turn in TURNS:
        w = walk(np.random.default_rng([NO, 1]), PART, turn=turn); m, i, j, *_ = overlaps(w); T = np.bincount((m * ANIMALS + i) * ANIMALS + j, minlength=PART * ANIMALS ** 2).reshape(PART, ANIMALS, ANIMALS)
        for r in range(nights):
            S = [np.array(hand_steps(w, r, a)) for a in range(ANIMALS)]
            for a in range(ANIMALS):
                for b in range(a + 1, ANIMALS):
                    n = cuts(S[a], S[b]); bad += n != T[r, a, b]; seen += n
    return {"pairs": nights * 3 * 45, "overlaps": seen, "different_pairs": bad}


def same_as_common(nights=100):
    """共通の場の数え方（全部の1歩の組を見る）と、上の overlaps の数がそろうか"""
    bad = seen = 0
    for turn in TURNS:
        w = walk(np.random.default_rng([NO, 1]), PART, turn=turn); m, i, j, si, sj = overlaps(w)
        for r in range(nights):
            a = meets(w, r); k = m == r; mine = np.c_[i[k], j[k], si[k], sj[k]]; other = np.c_[a[0], a[1], a[2], a[3]]
            mine, other = (v[np.lexsort(v.T[::-1])] for v in (mine, other)); seen += len(other)
            bad += not (mine.shape == other.shape and np.allclose(mine, other, atol=1e-6))
    return {"nights": 3 * nights, "overlaps": seen, "different_nights": bad}


def own_walk(nights=600, turn=TURN):
    """別の作り：乱数の引き方も歩き方も書き直した道で、重なる組と、だれとも重ならない動物を数える。
    1匹ずつ、残りの長さがなくなるまで1歩ずつ進め、原の端で折り返す。交わりは、線分の両端が相手の反対側にあるかで決める"""
    rng = np.random.default_rng([NO * 100 + 90, 1]); share, alone = [], []
    for _ in range(nights):
        seg, who = [], []
        for a in range(ANIMALS):
            left = rng.uniform(SHORT, LONG); px, py, h = rng.uniform(0, WIDE), rng.uniform(0, WIDE), rng.uniform(0, 360)
            while left > 0:
                h += rng.normal(0, turn); g = min(left, STEP); qx, qy = px + g * np.cos(np.radians(h)), py + g * np.sin(np.radians(h))
                seg.append((px, py, qx, qy)); who.append(a); px, py, left = qx % WIDE, qy % WIDE, left - g
        G, who = np.array(seg), np.array(who); H = np.zeros((ANIMALS, ANIMALS), bool)
        for a in range(ANIMALS - 1):
            p, q, w2 = G[who == a][:, None], G[who > a], who[who > a]
            ox = -WIDE * np.round((q[None, :, 0] - p[..., 0]) / WIDE); oy = -WIDE * np.round((q[None, :, 1] - p[..., 1]) / WIDE)  # いちばん近い写しへずらす
            e, f, g, i = q[:, 0] + ox, q[:, 1] + oy, q[:, 2] + ox, q[:, 3] + oy; A = [p[..., c] for c in range(4)]
            hit = (side(*A, e, f) * side(*A, g, i) < 0) & (side(e, f, g, i, A[0], A[1]) * side(e, f, g, i, A[2], A[3]) < 0)
            H[a, np.unique(w2[hit.any(0)])] = True
        share.append(H.sum() / 45); alone.append((~(H | H.T).any(1)).mean())
    f = lambda v: {"value": 100 * np.mean(v), "pm": 196 * np.std(v) / np.sqrt(nights)}
    return {"nights": nights, "overlap_pairs": f(share), "alone": f(alone)}


def main():
    t0 = time.process_time(); out = {"field_check": field(), "same_as_common": same_as_common(), "by_hand": by_hand(), "own_walk": own_walk()}
    out["formula_overlaps_per_pair"] = 2 * 1500 ** 2 / (np.pi * WIDE ** 2)
    M = out["main"] = {f"{t:g}": run([NO, 1], turn=t) for t in TURNS}
    out["remake"] = {f"{t:g}": spread(t) for t in TURNS}
    out["animals"] = {f"{a}_{t:g}": run([NO, 1], n, animals=a, turn=t) for a, n in ((5, WAY_NIGHTS), (20, 2_000)) for t in TURNS}
    out["step"] = {f"{st:g}m_{t:g}": run([NO, 1], n, step=st, turn=t) for st, n in ((40.0, WAY_NIGHTS), (10.0, WAY_NIGHTS), (5.0, 2_000)) for t in TURNS}
    out["double_walk"] = {f"{t:g}": run([NO, 1], 2_000, turn=t, short=600.0, long=5400.0) for t in TURNS}
    out["same_walk"] = {f"{t:g}": run([NO, 1], turn=t, short=1500.0, long=1500.0) for t in TURNS}
    out["no_turn"] = run([NO, 1], turn=0.0)
    rows = [({"場": "主な値", "向きの変わり方": k, "動物": 10, "晩の数": v["nights"]}, v) for k, v in M.items()]
    rows += [({"場": "匹数を変える", "向きの変わり方": k.split("_")[1], "動物": int(k.split("_")[0]), "晩の数": v["nights"]}, v) for k, v in out["animals"].items()]
    rows += [({"場": "刻み" + k.split("_")[0], "向きの変わり方": k.split("_")[1], "動物": 10, "晩の数": v["nights"]}, v) for k, v in out["step"].items()]
    rows += [({"場": "歩く長さ2倍", "向きの変わり方": k, "動物": 10, "晩の数": v["nights"]}, v) for k, v in out["double_walk"].items()]
    rows += [({"場": "歩く長さ全員1500m", "向きの変わり方": k, "動物": 10, "晩の数": v["nights"]}, v) for k, v in out["same_walk"].items()]
    rows.append(({"場": "曲がらない", "向きの変わり方": "0", "動物": 10, "晩の数": out["no_turn"]["nights"]}, out["no_turn"]))
    write_csv(RES / "variants.csv", flat(rows, ALL))

    # 図1：一晩の跡と重なり
    w = walk(np.random.default_rng([NO, 1]), PART); m, i, j, si, sj = overlaps(w); night, _ = count(w)
    r = int(np.nonzero((np.round(night[:, 0] * 45) == 8) & (np.round(night[:, 1] * 10) == 2))[0][0]); k = m == r
    alone = [a for a in range(ANIMALS) if a not in set(i[k]) | set(j[k])]; who = alone[0]
    fig, ax = plt.subplots(figsize=(6.6, 6.6)); draw_night(ax, w, r, [PURPLE if a == who else GRAY for a in range(ANIMALS)])
    X, Y = [], []
    for a, s in zip(i[k], si[k]):
        q = min(int(s // STEP), w["x"].shape[2] - 2); f = (s - q * STEP) / min(STEP, w["sum"][r, a] - q * STEP)
        X.append((w["x"][r, a, q] + f * (w["x"][r, a, q + 1] - w["x"][r, a, q])) % WIDE); Y.append((w["y"][r, a, q] + f * (w["y"][r, a, q + 1] - w["y"][r, a, q])) % WIDE)
    ax.plot(X, Y, "o", color=BROWN, ms=5, zorder=5, label="2匹の跡が重なる所"); ax.plot([], [], color=PURPLE, label="だれの跡とも重ならない1匹"); ax.plot([], [], color=GRAY, label="ほかの9匹")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9, frameon=False); ax.set_title(f"45組のうち重なるのは8組。重ならない動物は2匹")
    save(fig, "a4016_night.png", SRC + f"。向きの変わり方25度。乱数の種4016の{r + 1}晩め（平均に近い8組・2匹になる最初の晩）")
    out["figure_night"] = {"night": r + 1, "overlaps": int(k.sum()), "alone": len(alone)}

    # 図2：曲がり方ごと
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); x = np.arange(3); c = [COLOR[t] for t in TURNS]
    for lab, off, solid in (("overlap_pairs", -0.2, True), ("alone", 0.2, False)):
        S = [M[f"{t:g}"][lab] for t in TURNS]
        ax.bar(x + off, [s["value"] for s in S], 0.38, color=c if solid else "white", edgecolor=c, hatch=None if solid else "///", yerr=[s["pm"] for s in S], ecolor=INK, capsize=3)
        for a, s in zip(x + off, S):
            ax.text(a, s["value"] + s["pm"] + 1, f"{round_half_up(s['value'], 1):.1f}", ha="center", fontsize=10)
    ax.bar([0], [0], color=GRAY, label="重なる組（45組のうち。塗り）"); ax.bar([0], [0], color="white", edgecolor=GRAY, hatch="///", label="だれの跡とも重ならない動物（斜線）")
    ax.set_xticks(x); ax.set_xticklabels([NAME[t] for t in TURNS]); ax.set_ylim(0, 75); ax.set_ylabel("割合（%）"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("よく曲がる動物ほど、重なる組は少ない")
    save(fig, "a4016_by_turn.png", SRC + "。10匹・5,000晩ずつ。縦の細い線は95%の幅")

    # 図3：匹数ごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); xs = np.arange(3)
    for ax, lab, ti in zip(axes, ("overlap_pairs", "alone"), ("重なる組", "だれの跡とも重ならない動物")):
        for t, mk in zip(TURNS, "o^s"):
            S = [(M[f"{t:g}"] if a == 10 else out["animals"][f"{a}_{t:g}"])[lab] for a in (5, 10, 20)]; solid = lab == "overlap_pairs"
            ax.errorbar(xs, [s["value"] for s in S], [s["pm"] for s in S], color=COLOR[t], marker=mk, ls="-" if solid else "--", mfc=COLOR[t] if solid else "white", capsize=3, label=NAME[t])
        ax.set_xticks(xs); ax.set_xticklabels(["5匹", "10匹", "20匹"]); ax.set_ylim(0, 100); ax.set_title(ti, fontsize=12); ax.set_xlabel("原にいる動物の数")
    axes[0].set_ylabel("割合（%）"); axes[0].legend(fontsize=9, frameon=False, loc="upper left"); fig.suptitle("匹数で大きく動くのは、だれとも重ならない動物の方", y=1.02)
    save(fig, "a4016_by_animals.png", SRC + "。5匹・10匹は5,000晩、20匹は2,000晩ずつ。縦の細い線は95%の幅")
    write_csv(DATA / "by_animals.csv", [{"動物": a, "向きの変わり方": f"{t:g}", "重なる組%": s["overlap_pairs"]["value"], "重なる組の幅±": s["overlap_pairs"]["pm"], "重ならない動物%": s["alone"]["value"], "重ならない動物の幅±": s["alone"]["pm"]}
                                            for t in TURNS for a in (5, 10, 20) for s in [M[f"{t:g}"] if a == 10 else out["animals"][f"{a}_{t:g}"]]])
    json.dump(out, open(RES / "a4016_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("CPU 秒", round(time.process_time() - t0, 1))


if __name__ == "__main__":
    main()
