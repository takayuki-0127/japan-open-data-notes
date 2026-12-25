"""3654 一緒になくした2つの物の片方が見つかったとき、となりの部屋を先に見るのと元の順で続けるのとでは、2つともそろうまでの時間は、近くにある割合が0・5割・10割でどう入れかわるのか？（なくし物の探し方）

1つ目は共通の場の物。2つ目は、近くにある回では1つ目の部屋のとなり（横か縦）に、そうでない回ではありそうな割合のとおりに置く。
ありそうな順に探し、片方が見つかったら、となりを1回ずつ先に見る探し方と、元の順のまま続ける探し方を、同じ回どうしで比べる。
"""
import json
from common import *

ART = 3654
SRC = "出典：作成者が置いた架空の20部屋と2つの物（乱数の種 3645・3654）"
SHARES = (0, .05, .1, .2, .3, .5, .7, 1)       # 2つ目が1つ目のとなりにある割合


class Field:
    """共通の場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.k = found_try(self.v, self.find)

    def rng(self, i=0):
        return np.random.default_rng([ART, i] if not self.redo else [ART, self.redo, i])


KINDS = {"flat": "弱い偏り", "steep": "強い偏り", "cluster": "近くに集まる", "find50": "1回で5割", "row": "1列", "rooms40": "40部屋"}
REMAKE = [364501, 364502, 364503, 364504, 364505]


def m(x):
    """秒の列を分にして、平均と幅"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(x):
    x = np.asarray(x) / 60
    return {"median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def show(ax, x, band, color, **kw):
    """値の点と幅の線"""
    b = np.array(band); ax.errorbar(x, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], color=color, ecolor=INK, elinewidth=1, capsize=3, **kw)


def pair(f, room2, v2, side):
    """2つともそろうまでの時間と、1つ目が見つかった時間（秒）。side=True なら、片方が見つかったすぐ後に、
    その部屋のとなりをありそうな順に1回ずつ見てから、元の順の続きへ戻る"""
    n = RUNS; adj = f.walk == STEP_S; t = np.zeros(n, np.int64); here = np.zeros(n, np.int64); i = np.zeros(n, np.int64)
    used = np.zeros((n, 2), np.int64); have = np.zeros((n, 2), bool); first = np.zeros(n, np.int64); out = np.zeros(n, np.int64)
    todo = np.full((n, 5), -1); at = np.zeros(n, np.int64); rooms = np.stack([f.room, room2], 1); V = np.stack([f.v, v2], 1); live = np.arange(n)
    while len(live):
        L = live; near = todo[L, at[L]] >= 0; r = np.where(near, todo[L, at[L]], f.likely[L, i[L] % f.n]); at[L] += near; i[L] += ~near
        t[L] += f.walk[here[L], r] + LOOK_S; here[L] = r; none = ~have[L].any(1)
        for a in (0, 1):
            s = (rooms[L, a] == r) & ~have[L, a]
            if used[L, a].max() >= TRIES:
                raise RuntimeError("乱数が足りない")
            have[L, a] |= s & (V[L, a, used[L, a]] < f.find); used[L, a] += s
        both = have[L].all(1); one = none & have[L].any(1); first[L[one]] = t[L[one]]; out[L[both]] = t[L[both]]
        if side:
            g = L[one & ~both]; score = np.where(adj[here[g]], f.p[g], -1); o = np.argsort(-score, 1, kind="stable")[:, :4]
            todo[g, :4] = np.where(np.take_along_axis(score, o, 1) >= 0, o, -1)
        live = L[~both]
    return out, first


def by_hand(f, room2, v2, side, c):
    """別の作り：1回分を1部屋ずつたどる"""
    left = {0: int(f.room[c]), 1: int(room2[c])}; draws = [iter(f.v[c]), iter(v2[c])]; t = here = i = 0; todo = []; asked = False
    while left:
        if todo:
            r = todo.pop(0)
        else:
            r = int(f.likely[c, i % f.n]); i += 1
        t += int(f.walk[here, r]) + LOOK_S; here = r
        for a in [a for a in left if left[a] == r]:
            if next(draws[a]) < f.find:
                del left[a]
        if side and not asked and len(left) == 1:
            asked = True; todo = sorted([q for q in range(f.n) if f.walk[r, q] == STEP_S], key=lambda q: (-f.p[c, q], q))
    return t


def second_item(f):
    """近くにあるかを決める値、となりの部屋、関わりのない部屋、2つ目が見つかるかどうかの値"""
    r = f.rng(); c, x, y = r.random(RUNS), r.random(RUNS), r.random(RUNS); v2 = r.random((RUNS, TRIES)); adj = f.walk == STEP_S; cnt = adj.sum(1)
    near = np.array([np.r_[np.flatnonzero(a), [0] * 5][:5] for a in adj])[f.room, (x * cnt[f.room]).astype(int)]
    return c, near, pick_room(f.p, y), v2


def scene(f, shares):
    c, near, far, v2 = second_item(f); o = {}; D = {}
    for s in shares:
        b = np.where(c < s, near, far); A, fa = pair(f, b, v2, False); B, _ = pair(f, b, v2, True); D[s] = (A, B)
        o[str(s)] = {"keep": m(A), "side": m(B), "keep_minus_side": m(A - B), "first": m(fa), "side_earlier_pct": pc(B < A), "same_pct": pc(A == B), "keep_earlier_pct": pc(B > A),
                     "after_first_keep": m(A - fa), "after_first_side": m(B - fa), "keep_dist": dist(A), "side_dist": dist(B), "side_wins_by": m((A - B)[B < A]), "keep_wins_by": m((B - A)[B > A]), "next_door_pct": pc(f.walk[f.room, b] == STEP_S), "same_room_pct": pc(b == f.room)}
    d0, d1 = D[0][0] - D[0][1], D[1][0] - D[1][1]
    o["turning_share_pct"] = [100 * z for z in ratio_band(-d0, d1 - d0)]     # 0と10割の差をまっすぐ結んで0になる割合
    return o, D


def main():
    f = Field(); out = {"field_check": field_result()}; o, D = scene(f, SHARES); out["main"] = o
    c, near, far, v2 = second_item(f); b = np.where(c < .5, near, far)
    out["by_hand_first_1000_equal"] = all(bool((np.array([by_hand(f, b, v2, s, i) for i in range(1000)]) == D[.5][int(s)][:1000]).all()) for s in (False, True))
    out["remake"] = {str(s): scene(Field(seed=s), (0, .05, .1, .5, 1))[0] for s in REMAKE}
    out["kinds"] = {k: scene(Field(k), (0, .1, 1))[0] for k in KINDS}
    write_json(out)
    H = ["keep", "keep_low", "keep_high", "side", "side_low", "side_high", "diff", "diff_low", "diff_high"]; flat = lambda d: [*d["keep"], *d["side"], *d["keep_minus_side"]]
    write_csv(DATA / "by_share.csv", ["near_share"] + H, [[s] + flat(o[str(s)]) for s in SHARES])
    write_csv(RES / "settings.csv", ["changed", "value", "near_share"] + H, [[n, k, s] + flat(d[str(s)]) for n in ("remake", "kinds") for k, d in out[n].items() for s in (0, .1, 1)])
    q = np.array([.1, .25, .5, .75, .9]); write_csv(DATA / "each_run.csv", ["near_share", "way", "p10", "p25", "median", "p75", "p90"], [[s, w, *[float(q_inv(D[s][j] / 60, z)) for z in q]] for s in (0, .5, 1) for j, w in enumerate(("keep", "side"))])

    x = 100 * np.array(SHARES)
    # ---- 図1：近くにある割合ごとの平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    show(ax, x, [o[str(s)]["keep"] for s in SHARES], BLUE, marker="o", lw=1.8, label="元の順のまま続ける"); show(ax, x, [o[str(s)]["side"] for s in SHARES], ORANGE, marker="o", lw=1.8, label="となりを先に見る")
    ax.set_xlabel("2つ目が、1つ目のとなりの部屋にある割合（%）"); ax.set_ylabel("2つともそろうまでの平均（分）"); ax.set_ylim(0, 70); ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.set_title("近くにあるほど、となりを先に見る側が早くそろう"); save(fig, "a3654_by_share.png", SRC + "。縦の線は幅")

    # ---- 図2：入れかわる所 ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); S = (0, .05, .1, .2); d = lambda z: [z[str(s)]["keep_minus_side"][0] for s in (0, .05, .1)]
    for i, z in enumerate(out["remake"].values()): ax.plot([0, 5, 10], d(z), "o", color=GRAY, ms=4, label="場を作り直した5通り" if i == 0 else None, zorder=1)
    show(ax, [100 * s for s in S], [o[str(s)]["keep_minus_side"] for s in S], ORANGE, fmt="o", ms=7, label="主な場")
    e0, e1 = o["0"]["keep_minus_side"][0], o["1"]["keep_minus_side"][0]; ax.plot([0, 20], [e0, e0 + .2 * (e1 - e0)], ":", color=INK, label="0%と100%の値をまっすぐ結んだ線"); ax.axhline(0, color=GRAY, lw=1)
    t = o["turning_share_pct"][0]; ax.annotate(f"入れかわる所 約{t:.1f}%", (t, 0), (t + 1.2, -1.7), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("2つ目が、1つ目のとなりの部屋にある割合（%）"); ax.set_ylabel("元の順 − となりを先（分）\n0より上なら、となりを先が早い", linespacing=1.6); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("近くにある割合が1割弱で、早い側が入れかわる"); save(fig, "a3654_turning_share.png", SRC)

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True); names = ["主な場"] + list(KINDS.values()); Z = [o] + list(out["kinds"].values()); yy = np.arange(len(Z))
    for ax, key, tt in ((axes[0], "0", "近くにある割合 0"), (axes[1], "1", "近くにある割合 10割"), (axes[2], None, "入れかわる割合")):
        b = np.array([z["turning_share_pct"] if key is None else z[key]["keep_minus_side"] for z in Z])
        ax.barh(yy, b[:, 0], color=[ORANGE] + [GRAY] * 6, height=.6, xerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], ecolor=INK, capsize=2); ax.axvline(0, color=INK, lw=.8); ax.set_title(tt, fontsize=12)
        ax.set_xlabel("近くにある割合（%）" if key is None else "元の順 − となりを先（分）", fontsize=10)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(names); axes[0].invert_yaxis(); fig.tight_layout(w_pad=2)
    save(fig, "a3654_settings.png", SRC + "。黒い線は幅。左の図は、0より左なら元の順が早い")


if __name__ == "__main__":
    main()
