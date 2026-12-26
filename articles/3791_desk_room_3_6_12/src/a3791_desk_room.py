"""3791 机に片方を3枚・6枚・12枚までしか置けないとき、20組を作り終えるまでに靴下を手に取る回数（靴下の片割れ）"""
import csv, json
from functools import lru_cache
from common import *

ARTICLE = 3791
SRC = "出典：作成者が置いた架空の靴下の山（乱数の種 3791）"
ROOMS = (3, 6, 12)
LINE = {3: "-", 6: "--", 12: ":"}


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "band_low": lo, "band_high": hi}


def spread(v):
    """回ごとの幅：10%点・真ん中・90%点と、いちばん小さい値・大きい値"""
    v = np.asarray(v)
    return {"q10": int(q_inv(v, .1)), "q50": int(q_inv(v, .5)), "q90": int(q_inv(v, .9)), "min": int(v.min()), "max": int(v.max())}


def place(main, again):
    """主な値が、作り直し5通りのいちばん小さい値〜大きい値のどこにあるか"""
    lo, hi = min(again), max(again)
    return {"main": main, "remake_values": again, "remake_min": lo, "remake_max": hi, "place": "下に外れる" if main < lo else "上に外れる" if main > hi else "範囲の中"}


def write_csv(path, rows):
    """小数は四捨五入で4桁。名前にコンマが入れば引用符で囲む"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([round_half_up(x, 4) if isinstance(x, float) else x for x in r.values()])


def write_json(path, out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def whisker(ax, x, b):
    ax.plot([x, x], [b["band_low"], b["band_high"]], color=INK, lw=1.2)


def progress_exact(room, pairs=PAIRS):
    """かごに戻してまぜる決まりで、g 組目ができるまでに手に取る回数と、かごに戻す回数の平均［1〜pairs 組目］を、かごと机の枚数の移り方を全部足して出す"""
    p = {(2 * pairs, 0): 1.0}; use = np.zeros(pairs); back = np.zeros(pairs)      # g 組できている間に手に取る回数と、そのうちかごに戻す回数
    for b in range(2 * pairs, 0, -1):
        for s in range(room + 1):
            q = p.get((b, s), 0)
            if not q:
                continue
            g = (2 * pairs - b - s) // 2
            if s == room:
                use[g] += q * b / s; back[g] += q * (b / s - 1); p[b - 1, s - 1] = p.get((b - 1, s - 1), 0) + q
            else:
                use[g] += q; m = min(s / b, 1)
                if s:
                    p[b - 1, s - 1] = p.get((b - 1, s - 1), 0) + q * m
                if m < 1:
                    p[b - 1, s + 1] = p.get((b - 1, s + 1), 0) + q * (1 - m)
    return np.cumsum(use), np.cumsum(back)


def aside_exact(room, pairs=PAIRS):
    """横によけておく決まりの、手に取る回数の平均を数え上げで出す。かごの靴下を、相手が机・かご・横のどこにあるかで分けて数える"""
    @lru_cache(None)
    def go(a, p, c, d, q):                               # かご：相手が机の a 枚・2枚ともかごの p 組・相手が横の c 枚。横：相手が机の d 枚・2枚とも横の q 組
        n = a + 2 * p + c
        if n == 0:
            return go(d, q, 0, 0, 0) if d + q else 0.0
        out = 1.0 + (a / n * go(a - 1, p, c, d, q) if a else 0)
        if a + d < room:
            return out + (2 * p / n * go(a + 1, p - 1, c, d, q) if p else 0) + (c / n * go(a, p, c - 1, d + 1, q) if c else 0)
        return out + (2 * p / n * go(a, p - 1, c + 1, d, q) if p else 0) + (c / n * go(a, p, c - 1, d, q + 1) if c else 0)
    return go(0, pairs, 0, 0, 0)


def by_hand(room, seed, runs=10000, aside=False):
    """別の作り：1回ずつ、かごを並びで、机を集合で持って進める（乱数も別）。1組できるたびの、手に取った回数［回×組］"""
    rng = np.random.default_rng([seed, 9]); out = []
    for _ in range(runs):
        box, side, desk, took, row = list(range(40)), [], set(), 0, []
        while box:
            i = int(rng.random() * len(box)); s = box[i]; took += 1
            if s // 2 in desk:
                desk.remove(s // 2); box.pop(i); row.append(took)
            elif len(desk) < room:
                desk.add(s // 2); box.pop(i)
            elif aside:
                side.append(box.pop(i))
            if not box:
                box, side = side, []
        out.append(row)
    return np.array(out)


def main():
    out = {}; took = {c: limited_desk(c, ARTICLE) for c in ROOMS}; put = {c: limited_desk(c, ARTICLE, aside=True) for c in ROOMS}
    again = {c: [limited_desk(c, ARTICLE * 100 + k) for k in range(1, 6)] for c in ROOMS}; again_put = {c: [limited_desk(c, ARTICLE * 100 + k, aside=True) for k in range(1, 6)] for c in ROOMS}
    out["main"] = {c: {**band(v), "exact": limited_exact(c), **spread(v), "never_put_back_pct": float((v == 40).mean() * 100)} for c, v in took.items()}
    out["remake"] = {c: place(float(took[c].mean()), [float(v.mean()) for v in again[c]]) for c in ROOMS}
    ex = {c: limited_exact(c) for c in range(1, 21)}; out["exact"] = ex
    out["cut"] = {"3to6": {"counted": float(took[3].mean() - took[6].mean()), "exact": ex[3] - ex[6]}, "6to12": {"counted": float(took[6].mean() - took[12].mean()), "exact": ex[6] - ex[12]}}
    out["aside"] = {c: {**band(put[c]), "exact": aside_exact(c), **spread(put[c]), **dict(zip(("ratio", "ratio_low", "ratio_high"), ratio_band(put[c], took[c])))} for c in ROOMS}
    out["aside_remake"] = {c: place(float(put[c].mean()), [float(v.mean()) for v in again_put[c]]) for c in ROOMS}
    out["other_pairs_exact"] = {n: {c: limited_exact(c, n) for c in ROOMS} for n in (10, 20, 40)}

    # 何組できた所で、手に取る回数の何割を使ったか
    both = {c: progress_exact(c) for c in (*ROOMS, 20)}; pro = {c: v[0] for c, v in both.items()}; back = {c: both[c][1] for c in ROOMS}; hand = {c: by_hand(c, ARTICLE) for c in ROOMS}; hand_put = {c: by_hand(c, ARTICLE, aside=True) for c in ROOMS}
    out["progress_exact"] = {c: {g: {"took": float(v[g - 1]), "share_pct": float(v[g - 1] / v[-1] * 100)} for g in (5, 10, 15, 20)} for c, v in pro.items()}
    out["put_back_exact"] = {c: {g: {"times": float(v[g - 1]), "share_pct": float(v[g - 1] / v[-1] * 100)} for g in (5, 10, 15, 20)} for c, v in back.items()}
    out["progress_last5"] = {c: float(v[-1] - v[14]) for c, v in pro.items()}
    out["progress_by_hand"] = {c: {g: float(hand[c][:, g - 1].mean()) for g in (5, 10, 15, 20)} for c in ROOMS}
    out["by_hand_aside"] = {c: float(hand_put[c][:, -1].mean()) for c in ROOMS}
    out["by_hand_aside_band"] = {c: band(hand_put[c][:, -1]) for c in ROOMS}
    out["by_hand_band"] = {c: band(hand[c][:, -1]) for c in ROOMS}
    out["progress_total_equals_exact"] = {c: bool(abs(pro[c][-1] - ex[c]) < 1e-9) for c in pro}
    write_json(RES / "a3791_main.json", out)
    write_csv(RES / "by_room.csv", [{"room": c, "exact_took": v, "counted_took": out["main"][c]["mean"] if c in ROOMS else "", "aside_exact_took": aside_exact(c), "aside_counted_took": out["aside"][c]["mean"] if c in ROOMS else ""} for c, v in ex.items()])
    write_csv(RES / "progress.csv", [{"pairs_done": g, **{f"took_room_{c}": float(pro[c][g - 1]) for c in (*ROOMS, 20)}, **{f"put_back_room_{c}": float(back[c][g - 1]) for c in ROOMS}} for g in range(1, 21)])
    write_csv(DATA / "took_counts.csv", [{"room": c, "took": int(k), "runs": int(n)} for c in ROOMS for k, n in zip(*np.unique(took[c], return_counts=True))])

    # 図1：置き場の枚数ごと
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(2, 21)
    ax.plot(x, [ex[c] for c in x], ":", color=INK, lw=1.6, label="数え上げ（2〜20枚）"); ax.axhline(40, color=BLUE, lw=1.8, label="限りがないとき（40回）")
    for c in ROOMS:
        v = out["main"][c]["mean"]; ax.plot(c, v, "o", color=ORANGE, ms=9, label="数えた値（3・6・12枚）" if c == 3 else None); ax.text(c + .35, v + 4, f"{c}枚：{r1(v)}回")
    ax.set_xlabel("机に置ける片方（枚）"); ax.set_ylabel("手に取る回数の平均（回）"); ax.set_ylim(0, 215); ax.set_xlim(1.5, 20.5); ax.set_xticks(range(2, 21, 2)); ax.legend(frameon=False); ax.set_title("置き場を増やした効き目は、始めが大きく先は細る"); save(fig, "a3791_by_room.png", SRC + "。20,000回の平均")

    # 図2：何組できた所で使ったか
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = np.arange(0, 21)
    for c in ROOMS:
        ax.plot(g, [0, *pro[c]], LINE[c], color=ORANGE, lw=2.2, label=f"{c}枚まで")
    ax.plot(g, [0, *pro[20]], color=BLUE, lw=1.8, label="限りなし"); ax.axvline(10, color=GRAY, lw=1); ax.set_xticks(range(0, 21, 5)); ax.set_xlim(0, 20.4); ax.set_ylim(0, 140); ax.set_xlabel("できた組（組目）"); ax.set_ylabel("そこまでに手に取った回数の平均（回）"); ax.legend(frameon=False); ax.set_title("どの置き場でも、手に取る回数の7割あまりは始めの10組で使う"); save(fig, "a3791_progress.png", "出典：作成者が置いた架空の靴下の山。乱数を使わない数え上げ")

    # 図3：回ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(7.8, 5.8), sharex=True)
    for ax, c in zip(axes, ROOMS):
        ax.hist(took[c], bins=np.arange(39.5, 306, 5), weights=np.full(len(took[c]), 100 / len(took[c])), color=LIGHT, label=f"{c}枚まで"); ax.axvline(took[c].mean(), color=ORANGE, lw=2, label=f"平均{r1(took[c].mean())}回"); ax.legend(frameon=False, loc="upper right"); ax.set_ylabel("回の割合（%）")
    axes[2].set_xlabel("手に取る回数（回。5回ごと）"); axes[0].set_title("1回ごとの手に取る回数"); axes[0].set_xlim(35, 310); fig.tight_layout(); save(fig, "a3791_spread.png", SRC + "。20,000回")

    # 図4：戻し方
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, c in enumerate(ROOMS):
        for dx, b, col, lab in ((-.2, out["main"][c], ORANGE, "すぐかごに戻してまぜる"), (.2, out["aside"][c], GRAY, "横によけて、かごが空になってから戻す")):
            ax.bar(i + dx, b["mean"], width=.36, color=col, label=lab if i == 0 else None); whisker(ax, i + dx, b); ax.text(i + dx, b["mean"] + 3, r1(b["mean"]), ha="center")
    ax.axhline(40, color=BLUE, lw=1.6, label="限りがないとき（40回）"); ax.set_xticks(range(3), [f"{c}枚まで" for c in ROOMS]); ax.set_ylim(0, 155); ax.set_ylabel("手に取る回数の平均（回）"); ax.legend(frameon=False); ax.set_title("置けない分の戻し方でも、手に取る回数は変わる"); save(fig, "a3791_put_back.png", SRC + "。20,000回の平均")


if __name__ == "__main__":
    main()
