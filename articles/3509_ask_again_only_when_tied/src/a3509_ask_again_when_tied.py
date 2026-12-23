"""3509 同点で並ぶ回だけ、並んだ種どうしで違う項目を聞き直すと、当たりは何ポイント上がるのか（図鑑の引き方）

12項目を照らし、いちばん近い種が2つ以上のときだけ、その種どうしで答えの分かれる項目を全部、1回ずつ聞き直す。
聞き直した答えだけで、並んだ種の中のいちばん近い種を選ぶ（また同点なら、でたらめに1種）。乱数は [3509, 9]
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, answers, gaps, nearest, band, share_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, TABLES, ASKS, ITEMS, DATA, RES, BLUE, GREEN, INK)


NO = 3509
SRC = "出典：作成者が置いた架空のデータ（記事3509）。"
REMAKE = (350101, 350102, 350103, 350104, 350105)      # 場を作り直すときの種


def r4(v):
    """小数4桁（四捨五入）。入れ子のまま直す"""
    if isinstance(v, dict):
        return {str(k): r4(i) for k, i in v.items()}
    if isinstance(v, (list, tuple)):
        return [r4(i) for i in v]
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def diff(a, b):
    """同じ回どうしの差を表ごとに平均した［値, 幅の下, 幅の上］"""
    return band(np.asarray(a, float) - np.asarray(b, float))


def low_high(rows, *keys):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = []
    for r in rows:
        for k in keys:
            r = r[k]
        v.append(r[0] if isinstance(r, (list, tuple)) else r)
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(str(r4(r[k])) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3501）と照らす"""
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bar(ax, x, m, width=.4, dy=1.2, nd=2, fs=9.5, **kw):
    """棒と、95%の幅の細い線と、上の数字"""
    ax.bar(x, m[0], width=width, **kw); ax.plot([x, x], m[1:], color=INK, lw=1.1)
    ax.text(x, m[2] + dy, num(m[0], nd), ha="center", fontsize=fs)


def setup(seed, extra):
    """場と、聞き直しに使う乱数（新しい答えの間違い・同じ間違いのくり返し・また同点のときの選び）"""
    f = make_field(seed); g = np.random.default_rng([extra, 9])
    return f, {"again": g.random(f["miss"].shape), "same": g.random(f["miss"].shape), "pick": g.random((TABLES, ASKS))}


def scene(f, z, rate, items=ITEMS, keep=0.0):
    """1回ずつの、同点か・もとの当たり・聞き直したあとの当たり・聞き直す問いの数・並ぶ種の数・正しい種が並びの中にいるか。
    keep＝はじめの答えの間違い（と正しさ）をそのままくり返す割合"""
    t, w = f["table"], f["who"]; a = answers(f, rate); q = gaps(t, a, items); tie = q == q.min(-1, keepdims=True); n = tie.sum(-1); tied = n > 1
    old = nearest(q, f["pick"]) == w; inside = np.take_along_axis(tie, w[..., None], 2)[..., 0]
    yes = np.einsum("tak,tkj->taj", tie.astype(np.float32), t[..., :items].astype(np.float32))      # 並んだ種のうち「はい」の種の数
    split = np.zeros(a.shape, bool); split[..., :items] = (yes > .5) & (yes < n[..., None] - .5)
    a2 = answers(f, rate, u=np.where(z["same"] < keep, f["miss"], z["again"]))
    new = nearest(np.where(tie, gaps(t, a2, items, split).astype(float), 99.), z["pick"]) == w
    return {"tied": tied, "old": old, "new": np.where(tied, new, old), "asked": split.sum(-1) * tied, "n": n, "inside": inside}


def summary(s):
    tied = s["tied"]
    return {"tied": band(tied), "hit_before": band(s["old"]), "hit_after": band(s["new"]), "gain": diff(s["new"], s["old"]),
            "in_tied": {"hit_before": share_band(s["old"], tied), "hit_after": share_band(s["new"], tied), "true_inside": share_band(s["inside"], tied),
                        "asked": share_band(s["asked"], tied, 1.), "kinds": share_band(s["n"], tied, 1.), "two_kinds": share_band(s["n"] == 2, tied)},
            "hit_not_tied": share_band(s["old"], ~tied), "asked_per_try": band(s["asked"], 1.),
            "gain_ceiling": band(tied * (s["inside"].astype(float) - s["old"]))}


def plain_check(f, z, s, tables=4):
    """別の作り：1回ずつ、1種ずつ違いを数える。はじめの4枚×250回で、同点・聞き直す問いの数・当たりが同じ回の数"""
    same = 0; t = f["table"][..., :ITEMS].tolist()
    for i in range(tables):
        for j in range(ASKS):
            w = int(f["who"][i, j]); true = t[i][w]
            ans = [true[k] ^ int(f["miss"][i, j, k] < .05) for k in range(ITEMS)]; d = [sum(x != y for x, y in zip(ans, kind)) for kind in t[i]]
            top = [k for k in range(len(d)) if d[k] == min(d)]
            if len(top) == 1:
                got = (False, 0, top[0] == w)
            else:
                ask = [k for k in range(ITEMS) if len({t[i][c][k] for c in top}) == 2]
                e = [sum((true[k] ^ int(z["again"][i, j, k] < .05)) != t[i][c][k] for k in ask) for c in top]
                left = [c for c, v in zip(top, e) if v == min(e)]; got = (True, len(ask), left[min(int(z["pick"][i, j] * len(left)), len(left) - 1)] == w)
            same += got == (bool(s["tied"][i, j]), int(s["asked"][i, j]), bool(s["new"][i, j]))
    return {"checked": tables * ASKS, "same": same}


def main():
    out = {"field_check": check_field(), "main": {}, "by_items": [], "same_mistake": []}
    f, z = setup(FIELD_SEED, NO); per = {}
    for p in (.05, .1):
        for k in (8, 10, 12, 16, 24):
            s = scene(f, z, p, k); r = summary(s); out["by_items"].append({"miss_pct": round(p * 100), "items": k, **r})
            if k == ITEMS:
                out["main"][str(round(p * 100))] = r; per[p] = {i: s[i] for i in ("tied", "old", "new")}
                if p == .05:
                    out["plain_check"] = plain_check(f, z, s)
        for keep in (0., .25, .5, .75, 1.):
            s = scene(f, z, p, keep=keep); out["same_mistake"].append({"miss_pct": round(p * 100), "same_pct": round(keep * 100), "gain": diff(s["new"], s["old"]), "hit_after_in_tied": share_band(s["new"], s["tied"])})
    out["remake"] = []
    for sd in REMAKE:
        f, z = setup(sd, sd); r = {"seed": sd}
        for p in (.05, .1):
            v = summary(scene(f, z, p)); r[str(round(p * 100))] = {k: v[k][0] for k in ("tied", "hit_before", "hit_after", "gain")}
        out["remake"].append(r)
    out["remake_range"] = {p: {k: low_high(out["remake"], p, k) for k in ("tied", "hit_before", "hit_after", "gain")} for p in ("5", "10")}
    out = r4(out); (RES / "a3509_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_items.csv", [{"miss_pct": r["miss_pct"], "items": r["items"], **flat("tied", r["tied"]), **flat("hit_before", r["hit_before"]), **flat("hit_after", r["hit_after"]), **flat("gain", r["gain"]),
                                      "asked_in_tied": r["in_tied"]["asked"][0], "kinds_in_tied": r["in_tied"]["kinds"][0], "true_inside": r["in_tied"]["true_inside"][0]} for r in out["by_items"]])
    write_csv(RES / "same_mistake.csv", [{"miss_pct": r["miss_pct"], "same_pct": r["same_pct"], **flat("gain", r["gain"])} for r in out["same_mistake"]])
    write_csv(DATA / "by_table.csv", [{"table": i + 1, **{f"{k}_{round(p * 100)}": int(per[p][k][i].sum()) for p in (.05, .1) for k in ("tied", "old", "new")}} for i in range(TABLES)])

    # ---- 図1：もとの当たりと、同点の回だけ聞き直したあと ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for i, p in enumerate(("5", "10")):
        m = out["main"][p]; h = "//" if p == "10" else ""
        bar(ax, i - .21, m["hit_before"], color=BLUE, hatch=h, edgecolor="white", label="照らすだけ（同点ならでたらめに1種）" if i == 0 else None)
        bar(ax, i + .21, m["hit_after"], color=GREEN, hatch=h, edgecolor="white", label="同点の回だけ聞き直したあと" if i == 0 else None)
        ax.text(i, 111, f"同点で並ぶ回 {num(m['tied'][0])}%\n上がり {num(m['gain'][0])}ポイント", ha="center", va="center", fontsize=10)
    ax.set_xticks((0, 1)); ax.set_xticklabels(["答え間違い5%", "答え間違い10%"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 134); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前が当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2); ax.set_title("この場：同点の回だけ聞き直したときの当たり")
    save(fig, "a3509_before_after.png", SRC + "64種・12項目、表400枚×250回。細い縦線は95%の幅")

    # ---- 図2：同点の回だけの内わけ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for i, p in enumerate(("5", "10")):
        m = out["main"][p]["in_tied"]; h = "//" if p == "10" else ""
        bar(ax, i - .27, m["hit_before"], .25, color=BLUE, hatch=h, edgecolor="white", label="でたらめに1種を選ぶ" if i == 0 else None)
        bar(ax, i, m["hit_after"], .25, color=GREEN, hatch=h, edgecolor="white", label="違う項目を聞き直して選ぶ" if i == 0 else None)
        bar(ax, i + .27, m["true_inside"], .25, color="white", edgecolor=GREEN, hatch=h, label="並んだ種の中に正しい種がいる（上がりの頭打ち）" if i == 0 else None)
    ax.set_xticks((0, 1)); ax.set_xticklabels(["答え間違い5%", "答え間違い10%"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 130); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("同点の回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2); ax.set_title("同点で並んだ回だけで見た当たり")
    save(fig, "a3509_inside_ties.png", SRC + "64種・12項目、同点で並んだ回だけ。細い縦線は95%の幅")

    # ---- 図3：上がらない例 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for p, ls, face in ((5, "-", GREEN), (10, "--", "white")):
        a = [r for r in out["by_items"] if r["miss_pct"] == p]; b = [r for r in out["same_mistake"] if r["miss_pct"] == p]
        for ax, x, v in ((axs[0], [r["items"] for r in a], [r["gain"] for r in a]), (axs[1], [r["same_pct"] for r in b], [r["gain"] for r in b])):
            ax.plot(x, [m[0] for m in v], color=GREEN, ls=ls, marker="o", mfc=face, label=f"答え間違い{p}%")
            for i, m in zip(x, v):
                ax.plot([i, i], m[1:], color=INK, lw=1); up = p == 10
                ax.text(i, m[0] + (.7 if up else -.5), num(m[0]).replace("-", "−"), ha="left" if up else "right", va="bottom" if up else "top", fontsize=9)
    for ax in axs:
        ax.axhline(0, color=INK, lw=.9, ls=":"); ax.set_ylim(-2, 17)
    axs[0].set_xlim(5.6, 26.4); axs[1].set_xlim(-16, 114); axs[0].set_xticks((8, 10, 12, 16, 24)); axs[0].set_xlabel("照らす項目の数"); axs[0].set_ylabel("当たりの上がり（ポイント）"); axs[0].set_title("項目が多いと上がりは小さい", fontsize=12)
    axs[1].set_xticks((0, 25, 50, 75, 100)); axs[1].set_xlabel("はじめと同じ答えをくり返す割合（%）"); axs[1].set_title("同じ答えのくり返しでも小さくなる（12項目）", fontsize=12); axs[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "a3509_when_no_gain.png", SRC + "64種、表400枚×250回。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["plain_check"])


if __name__ == "__main__":
    main()
