"""3512 答えに応じて次の質問を選び、見込みが9割になったら止めると、質問は平均何問減り、当たりは何ポイント動くのか（図鑑の引き方）

見込みは、はじめ64種とも同じ。答え1つごとに、合う種には（1−間違いの割合）、合わない種には間違いの割合を掛け、合計を1に直す。
次の質問は、まだ聞いていない項目のうち「はい」の種の見込みの合計が5割にいちばん近いもの（同じなら番号の小さい方）。この場面で足す乱数はない
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, answers, gaps, nearest, branch, band, share_band, q_inv, field_check, rounded, round_half_up, save,
                    FIELD_EXPECTED, FIELD_SEED, TABLES, ASKS, ITEMS, DATA, RES, BLUE, ORANGE, GREEN, INK)


NO = 3512
SRC = "出典：作成者が置いた架空のデータ（記事3512）。"
STOPS = (.7, .8, .9, .95, .99)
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


def ask(f, rate, stop, believe=None, smart=True, items=ITEMS):
    """1回ずつの、答えた種と、聞いた問いの数。believe＝見込みの計算に使う間違いの割合、smart=False なら番号の順に聞く"""
    b = believe or rate; t = f["table"][..., :items].astype(np.float32); a = answers(f, rate); n = np.zeros((TABLES, ASKS), int)
    P = np.full((TABLES, ASKS, t.shape[1]), 1 / t.shape[1], np.float32); used = np.zeros((TABLES, ASKS, items), bool); on = np.ones((TABLES, ASKS), bool)
    for k in range(items):
        on &= P.max(-1) < stop
        if not on.any():
            break
        half = np.abs(np.matmul(P, t) - .5) + used * 9.
        j = np.round(half, 5).argmin(-1) if smart else np.full(on.shape, k)
        x = np.take_along_axis(a, j[..., None], 2)[..., 0]; bit = np.take_along_axis(t.transpose(0, 2, 1), j[..., None], 1)
        Q = P * np.where(bit == x[..., None], 1 - b, b); Q /= Q.sum(-1, keepdims=True); P = np.where(on[..., None], Q, P).astype(np.float32)
        np.put_along_axis(used, j[..., None], True, 2); n += on
    s = np.where(P >= P.max(-1, keepdims=True) * (1 - 1e-4), 0, 1)
    return nearest(s, f["pick"]), n


def summary(f, m, n, full, items=ITEMS):
    h = m == f["who"]; early = n < items
    r = {"asked": band(n, 1.), "fewer": band(12 - n, 1.), "hit": band(h), "move": diff(h, full), "early": band(early), "hit_early": share_band(h, early),
         "full_when_early": share_band(full, early), "asked_q10_50_90": [int(q_inv(n, q)) for q in (.1, .5, .9)]}
    if (~early).any():
        r["hit_to_the_end"] = share_band(h, ~early); r["full_to_the_end"] = share_band(full, ~early)
    return r


def match(f, rate, items=ITEMS):
    return nearest(gaps(f["table"], answers(f, rate), items), f["pick"])


def plain_check(f, m, n, rate=.05, tables=4):
    """別の作り：1回ずつ、合った数と違った数から見込みを出し直して次の質問を選ぶ。はじめの4枚×250回で、答えと問いの数が同じ回の数"""
    a = answers(f, rate); same = 0
    for i in range(tables):
        t = f["table"][i, :, :ITEMS].tolist(); kinds = range(len(t))
        for j in range(ASKS):
            asked = []; gap = [0] * len(t)
            while True:
                q = [(1 - rate) ** (len(asked) - g) * rate ** g for g in gap]; total = sum(q); q = [v / total for v in q]
                if max(q) >= .9 or len(asked) == ITEMS:
                    break
                far = {k: round(abs(sum(q[c] for c in kinds if t[c][k]) - .5), 5) for k in range(ITEMS) if k not in asked}
                k = min(far, key=lambda v: (far[v], v)); asked.append(k); gap = [g + (t[c][k] != int(a[i, j, k])) for c, g in zip(kinds, gap)]
            top = [c for c in kinds if gap[c] == min(gap)]
            same += top[min(int(f["pick"][i, j] * len(top)), len(top) - 1)] == m[i, j] and len(asked) == n[i, j]
    return {"checked": tables * ASKS, "same": int(same)}


def main():
    out = {"field_check": check_field(), "main": {}, "by_stop": [], "other_cases": []}
    f = make_field(FIELD_SEED); w = f["who"]; full = {p: match(f, p) == w for p in (.05, .1)}; tree = {p: branch(f["table"], f["depth"], answers(f, p)) for p in (.05, .1)}
    out["full"] = {str(round(p * 100)): band(v) for p, v in full.items()}; out["branch"] = {str(round(p * 100)): band(v == w) for p, v in tree.items()}
    out["sure_after_six_matches"] = {str(round(p * 100)): 100 * (1 - p) ** 6 for p in (.05, .1)}; counts = {}
    for p in (.05, .1):
        key = str(round(p * 100))
        for st in STOPS:
            m, n = ask(f, p, st); r = summary(f, m, n, full[p]); out["by_stop"].append({"miss_pct": round(p * 100), "stop_pct": round(st * 100), **r})
            if st == .9:
                out["main"][key] = r; counts[p] = (n, m == w)
                if p == .05:
                    out["plain_check"] = plain_check(f, m, n)
            if st == .7 and p == .05:
                out["stop70_same_as_branch"] = int((m == tree[p]).sum())
    out["asked_share"] = {str(round(p * 100)): {k: band(counts[p][0] == k) for k in range(6, 13)} for p in counts}
    for name, p, kw in (("番号の順に聞く", .05, {"smart": False}), ("番号の順に聞く", .1, {"smart": False}), ("本当は10%を5%と思う", .1, {"believe": .05}), ("本当は5%を10%と思う", .05, {"believe": .1}),
                        ("24項目の中から選ぶ", .05, {"items": 24}), ("24項目の中から選ぶ", .1, {"items": 24})):
        m, n = ask(f, p, .9, **kw); r = summary(f, m, n, full[p], kw.get("items", ITEMS)); out["other_cases"].append({"case": name, "miss_pct": round(p * 100), **r})
    out["full_24"] = {str(round(p * 100)): band(match(f, p, 24) == w) for p in (.05, .1)}
    del f
    out["remake"] = []
    for sd in REMAKE:
        f = make_field(sd); r = {"seed": sd}
        for p in (.05, .1):
            m, n = ask(f, p, .9); v = summary(f, m, n, match(f, p) == f["who"]); r[str(round(p * 100))] = {k: v[k][0] for k in ("asked", "fewer", "hit", "move", "early", "hit_early")}
        out["remake"].append(r); del f
    out["remake_range"] = {p: {k: low_high(out["remake"], p, k) for k in out["remake"][0][p]} for p in ("5", "10")}
    out = r4(out); (RES / "a3512_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ks = ("asked", "fewer", "hit", "move", "early", "hit_early")
    write_csv(RES / "by_stop.csv", [{"miss_pct": r["miss_pct"], "stop_pct": r["stop_pct"], **{a: b for k in ks for a, b in flat(k, r[k]).items()}} for r in out["by_stop"]])
    write_csv(RES / "other_cases.csv", [{"case": r["case"], "miss_pct": r["miss_pct"], **{a: b for k in ks for a, b in flat(k, r[k]).items()}} for r in out["other_cases"]])
    write_csv(DATA / "by_table.csv", [{"table": i + 1, **{k: v for p in (.05, .1) for k, v in ((f"asked_{round(p * 100)}", int(counts[p][0][i].sum())), (f"hits_{round(p * 100)}", int(counts[p][1][i].sum())), (f"hits_full_{round(p * 100)}", int(full[p][i].sum())))}} for i in range(TABLES)])

    # ---- 図1：何問で止まったか ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, p in zip(axs, ("5", "10")):
        for k, v in out["asked_share"][p].items():
            bar(ax, int(k), v, .75, .9, nd=1, fs=9, color=GREEN, hatch="//" if p == "10" else "", edgecolor="white", label="9割で止めたとき" if k == "6" else None)
        r = out["main"][p]
        ax.set_xticks(range(6, 13)); ax.set_ylim(0, 70); ax.set_xlim(5.4, 12.6); ax.set_xlabel("聞いた質問の数（問）"); ax.set_title(f"答え間違い{p}%：平均{num(r['asked'][0])}問（全部聞くと12問）", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    axs[0].set_ylabel("回の割合（%）"); fig.tight_layout()
    save(fig, "a3512_how_many_asked.png", SRC + "64種・12項目、表400枚×250回。12問の棒は、最後まで聞いた回。細い縦線は95%の幅")

    # ---- 図2：止める線ごとの、質問の数と当たり ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for ax, p in zip(axs, ("5", "10")):
        r = [r for r in out["by_stop"] if r["miss_pct"] == int(p)]; ax.plot([i["asked"][0] for i in r], [i["hit"][0] for i in r], color=GREEN, marker="o", ls="-" if p == "5" else "--", mfc=GREEN if p == "5" else "white", label="見込みで止める")
        ax.scatter([12], out["full"][p][:1], color=BLUE, s=60, zorder=5, label="12項目を全部聞く"); ax.scatter([6], out["branch"][p][:1], color=ORANGE, marker="D", s=60, zorder=4 if p == "10" else 1, label="枝分かれ（6問）")
        for i in r:
            off = {90: (-14, 9), 95: (-14, -17), 99: (-4, 9)} if p == "10" else {}
            ax.annotate(f"{i['stop_pct']}%", (i["asked"][0], i["hit"][0]), textcoords="offset points", xytext=off.get(i["stop_pct"], (4, -14)), fontsize=9)
        ax.set_xlim(5.5, 12.6); ax.set_xticks(range(6, 13)); ax.set_xlabel("聞いた質問の数の平均（問）"); ax.set_title(f"答え間違い{p}%", fontsize=12); ax.set_ylim(50, 100); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    axs[0].set_ylabel("名前が当たる割合（%。軸は50%から）"); fig.tight_layout()
    save(fig, "a3512_stop_line.png", SRC + "表400枚×250回。点のそばの数字は止める見込みの線。縦軸は左右とも50%から始まる")

    # ---- 図3：置き方を変えた例 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); by = {(r["case"], r["miss_pct"]): r for r in out["other_cases"]}
    rows = [("主な場（間違い5%）", out["main"]["5"]), ("番号の順に聞く（5%）", by["番号の順に聞く", 5]), ("5%なのに10%と思う", by["本当は5%を10%と思う", 5]), ("24項目の中から選ぶ（5%）", by["24項目の中から選ぶ", 5]),
            ("主な場（間違い10%）", out["main"]["10"]), ("10%なのに5%と思う", by["本当は10%を5%と思う", 10])]
    for ax, k, ttl in ((axs[0], "fewer", "12問より減った質問（平均、問）"), (axs[1], "move", "12項目を全部聞いたときからの当たりの動き（ポイント）")):
        for i, (n, r) in enumerate(rows):
            v = r[k]; ten = "10%）" in n or n.startswith("10%"); ax.barh(-i, v[0], .6, color=GREEN if n.startswith("主") else "white", edgecolor="white" if n.startswith("主") else GREEN, hatch="//" if ten else "")
            ax.plot(v[1:], [-i, -i], color=INK, lw=1.1); neg = v[0] < 0; ax.text((v[1] - .08) if neg else (v[2] + .08), -i, num(v[0]).replace("-", "−"), ha="right" if neg else "left", va="center", fontsize=9.5)
        ax.axvline(0, color=INK, lw=.9, ls=":" if k == "move" else "-"); ax.set_title(ttl, fontsize=11)
    axs[0].set_yticks([-i for i in range(len(rows))]); axs[0].set_yticklabels([n for n, _ in rows], fontsize=9.5); axs[0].set_xlim(0, 4.6); axs[1].set_xlim(-3.4, 4.3); fig.tight_layout()
    save(fig, "a3512_other_cases.png", SRC + "64種、9割で止める。塗りは主な場、白抜きは置き方を変えた例。細い線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["plain_check"])


if __name__ == "__main__":
    main()
