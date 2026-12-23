"""3511 12項目が3つずつ似た動きをする特徴だと、当たる割合は何ポイント低いのか（図鑑の引き方）

関わりのない表（全部の項目が半々ででたらめ）と、3項目ずつ似た動きをする表（組の元の印を半々で決め、項目ごとに1割で逆にする）を同じ種の乱数で作り、
12項目を照らす引き方の当たりを比べる。この場面だけ、始めの6項目で64種を分ける作りを使わない。この場面で足す乱数はない
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, answers, gaps, nearest, band, share_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, TABLES, ASKS, ITEMS, DATA, RES, BLUE, BROWN, INK)


NO = 3511
SRC = "出典：作成者が置いた架空のデータ（記事3511）。"
TWISTS = (.05, .1, .2, .3, .4, .5)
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


def hit(f, a, items=ITEMS):
    return nearest(gaps(f["table"], a, items), f["pick"]) == f["who"]


def neighbour(f, items=ITEMS):
    """種ごとの、いちばん近いほかの種との違いの数［表×種］"""
    return np.sort(gaps(f["table"], f["table"], items), -1)[..., 1].astype(int)


def threes(f):
    """間違いも3項目ずつまとまって起きるときの乱数：組の1つめの項目の乱数を3項目に使う"""
    u = f["miss"].copy(); u[..., :12] = np.repeat(u[..., :12:3], 3, -1); return u


def by_neighbour(f, h):
    """引いた種の、いちばん近いほかの種との違いの数（1・2・3・4以上）で分けた、回の割合と当たり"""
    q = np.minimum(np.take_along_axis(neighbour(f), f["who"], 1), 4)
    return [{"gap": k, "share": band(q == k), "hit": [min(v, 100.) for v in share_band(h, q == k)]} for k in (1, 2, 3, 4)]


def compare(seed, rate, twist=.1, items=ITEMS, free=None, **kw):
    f0 = free or make_field(seed, plan="free", **kw); f1 = make_field(seed, plan="linked", twist=twist, **kw)
    x, y = hit(f0, answers(f0, rate), items), hit(f1, answers(f1, rate), items)
    return f0, f1, x, y, {"free": band(x), "linked": band(y), "low": diff(x, y), "near1_free": band(neighbour(f0) == 1), "near1_linked": band(neighbour(f1) == 1)}


def plain_check(f, h, rate=.05, tables=4):
    """別の作り：1種ずつ違いを数える。はじめの4枚×250回で、当たり外れが同じ回の数"""
    a = answers(f, rate); same = 0
    for i in range(tables):
        t = f["table"][i, :, :ITEMS].tolist()
        for j in range(ASKS):
            d = [sum(p != q for p, q in zip(a[i, j].tolist(), c)) for c in t]; top = [c for c in range(len(d)) if d[c] == min(d)]
            same += (top[min(int(f["pick"][i, j] * len(top)), len(top) - 1)] == f["who"][i, j]) == h[i, j]
    return {"checked": tables * ASKS, "same": int(same)}


def agree(f):
    """同じ組の2項目が同じ印になる種の割合と、ちがう組の2項目が同じ印になる種の割合（%）"""
    t = f["table"][..., :12]; return {"same_group": band(t[..., 0:12:3] == t[..., 1:12:3]), "other_group": band(t[..., 0:9:3] == t[..., 3:12:3])}


def main():
    out = {"field_check": check_field(), "main": {}, "by_neighbour": {}}; per = {}
    free = make_field(FIELD_SEED, plan="free"); out["by_twist"] = []
    for p in (.05, .1):
        key = str(round(p * 100))
        for tw in TWISTS:
            f0, f1, x, y, r = compare(FIELD_SEED, p, tw, free=free); out["by_twist"].append({"miss_pct": round(p * 100), "twist_pct": round(tw * 100), **r})
            if tw == .1:
                out["main"][key] = r; per[p] = (x, y); a, b = by_neighbour(f0, x), by_neighbour(f1, y)
                # 似た動きの表の当たりを、いちばん近い種との違いの数の割合だけ、関わりのない表にそろえたとき
                even = sum(i["share"][0] * j["hit"][0] for i, j in zip(a, b)) / 100
                out["by_neighbour"][key] = {"free": a, "linked": b, "linked_with_free_share": even, "low_left": r["free"][0] - even}
                if p == .05:
                    out["plain_check"] = {"free": plain_check(f0, x), "linked": plain_check(f1, y)}; out["agree"] = {"free": agree(f0), "linked": agree(f1)}
    out["free_items"] = {str(round(p * 100)): {k: band(hit(free, answers(free, p), k)) for k in (8, 9, 10, 11, 12)} for p in (.05, .1)}
    linked = make_field(FIELD_SEED, plan="linked"); tree = make_field()
    out["tree_table"] = {str(round(p * 100)): band(hit(tree, answers(tree, p))) for p in (.05, .1)}; del tree
    out["other_cases"] = []
    for p in (.05, .1):
        for name, items, u in (("24項目を照らす", 24, False), ("間違いも3項目ずつまとまる", 12, True)):
            x, y = (hit(f, answers(f, p, u=threes(f) if u else None), items) for f in (free, linked))
            out["other_cases"].append({"case": name, "miss_pct": round(p * 100), "free": band(x), "linked": band(y), "low": diff(x, y)})
        r = compare(FIELD_SEED, p, twins=True)[4]; out["other_cases"].append({"case": "12項目が全部同じ種を許す", "miss_pct": round(p * 100), **{k: r[k] for k in ("free", "linked", "low")}})
    out["remake"] = []
    for sd in REMAKE:
        r = {"seed": sd}; f0 = make_field(sd, plan="free")
        for p in (.05, .1):
            v = compare(sd, p, free=f0)[4]; r[str(round(p * 100))] = {k: i[0] for k, i in v.items()}
        out["remake"].append(r)
    out["remake_range"] = {p: {k: low_high(out["remake"], p, k) for k in ("free", "linked", "low", "near1_free", "near1_linked")} for p in ("5", "10")}
    out = r4(out); (RES / "a3511_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ks = ("free", "linked", "low")
    write_csv(RES / "by_twist.csv", [{"miss_pct": r["miss_pct"], "twist_pct": r["twist_pct"], **{a: b for k in (*ks, "near1_linked") for a, b in flat(k, r[k]).items()}} for r in out["by_twist"]])
    write_csv(RES / "other_cases.csv", [{"case": r["case"], "miss_pct": r["miss_pct"], **{a: b for k in ks for a, b in flat(k, r[k]).items()}} for r in out["other_cases"]])
    write_csv(DATA / "by_table.csv", [{"table": i + 1, **{f"hits_{n}_{round(p * 100)}": int(per[p][j][i].sum()) for p in (.05, .1) for j, n in enumerate(("free", "linked"))}} for i in range(TABLES)])

    # ---- 図1：2つの表の当たり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for i, p in enumerate(("5", "10")):
        m = out["main"][p]; h = "//" if p == "10" else ""
        bar(ax, i - .21, m["free"], color=BLUE, hatch=h, edgecolor="white", label="互いに関わりのない12項目" if i == 0 else None)
        bar(ax, i + .21, m["linked"], color=BROWN, hatch=h, edgecolor="white", label="3つずつ似た動きの12項目" if i == 0 else None)
        ax.text(i, 105, f"{num(m['low'][0])}ポイント低い", ha="center", fontsize=10.5)
    ax.set_xticks((0, 1)); ax.set_xticklabels(["答え間違い5%", "答え間違い10%"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 126); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("名前が当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2); ax.set_title("この場：3つずつ似た動きをする表の当たり")
    save(fig, "a3511_two_tables.png", SRC + "64種・12項目を全部照らす。表400枚×250回。細い縦線は95%の幅")

    # ---- 図2：いちばん近いほかの種との違い ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True); m = out["by_neighbour"]["5"]; names = ["1", "2", "3", "4以上"]
    for ax, k, ttl in ((axs[0], "share", "引いた種の内わけ"), (axs[1], "hit", "その種を引いた回の当たり")):
        for i in range(4):
            for dx, n, c, lab in ((-.21, "free", BLUE, "関わりのない表"), (.21, "linked", BROWN, "似た動きの表")):
                if m[n][i]["share"][0]:
                    bar(ax, i + dx, m[n][i][k], color=c, nd=1, fs=9, label=lab if i == 0 else None)
                else:
                    ax.text(i + dx, 1.5, "なし", ha="center", fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_xlabel("いちばん近いほかの種と違う項目の数"); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_title(ttl, fontsize=12)
    axs[0].set_ylabel("割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2); fig.tight_layout()
    save(fig, "a3511_nearest_kind.png", SRC + "答え間違い5%。64種・12項目、表400枚×250回。細い縦線は95%の幅")

    # ---- 図3：似かたと、差が縮む・大きくなる例 ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]}); ax = axs[0]
    for p, ls, face in ((5, "-", BROWN), (10, "--", "white")):
        r = [r for r in out["by_twist"] if r["miss_pct"] == p]; x = [i["twist_pct"] for i in r]; ax.plot(x, [i["low"][0] for i in r], color=BROWN, ls=ls, marker="o", mfc=face, label=f"答え間違い{p}%")
        for i in r:
            ax.plot([i["twist_pct"]] * 2, i["low"][1:], color=INK, lw=1)
            if p == 5:
                ax.text(i["twist_pct"] + .4, i["low"][0] - (.45 if i["twist_pct"] < 35 else .68), num(i["low"][0]).replace("-", "−"), ha="right" if i["twist_pct"] < 25 else "center", va="top", fontsize=9)
    ax.axhline(0, color=INK, lw=.9, ls=":"); ax.set_xlim(0, 53); ax.set_ylim(-1.5, 12); ax.set_xticks((5, 10, 20, 30, 40, 50)); ax.set_xlabel("組の元の印と逆にする割合（%。50%は関わりなしと同じ）"); ax.set_ylabel("関わりのない表より低い分（ポイント）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("似かたが弱いほど差は縮む", fontsize=12); ax = axs[1]
    rows = [("主な場", out["main"]["5"]["low"])] + [(r["case"], r["low"]) for r in out["other_cases"] if r["miss_pct"] == 5]
    lab = {"24項目を照らす": "24項目を\n照らす", "間違いも3項目ずつまとまる": "間違いも3項目\nずつまとまる", "12項目が全部同じ種を許す": "全部同じ種を\n許す"}
    for i, (n, v) in enumerate(rows):
        bar(ax, i, v, .55, .25, color=BROWN)
    ax.set_xticks(range(4)); ax.set_xticklabels([lab.get(n, n) for n, _ in rows], fontsize=9.5); ax.set_ylim(0, 18.5); ax.set_ylabel("関わりのない表より低い分（ポイント）"); ax.set_title("置き方を変えた例（答え間違い5%）", fontsize=12); fig.tight_layout()
    save(fig, "a3511_when_gap_changes.png", SRC + "64種、表400枚×250回。左の図の数字は間違い5%の値。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["plain_check"])


if __name__ == "__main__":
    main()
