"""3663 40人を10人ずつの組に分けて組の間を5mあけると、先頭が20回止まる30分で、いちばん後ろの人の止まる時間は何割減り、列は何m長くなるのか？（歩く列）

組の先頭（11・21・31番目）が、間が0.8mに詰まるまで止まらずゆっくり歩く組と、5mを保って止まる組を、1列と比べる。
乱数は共通の場（場の種3657）だけを使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_field, limits, spreads, lead_plan, no_stop, walk, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, LEAD, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

SRC = "出典：作成者が置いた架空の歩く列（乱数の種 3657。記事3663）"
REMAKE = [365701, 365702, 365703, 365704, 365705]
# 歩き方の決まりを1つだけ変えた確かめ（s は広がり方、w は歩かせ方、dt は刻み）
PLACES = {"先読みなし（0.5秒→0秒）": dict(w=dict(ahead=0.0)), "気づくまで0.3秒": dict(w=dict(notice=0.3)),
          "広がり方の平均1.2秒": dict(s=dict(mean=1.2)), "止まるときの間1.0m": dict(w=dict(stand=1.0)),
          "ゆるめる0.2→0.5秒": dict(w=dict(down=0.5)), "速める0.5→0.8秒": dict(w=dict(up=0.8)),
          "毎秒0.2mより遅いと「止まる」": dict(w=dict(stop_speed=0.2)), "広がり方の人ごとの差なし": dict(s=dict(sd=0.0)),
          "刻みを0.05秒に": dict(dt=0.05), "刻みを0.025秒に": dict(dt=0.025)}


def r4(v):
    """入れ子のまま、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {k: r4(t) for k, t in v.items()}
    if isinstance(v, (list, tuple)):
        return [r4(t) for t in v]
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 4)
    return int(v) if isinstance(v, np.integer) else v


class Case:
    """場の種と、1つだけ変える決まりを決めて歩かせる"""
    def __init__(self, seed=FIELD_SEED, place=None):
        p = PLACES.get(place, {}); self.sk, self.wk = p.get("s", {}), p.get("w", {})
        common.DT = 0.1
        self.z, self.u, self.sec, self.y = draw_field(seed); self.go = lead_plan(self.u, self.sec)
        common.DT = p.get("dt", 0.1); self.fine = int(round(0.1 / common.DT))
        if self.fine > 1:
            self.go = np.repeat(self.go, self.fine, 0)          # 止まる時と秒は変えない

    def walk(self, lim, go, order=None, **k):
        s = spreads(self.y, lim.shape[1] + 1, **self.sk)
        if order is not None:
            s = np.take_along_axis(s, order, 1)
        return walk(lim, s, go, **{**self.wk, **k})


def last(w):
    return w["stopped"][:, -1]


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{r4(x[k]):.4f}" if isinstance(x[k], (float, np.floating)) else str(x[k]) for k in keys) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def low_high(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in rows[0]}


def err(ax, x, b, horizontal=False):
    """幅（平均±1.96×標準誤差）の線"""
    e = [[b[0] - b[1]], [b[2] - b[0]]]
    ax.errorbar(*((b[0], x) if horizontal else (x, b[0])), **({"xerr": e} if horizontal else {"yerr": e}), color=INK, lw=1.1, capsize=3, zorder=5)


WAYS = [("1列（主な場）", {}), ("ゆっくり歩く組", dict(group=10, group_gap=5.0, group_mode="slow")), ("5mを保って止まる組", dict(group=10, group_gap=5.0, group_mode="keep"))]
OTHERS = [("5人ずつ・5m", 5, 5.0), ("20人ずつ・5m", 20, 5.0), ("10人ずつ・3m", 10, 3.0), ("10人ずつ・8m", 10, 8.0)]


def run(c, **k):
    w = c.walk(limits(c.z), c.go, **k)
    return {"stopped": w["stopped"], "last": last(w), "length": w["length"].mean(0), "min_gap": w["min_gap"]}


def compare(a, b):
    return {"last_sec": mean_band(a["last"]), "ratio": ratio_band(a["last"], b["last"]), "length_m": mean_band(a["length"]), "longer_m": mean_band(a["length"] - b["length"]),
            "columns_not_less": int((a["last"] >= b["last"]).sum()), "columns_last_zero": int((a["last"] == 0).sum()),
            "all39_mean_sec": mean_band(a["stopped"].mean(1)), "all39_ratio": ratio_band(a["stopped"].mean(1), b["stopped"].mean(1)), "min_gap_m": a["min_gap"]}


def short(c):
    b, s, k = [run(c, **o) for _, o in WAYS]
    return {"line_sec": float(b["last"].mean()), "slow_sec": float(s["last"].mean()), "ratio": float(s["last"].mean() / b["last"].mean()), "longer_m": float((s["length"] - b["length"]).mean()),
            "keep_ratio": float(k["last"].mean() / b["last"].mean()), "keep_longer_m": float((k["length"] - b["length"]).mean()), "all39_ratio": float(s["stopped"].mean() / b["stopped"].mean())}


def main():
    t0 = time.time(); out = {"field_check": check()}; c = Case(); R = {n: run(c, **o) for n, o in WAYS}; base = R["1列（主な場）"]
    out["lead_stop_sec"] = float((~c.go).sum(0).mean() * 0.1)
    out["main"] = {n: compare(R[n], base) for n in R}
    out["same_stopped_line_and_keep"] = bool(np.allclose(R["5mを保って止まる組"]["stopped"], base["stopped"])); out["slow_spread_sec"] = (5.0 - 0.8) / LEAD
    out["keep_stand_gap_m"] = 5.0 - 0.9 * LEAD
    out["by_place"] = [{"number": i + 2, **{n: R[n]["stopped"][:, i].mean() for n in R}} for i in range(39)]
    out["other_groups"] = {n: compare(run(c, group=g, group_gap=m, group_mode="slow"), base) for n, g, m in OTHERS}
    print("main", round(time.time() - t0, 1), flush=True)
    re = [short(Case(s)) for s in REMAKE]; out["remake"] = low_high(re); out["remake_each"] = re
    print("remake", round(time.time() - t0, 1), flush=True)
    out["by_step"] = {}                                        # 計算の刻みだけを細かくする
    for k in ("主な場", "刻みを0.05秒に", "刻みを0.025秒に"):
        w0, w1, wk, w3 = [run(Case(place=k), **o) for o in ({}, WAYS[1][1], WAYS[2][1], dict(group=10, group_gap=3.0, group_mode="slow"))]
        q = Case(place=k); q.wk = {"ahead": 0.0}; v0, v1 = [run(q, **o) for o in ({}, WAYS[1][1])]
        out["by_step"][k] = {"main": compare(w1, w0), "line_sec": mean_band(w0["last"]), "keep_last_sec": mean_band(wk["last"]), "line_length_m": float(w0["length"].mean()), "gap3": compare(w3, w0),
                             "no_ahead": compare(v1, v0), "no_ahead_line_sec": float(v0["last"].mean()), "by_place_slow": w1["stopped"].mean(0)[[9, 19, 29, 38]].tolist()}
        print(k, round(time.time() - t0, 1), flush=True)
    pl = [{"place": "主な場", **short(Case())}] + [{"place": k, **short(Case(place=k))} for k in PLACES]
    common.DT = 0.1; out["places"] = pl
    print("places", round(time.time() - t0, 1), flush=True)
    json.dump(r4(out), open(RES / "a3663_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "places.csv", pl); write_csv(DATA / "by_place_in_line.csv", out["by_place"])
    write_csv(RES / "groups.csv", [{"way": n, "last_sec": v["last_sec"][0], "ratio": v["ratio"][0], "length_m": v["length_m"][0], "longer_m": v["longer_m"][0], "columns_not_less": v["columns_not_less"]} for n, v in {**out["main"], **out["other_groups"]}.items()])
    write_csv(DATA / "per_column.csv", [{"column": r + 1, **{f"{n}_{k}": R[n][v][r] for n in R for k, v in (("last_sec", "last"), ("length_m", "length"))}} for r in range(200)])

    col = dict(zip(R, (BLUE, ORANGE, PURPLE))); lab = ["1列", "組・間を\nゆっくり使う", "組・5mを\n保って止まる"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    for ax, k, yl, tt, d, f in ((axes[0], "last_sec", "いちばん後ろの人の止まる秒（30分）", "止まる時間", 2, "{:.1f}秒"), (axes[1], "length_m", "列の長さ（30分の平均。m）", "列の長さ", 1.2, "{:.1f}m")):
        for i, n in enumerate(R):
            b = out["main"][n][k]; ax.bar(i, b[0], width=0.6, color=col[n]); err(ax, i, b); ax.text(i, b[2] + d, f.format(r4(b[0])), ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylabel(yl); ax.set_title(tt); ax.set_ylim(0, 102 if k == "last_sec" else 89)
    fine = out["by_step"]["刻みを0.025秒に"]; axes[0].plot([0.4, 1.4, 2.4], [fine["line_sec"][0], fine["main"]["last_sec"][0], fine["keep_last_sec"][0]], "D", ms=7, color=GRAY, mfc="white", mew=1.6, zorder=6, label="計算の刻みを\n0.025秒にした値"); axes[0].legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.475, 0.55), handletextpad=0.2); axes[0].set_xlim(-0.45, 2.6)
    fig.suptitle("間を5mに保って止まるなら、組に分けても止まる時間は減らない", y=1.0); fig.tight_layout(); save(fig, "a3663_stop_and_length.png", SRC + "。先を読んで歩くと置いた列。200通りの平均。細い線は平均の幅")

    fig, ax = plt.subplots(figsize=(8.8, 4.7)); num = np.arange(2, 41)
    ax.axhline(out["lead_stop_sec"], color=INK, lw=1.3, label="先頭の案内の人"); ax.plot(num, [p["1列（主な場）"] for p in out["by_place"]], color=BLUE, lw=4.5, alpha=0.55, label="1列")
    ax.plot(num, [p["5mを保って止まる組"] for p in out["by_place"]], color=PURPLE, lw=1.5, ls="--", label="組・5mを保って止まる（1列と重なる）"); ax.plot(num, [p["ゆっくり歩く組"] for p in out["by_place"]], color=ORANGE, lw=2.2, marker="o", ms=3.5, label="組・間をゆっくり使う")
    for g in (11, 21, 31):
        ax.axvline(g, color=GRAY, lw=0.8, ls=":", zorder=0); ax.text(g + 0.3, 258, f"{g}番目＝組の先頭", fontsize=8.5, color="#55544f", va="bottom")
    ax.set_xlim(1, 41); ax.set_ylim(0, 275); ax.set_xlabel("前から何番目の人か"); ax.set_ylabel("止まる秒（30分の合計の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    ax.set_title("ゆっくり使う組では、組の先頭ごとに段で減る。1つ目の組は1列と同じ"); save(fig, "a3663_by_place_in_line.png", SRC)

    names = [p["place"] for p in pl] + ["場の作り直し5通り"] + [o[0] for o in OTHERS]; y = np.arange(len(names))[::-1]
    v = [p["ratio"] for p in pl]; w = [p["longer_m"] for p in pl]; n1 = len(pl)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.0), sharey=True)
    for ax, val, key, xl in ((axes[0], v, "ratio", "いちばん後ろの人の止まる秒（1列の何倍か）"), (axes[1], w, "longer_m", "列の長さの増え（m）")):
        for yy, a, n in zip(y, val, names):
            ax.plot(a, yy, "o", ms=8, color=ORANGE if n == "主な場" else (BROWN if n.startswith("先読みなし") else GRAY))
        ax.plot([p[key] for p in re], [y[n1]] * 5, "o", ms=6, color=GRAY); ax.axvline(val[0], color=ORANGE, lw=0.9, zorder=0)
        for i, (n, _, _) in enumerate(OTHERS):
            ax.plot(out["other_groups"][n][key][0], y[n1 + 1 + i], "D", ms=7, color=GRAY, mfc="white", mew=1.6)
        ax.axhline(y[n1] - 0.5, color="#d5d4cf", lw=0.8); ax.set_xlabel(xl); ax.grid(axis="x", color="#e6e6e2", lw=0.7)
    axes[0].axvline(1, color=INK, lw=1, ls=":"); axes[0].text(0.985, y[-1] - 0.1, "1列と同じ", fontsize=8.5, ha="right"); axes[0].set_xlim(-0.02, 1.05); axes[1].set_xlim(0, 21); axes[0].set_yticks(y); axes[0].set_yticklabels(names)
    fig.suptitle("間をゆっくり使う組：減り方は、先読み・組の人数・間の広さで大きく変わる", y=0.99); fig.tight_layout(); save(fig, "a3663_places.png", SRC + "。橙は主な場、茶は先読みなし、白抜きは組の作りを変えた値")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
