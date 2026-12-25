"""3664 前の人の動きに気づくまでの時間が0.3秒・0.5秒・0.7秒と延びると、列の平均の長さと、いちばん後ろの人の止まる時間は、それぞれ何倍になるのか？（歩く列）

気づくまでの時間だけを変え、先読みは0.5秒のまま。止まり方は3つとも同じ。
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

SRC = "出典：作成者が置いた架空の歩く列（乱数の種 3657。記事3664）"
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


MAIN = [0.3, 0.5, 0.7]; ALL = [0.3, 0.4, 0.5, 0.6, 0.7]


def run(c, n, **k):
    w = c.walk(limits(c.z), c.go, **{"notice": n, **k}); L = w["length"]
    return {"last": last(w), "length": L.mean(0), "longest": L.max(0), "stopped": w["stopped"].mean(0), "min_gap": w["min_gap"], "all39": float(w["stopped"].mean())}


def short(c, R=None):
    R = R or {n: run(c, n) for n in MAIN}; o = {}
    for n in MAIN:
        o[f"last_sec_{n}"] = float(R[n]["last"].mean()); o[f"length_m_{n}"] = float(R[n]["length"].mean()); o[f"min_gap_m_{n}"] = R[n]["min_gap"]
    for n in (0.5, 0.7):
        o[f"last_ratio_{n}"] = o[f"last_sec_{n}"] / o["last_sec_0.3"]; o[f"length_ratio_{n}"] = o[f"length_m_{n}"] / o["length_m_0.3"]
    return o


def main():
    t0 = time.time(); out = {"field_check": check()}; c = Case(); R = {n: run(c, n) for n in ALL}; lead = (~c.go).sum(0) * 0.1
    out["lead_stop_sec"] = float(lead.mean())
    out["by_notice"] = [{"notice_sec": n, "length_m": mean_band(r["length"]), "last_sec": mean_band(r["last"]), "last_10_50_90": [q_inv(r["last"], q) for q in (.1, .5, .9)], "longest_m": mean_band(r["longest"]),
                         "second_sec": r["stopped"][0], "all39_sec": r["all39"], "columns_last_over_lead_pct": float((r["last"] > lead).mean() * 100), "columns_last_zero": int((r["last"] == 0).sum()), "min_gap_m": r["min_gap"]} for n, r in R.items()]
    out["ratio_to_0.3"] = {str(n): {"length": ratio_band(R[n]["length"], R[0.3]["length"]), "last": ratio_band(R[n]["last"], R[0.3]["last"]), "second": R[n]["stopped"][0] / R[0.3]["stopped"][0],
                                    "columns_last_not_more": int((R[n]["last"] <= R[0.3]["last"]).sum()), "columns_length_not_more": int((R[n]["length"] <= R[0.3]["length"]).sum())} for n in (0.4, 0.5, 0.6, 0.7)}
    out["by_place"] = [{"number": i + 2, **{f"notice_{n}": R[n]["stopped"][i] for n in ALL}} for i in range(39)]
    S = {n: (R[0.5] if n == 0.5 else run(c, n, ahead=n)) for n in MAIN}
    out["ahead_same_as_notice"] = {str(n): {"length_m": mean_band(r["length"]), "last_sec": mean_band(r["last"]), "min_gap_m": r["min_gap"]} for n, r in S.items()}
    print("main", round(time.time() - t0, 1), flush=True)
    re = [short(Case(s)) for s in REMAKE]; out["remake"] = low_high(re); out["remake_each"] = re
    print("remake", round(time.time() - t0, 1), flush=True)
    step = {"刻みを0.05秒に": None, "刻みを0.025秒に": None}      # 計算の刻みだけを細かくする（気づくまで5通り）
    for k in step:
        q = Case(place=k); step[k] = {n: run(q, n) for n in ALL}; lead_q = (~q.go).sum(0) * common.DT
        out.setdefault("by_step", {})[k] = [{"notice_sec": n, "length_m": mean_band(r["length"]), "last_sec": mean_band(r["last"]), "second_sec": r["stopped"][0], "last_over_0.3": r["last"].mean() / step[k][0.3]["last"].mean(),
                                             "columns_last_over_lead_pct": float((r["last"] > lead_q).mean() * 100), "min_gap_m": r["min_gap"]} for n, r in step[k].items()]
        print(k, round(time.time() - t0, 1), flush=True)
    pl = [{"place": "主な場", **short(Case(), R)}] + [{"place": k, **short(Case(place=k), step.get(k))} for k in PLACES if not k.startswith("気づくまで")]
    common.DT = 0.1; out["places"] = pl
    print("places", round(time.time() - t0, 1), flush=True)
    json.dump(r4(out), open(RES / "a3664_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "places.csv", pl); write_csv(DATA / "by_place_in_line.csv", out["by_place"])
    write_csv(RES / "by_notice.csv", [{**{k: v for k, v in x.items() if not isinstance(v, (list, tuple))}, **{f"{k}{s}": x[k][i] for k in ("length_m", "last_sec") for i, s in enumerate(("", "_low", "_high"))}} for x in out["by_notice"]])
    write_csv(DATA / "per_column.csv", [{"column": r + 1, "lead_sec": lead[r], **{f"{k}_{n}": R[n][v][r] for n in ALL for k, v in (("last_sec", "last"), ("length_m", "length"))}} for r in range(200)])

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5)); B = out["by_notice"]
    for ax, k, yl, tt, d, top in ((axes[0], "length_m", "列の長さ（30分の平均。m）", "列の長さは、ほとんど動かない", 1.2, 85), (axes[1], "last_sec", "いちばん後ろの人の止まる秒（30分）", "いちばん後ろの人の止まる時間は、大きく増える", 7, 365)):
        for i, x in enumerate(B):
            ax.bar(i, x[k][0], width=0.62, color=BLUE if x["notice_sec"] in MAIN else LIGHT); err(ax, i, x[k]); ax.text(i, x[k][2] + d, f"{r4(x[k][0]):.1f}", ha="center", fontsize=10)
        ax.set_xlim(-0.5, 4.65); ax.set_xticks(range(5)); ax.set_xticklabels([f"{x['notice_sec']}秒" for x in B]); ax.set_xlabel("気づくまでの時間"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.set_ylim(0, top)
    axes[1].plot(np.arange(5) + 0.42, [x["last_sec"][0] for x in out["by_step"]["刻みを0.025秒に"]], "D", ms=7, color=GRAY, mfc="white", mew=1.6, zorder=6, label="計算の刻みを0.025秒にした値"); axes[1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.68))
    axes[1].axhline(out["lead_stop_sec"], color=INK, lw=1.3); axes[1].text(-0.35, out["lead_stop_sec"] + 6, "先頭の案内の人の止まる秒", fontsize=9.5)
    fig.tight_layout(); save(fig, "a3664_length_and_stop.png", SRC + "。200通りの平均。細い線は平均の幅。薄い色は間の値")

    fig, ax = plt.subplots(figsize=(8.8, 4.7)); num = np.arange(2, 41); ax.axhline(out["lead_stop_sec"], color=INK, lw=1.3, label="先頭の案内の人")
    for n, ls, m in ((0.7, "-", "^"), (0.6, ":", None), (0.5, "-", "o"), (0.4, ":", None), (0.3, "-", "s")):
        ax.plot(num, R[n]["stopped"], color=BLUE if n in MAIN else LIGHT, ls=ls, lw=2, marker=m, ms=4, markevery=3); ax.text(40.5, R[n]["stopped"][-1] + {0.4: 5, 0.3: -5}.get(n, 0), f"{n}秒", va="center", fontsize=10)
    ax.set_xlim(1, 43.5); ax.set_ylim(0, 340); ax.set_xlabel("前から何番目の人か"); ax.set_ylabel("止まる秒（30分の合計の平均）"); ax.set_title("前のほうの差は小さく、後ろへ行くほど開く"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3664_by_place_in_line.png", SRC + "。右の数字は気づくまでの時間")

    names = [p["place"] for p in pl] + ["場の作り直し5通り"]; y = np.arange(len(names))[::-1]; fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True); mk = {0.3: "s", 0.5: "o", 0.7: "^"}
    for ax, k, xl in ((axes[0], "length_m", "列の長さ（m）"), (axes[1], "last_sec", "いちばん後ろの人の止まる秒")):
        for n in MAIN:
            for yy, p in zip(y, pl):
                cc = BLUE if p["place"] == "主な場" else (BROWN if p["place"].startswith("先読みなし") else GRAY); ax.plot(p[f"{k}_{n}"], yy, mk[n], color=cc, ms=7.5)
            ax.plot([p[f"{k}_{n}"] for p in re], [0] * 5, mk[n], color=GRAY, ms=5.5)
        ax.set_xlim(*((0, 84) if k == "length_m" else (-9, 415))); ax.set_xlabel(xl); ax.grid(axis="x", color="#e6e6e2", lw=0.7)
    axes[1].axvline(out["lead_stop_sec"], color=INK, lw=1); axes[1].text(out["lead_stop_sec"] + 4, y[0] + 0.55, "先頭の案内の人", fontsize=9)
    for n in MAIN:
        axes[0].plot([], [], mk[n], color=GRAY, ms=7.5, label=f"気づくまで{n}秒")
    axes[0].legend(frameon=False, fontsize=9.5, loc="lower left"); axes[0].set_yticks(y); axes[0].set_yticklabels(names)
    fig.suptitle("止まる時間の増え方は、歩き方の決まりで大きく変わる", y=0.99); fig.tight_layout(); save(fig, "a3664_places.png", SRC + "。青は主な場、茶は先読みなし")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
