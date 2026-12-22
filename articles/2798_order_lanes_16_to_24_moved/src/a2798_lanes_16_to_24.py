"""2798 途中で列を16から24に増やすと、印を列の数で割った余りで分ける決まりでは何割の相手が別の列に移り、順番を守るために止める件は何件なのか？（順番を守る処理）

企画167の共通の場（場の種2793）。切りかえの時刻を1分〜59分の1秒おき（3,481通り）に動かし、その時の列のたまりと止める件を並べる。
止め方は (ア) 相手ごとに止める、(イ) 全部止める の2つ。確かめの場の作り直しは 279801〜279805。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lane_of, fifo_lanes, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2798
SRC = "出典：作成者が置いた架空のデータ（記事2798）。場の乱数の種 2793"
GRID = np.arange(60, 3541) * 1000.0                     # 1分〜59分の1秒おき
BINS = [(0, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, np.inf)]


def R(x, nd=4):
    return round_half_up(x, nd)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def formula_moved(L1, L2):
    n = int(np.lcm(L1, L2)); r = np.arange(n)
    return R(100 * np.mean(r % L1 != r % L2))


class Base:
    """16列のまま1時間流した結果。ある時刻より前に来た件の終わりは、その後に来る件に関係しないので、
    どの時刻で切りかえても、もとの列に残る件はこの結果から読める"""
    def __init__(self, F, L1=16):
        self.F, self.L1 = F, L1
        self.t, self.key = F["t"], F["key"]
        self.rate_of = dict(zip(F["ids"].tolist(), (F["p"] * F["rate"] / 1000.0).tolist()))   # 相手ごとの、1ms に来る件の見込み
        w = fifo_lanes(F["t"], F["S"], lane_of(F["key"], L1))
        self.end, self.wait = w["end"], w["wait"]
        self.look = float((self.end - self.t).max()) + 1.0   # いちばん長い「来てから終わるまで」

    def at(self, T, L2s=(24,)):
        """時刻 T に切りかえたときの、列のたまりと止める件"""
        t = self.t
        b = np.searchsorted(t, T, side="left"); a = np.searchsorted(t, T - self.look, side="left")
        left = np.arange(a, b)[self.end[a:b] > T]            # まだ済んでいない件
        d = {"t_ms": R(T), "backlog_items": int(len(left))}
        G = float(self.end[left].max()) if len(left) else T
        d["drain_ms"] = R(G - T)
        c = np.searchsorted(t, G, side="left")
        d["held_all"] = int(c - b); d["held_all_mean_ms"] = R((G - t[b:c]).mean()) if c > b else 0.0
        last = {}
        for k, e in zip(self.key[left].tolist(), self.end[left].tolist()):
            last[k] = max(e, last.get(k, 0.0))
        kn = self.key[b:c]; rel = np.array([last.get(k, 0.0) for k in kn.tolist()]); late = rel > t[b:c]
        d["same_key_after"] = int(late.sum())                 # もとの列に自分の件が残っている間に来た件（移るかどうかによらない）
        for L2 in L2s:
            h = late & (lane_of(kn, self.L1) != lane_of(kn, L2))
            d[f"held_key_{L2}"] = int(h.sum())
            d[f"held_key_{L2}_mean_ms"] = R((rel - t[b:c])[h].mean()) if h.any() else 0.0
            mk = [k for k in last if k % self.L1 != k % L2]    # もとの列に件が残っていて、列が変わる相手
            d[f"moving_keys_left_{L2}"] = len(mk)
            d[f"expected_key_{L2}"] = R(sum(self.rate_of[k] * (last[k] - T) for k in mk))   # その相手の件が残りの時間に来る見込み
        return d


def switch_full(F, T, L1, L2):
    """上の数え方の確かめ：切りかえ前と後を別々に流し、列に入れる時刻を件ごとに決める作り"""
    t, S, key = F["t"], F["S"], F["key"]
    b = t < T; a = ~b
    eb = fifo_lanes(t[b], S[b], lane_of(key[b], L1))["end"]
    order = np.argsort(eb, kind="stable"); last = np.zeros(1_000_000); last[key[b][order]] = eb[order]
    ka, ta = key[a], t[a]
    mv = lane_of(ka, L1) != lane_of(ka, L2)
    ready = np.where(mv, np.maximum(ta, last[ka]), ta)
    lb = lane_of(key[b], L1)
    free0 = {j: float(eb[lb == j].max()) for j in range(L1) if (lb == j).any()}
    hold = fifo_lanes(ta, S[a], lane_of(ka, L2), ready=ready, free0=free0)
    free = fifo_lanes(ta, S[a], lane_of(ka, L2), free0=free0)
    rel = last[ka]
    return {"held_key": int((ready > ta).sum()), "held_all": int((ta < max(free0.values())).sum()),
            "overtake_if_not_held": int((mv & (free["end"] < rel)).sum()),
            "overtake_when_held": int((mv & (hold["end"] < rel)).sum())}


def dist(v):
    v = np.asarray(v)
    return {"mean": R(v.mean()), "p10": R(q_inv(v, 0.1)), "p50": R(q_inv(v, 0.5)), "p90": R(q_inv(v, 0.9)), "p99": R(q_inv(v, 0.99)),
            "max": R(v.max()), "zero_pct": R(100 * np.mean(v == 0))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); ids, p = F["ids"], F["p"]
    L2s = (24, 32, 17)
    moved = []
    for L2 in L2s:
        m = lane_of(ids, 16) != lane_of(ids, L2)
        moved.append({"lanes_after": L2, "moved_keys": int(m.sum()), "moved_keys_pct": R(100 * m.mean()), "formula_pct": formula_moved(16, L2),
                      "moved_items_pct": R(100 * np.mean(m[F["rank"]])),
                      "moved_items_expected_pct": R(100 * p[m].sum()), "top_key_moves": bool(m[0])})
    B = Base(F)
    tw = float(B.t[np.argmax(B.wait)])
    times = [("30分", 1_800_000.0)] + [(f"{6 * k}分", 360_000.0 * k) for k in range(1, 10)] + [("いちばん待ちの長い件が来た時刻", tw)]
    named = []
    for nm, T in times:
        d = {"when": nm, **B.at(T, L2s)}
        f = switch_full(F, T, 16, 24)
        assert f["held_key"] == d["held_key_24"] and f["held_all"] == d["held_all"]
        d["overtake_if_not_held"] = f["overtake_if_not_held"]; d["overtake_when_held"] = f["overtake_when_held"]
        named.append(d)
    nine = named[1:10]
    out["main"] = {"moved": moved, "at_30min": named[0], "nine_times": {
        "held_key_24": [d["held_key_24"] for d in nine], "held_all": [d["held_all"] for d in nine], "held_all_mean": R(np.mean([d["held_all"] for d in nine])),
        "drain_ms": [d["drain_ms"] for d in nine], "backlog_items": [d["backlog_items"] for d in nine]}, "at_worst": named[10],
        "worst_wait_ms": R(B.wait.max())}
    print("named", round(time.time() - t0, 1))

    rows = [B.at(T, L2s) for T in GRID]
    A = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    dr, bl, ha, hk = A["drain_ms"], A["backlog_items"], A["held_all"], A["held_key_24"]
    out["grid"] = {"n_times": len(GRID), "drain_ms": dist(dr), "backlog_items": dist(bl), "held_all": dist(ha),
                   **{f"held_key_{L}": dist(A[f"held_key_{L}"]) for L in L2s},
                   "corr_drain_vs_held_all": R(np.corrcoef(dr, ha)[0, 1]), "corr_backlog_vs_held_all": R(np.corrcoef(bl, ha)[0, 1]),
                   "corr_drain_vs_held_key": R(np.corrcoef(dr, hk)[0, 1]), "corr_backlog_vs_held_key": R(np.corrcoef(bl, hk)[0, 1]),
                   **{f"key_rule_{L}": {"held_mean": R(A[f"held_key_{L}"].mean()), "expected_mean": R(A[f"expected_key_{L}"].mean()),
                                        "corr": R(np.corrcoef(A[f"expected_key_{L}"], A[f"held_key_{L}"])[0, 1]),
                                        "times_with_moving_keys_left_pct": R(100 * np.mean(A[f"moving_keys_left_{L}"] > 0))} for L in L2s},
                   "held_all_per_drain_ms": R(ha.sum() / dr.sum()), "formula_items_per_ms": 0.6,
                   "max_time_ms": rows[int(np.argmax(ha))]["t_ms"], "max_held_key_time_ms": rows[int(np.argmax(hk))]["t_ms"]}
    tab = []
    for lo, hi in BINS:
        m = (dr >= lo) & (dr < hi)
        tab.append({"drain_ms_from": lo, "drain_ms_to": "" if np.isinf(hi) else hi, "times": int(m.sum()), "times_pct": R(100 * m.mean()),
                    "backlog_items_mean": R(bl[m].mean()), "held_all_mean": R(ha[m].mean()), "held_all_min": int(ha[m].min()), "held_all_max": int(ha[m].max()),
                    "held_key_mean": R(hk[m].mean()), "held_key_max": int(hk[m].max()), "held_key_zero_pct": R(100 * np.mean(hk[m] == 0))})
    out["by_drain"] = tab
    print("grid", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す・1秒の件数 ----
    rob = [{"variant": "主な置き方", "moved_keys_pct": moved[0]["moved_keys_pct"], "top_key_moves": moved[0]["top_key_moves"],
            "drain_p50": R(q_inv(dr, .5)), "drain_p90": R(q_inv(dr, .9)), "held_all_p50": int(q_inv(ha, .5)), "held_all_p90": int(q_inv(ha, .9)), "held_all_max": int(ha.max()),
            "held_key_mean": R(hk.mean()), "held_key_zero_pct": R(100 * np.mean(hk == 0)), "held_key_max": int(hk.max()), "corr_drain_vs_held_all": R(np.corrcoef(dr, ha)[0, 1])}]
    del B, F
    for nm, kw in [("1秒400件", dict(rate=400)), ("1秒700件", dict(rate=700))] + [(f"場を作り直す {k}", dict(seed=NO * 100 + k)) for k in range(1, 6)]:
        G = make_field(**kw); BG = Base(G); rr = [BG.at(T) for T in GRID]
        d, h, k_ = (np.array([r[c] for r in rr], float) for c in ("drain_ms", "held_all", "held_key_24"))
        m = lane_of(G["ids"], 16) != lane_of(G["ids"], 24)
        rob.append({"variant": nm, "moved_keys_pct": R(100 * m.mean()), "top_key_moves": bool(m[0]), "drain_p50": R(q_inv(d, .5)), "drain_p90": R(q_inv(d, .9)),
                    "held_all_p50": int(q_inv(h, .5)), "held_all_p90": int(q_inv(h, .9)), "held_all_max": int(h.max()), "held_key_mean": R(k_.mean()),
                    "held_key_zero_pct": R(100 * np.mean(k_ == 0)), "held_key_max": int(k_.max()), "corr_drain_vs_held_all": R(np.corrcoef(d, h)[0, 1])})
        del G, BG
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "named_times.csv", named); wcsv(RES / "by_drain.csv", tab); wcsv(RES / "robust.csv", rob); wcsv(RES / "moved.csv", moved)
    wcsv(DATA / "switch_times.csv", rows)

    # ---- 図2：移る相手の割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3)); x = np.arange(3); o = [moved[2], moved[0], moved[1]]
    ax.bar(x - 0.2, [m["moved_keys_pct"] for m in o], 0.38, color=BLUE, label="相手の割合")
    ax.bar(x + 0.2, [m["moved_items_pct"] for m in o], 0.38, color=LIGHT, label="件数の割合")
    ax.plot(x - 0.2, [m["formula_pct"] for m in o], "D", color=INK, ms=6, label="式（印がでたらめなとき）")
    for i, m in enumerate(o):
        ax.text(i - 0.2, m["moved_keys_pct"] + 5, f"{m['moved_keys_pct']:.1f}%", ha="center", fontsize=9)
        ax.text(i + 0.2, m["moved_items_pct"] + 1.5, f"{m['moved_items_pct']:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["16→17列", "16→24列", "16→32列"]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("別の列に移る割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax.set_title("別の列に移る相手と件数の割合")
    save(fig, f"a{NO}_moved.png", SRC)

    # ---- 図1：列のたまりと止める件 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6)); W = named[10]; ax = axes[0]
    ax.plot(dr, ha, "o", ms=3, color=BLUE, alpha=0.35, mew=0, label="1秒おきの3,481の時刻")
    ax.plot([d["drain_ms"] for d in nine], [d["held_all"] for d in nine], "o", ms=6, color=ORANGE, label="6分おきの9つの時刻")
    ax.plot(W["drain_ms"], W["held_all"], "D", ms=7, color=INK, label="いちばん待ちの長い件が来た時刻")
    xx = np.array([0, W["drain_ms"]]); ax.plot(xx, 0.6 * xx, "-", color=GRAY, lw=1.2, label="1msあたり0.6件の線")
    ax.set_xlabel("もとの列が全部済むまでの時間（ms）"); ax.set_ylabel("止める件（件）"); ax.set_title("全部止める")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_xlim(0, 400); ax.set_ylim(0, 260)
    ax = axes[1]
    for L, c, nm in ((17, LIGHT, "16→17列（いちばん多い相手が移る）"), (24, ORANGE, "16→24列（いちばん多い相手は移らない）")):
        ax.plot(A[f"expected_key_{L}"], A[f"held_key_{L}"], "o", ms=4, color=c, alpha=0.7, mew=0, label=nm)
    xm = float(A["expected_key_17"].max()); ax.plot([0, xm], [0, xm], "-", color=GRAY, lw=1.2, label="見込みと同じ線")
    ax.set_xlabel("移る相手の残りの件から見込む数（件）"); ax.set_ylabel("止める件（件）"); ax.set_title("相手ごとに止める（1秒おきの時刻）")
    ax.set_xlim(-0.5, None); ax.set_ylim(-0.5, float(A["held_key_17"].max()) * 1.3); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_backlog_vs_held.png", SRC)

    # ---- 図3：列のたまりの大きさごとの、止める件の平均と幅（全部止める） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); x = np.arange(len(tab))
    mean, lo, hi = (np.array([r[k] for r in tab], float) for k in ("held_all_mean", "held_all_min", "held_all_max"))
    ax.bar(x, mean, color=BLUE, width=0.6, label="平均"); ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=INK, capsize=5, lw=1.2, label="いちばん少ない〜多い")
    for i, r in enumerate(tab):
        ax.text(i, hi[i] + 4, f"平均{R(r['held_all_mean'], 1):.1f}件\n{r['held_all_min']}〜{r['held_all_max']}件", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([(f"{r['drain_ms_from']}〜{r['drain_ms_to']}ms" if r["drain_ms_to"] != "" else f"{r['drain_ms_from']}ms以上") + f"\n（{r['times']:,}時刻）" for r in tab], fontsize=9)
    ax.set_xlabel("切りかえた時の、もとの列が全部済むまでの時間"); ax.set_ylabel("全部止めるときの止める件（件）"); ax.set_ylim(0, 215)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("列のたまりが大きい時に切りかえるほど、止める件が多い")
    save(fig, f"a{NO}_by_drain.png", SRC)
    print("sec", round(time.time() - t0, 1)); print(json.dumps(out["main"], ensure_ascii=False)); print(json.dumps(out["grid"], ensure_ascii=False)); print(*tab, sep="\n"); print(*rob, sep="\n"); print(*named, sep="\n")


if __name__ == "__main__":
    main()
