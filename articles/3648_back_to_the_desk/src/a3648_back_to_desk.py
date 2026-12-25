"""3648 見つけた人が受付に届けることがあるとき、受付を何分ごとに見に戻ると早く手もとに戻るかを数える

共通の場（乱数の種3645）の20,000回に、受付に届く時刻（種3648）を足す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

KINDS = {"base": "主な置き方", "flat": "ありそうな割合の偏りを弱くする", "steep": "ありそうな割合の偏りを強くする", "cluster": "ありそうな部屋が近くに集まる",
         "find50": "1回で見つかる割合を50%にする", "row": "20部屋を1列に並べる", "rooms40": "40部屋（横8・縦5）にする"}
REDO = [364501, 364502, 364503, 364504, 364505]


class Field:
    """場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":      # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.edge = edge_order(RUNS, self.n)

    def rng(self, art, i=0):
        """場面で引く乱数。作り直した場では、場ごとに別の乱数にする"""
        return np.random.default_rng([art, self.redo, i] if self.redo else [art, i])


def m(sec):
    """秒の列 → 分の平均と幅"""
    return mean_band(np.asarray(sec) / 60)


def pct(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(sec):
    x = np.asarray(sec) / 60
    return {"p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def spread(rows, key):
    """作り直し5通りの、いちばん小さい値・大きい値"""
    v = [r[key][0] if isinstance(r[key], (tuple, list)) else r[key] for r in rows]
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


EVERY = [5, 10, 15, 20, 30, 45, 60, 90]
RATES = [.01, .02, .05]
ASK_S = 60            # 受付で1回たずねる時間（秒）


def arrival(f, rate):
    """受付に届く時刻（秒。1分の倍数）。1分ごとに rate の割合で届く"""
    return (np.floor(np.log1p(-f.rng(3648).random(RUNS)) / np.log(1 - rate)).astype(np.int64) + 1) * 60


def desk(f, X, every, order=None):
    """ありそうな順に探しながら、every 分ごとに受付へ戻る。X は届く時刻（秒）。
    返り値：手もとに戻る時刻（秒）、受付で受け取ったか、受付に戻った回数、受付へ歩いてたずねた時間の合計（秒）"""
    seq = f.likely if order is None else order; z = lambda: np.zeros(RUNS, np.int64)
    t, here, last, i, j, out, visits, spent = (z() for _ in range(8)); got = np.zeros(RUNS, bool); live = np.arange(RUNS)
    while len(live):
        L = live; r = seq[L, i[L] % f.n]; t[L] += f.walk[here[L], r] + LOOK_S; here[L] = r; i[L] += 1
        look = (r == f.room[L]) & (t[L] < X[L]); hit = look & (f.v[L, np.minimum(j[L], TRIES - 1)] < f.find); j[L] += look
        out[L[hit]] = t[L[hit]]; L = L[~hit]
        if every is not None:
            go = L[t[L] - last[L] >= every * 60]; cost = f.walk[here[go], 0] + ASK_S; t[go] += cost; spent[go] += cost; here[go] = 0; last[go] = t[go]; visits[go] += 1
            ok = go[X[go] <= t[go]]; out[ok] = t[ok]; got[ok] = True; L = np.setdiff1d(L, ok, assume_unique=True)
        live = L
    return out, got, visits, spent


def one_rate(f, rate, every=EVERY):
    X = arrival(f, rate); T = {}; o = {}
    for e in every:
        t, g, v, s = desk(f, X, e); T[e] = t
        o[e] = {"mean": m(t), "desk_pct": pct(g), "visits": mean_band(v), "desk_minutes": m(s), "wait_after_arrival": m((t - X)[g]), "dist": dist(t)}
    return o, {"15-5": m(T[15] - T[5]), "60-15": m(T[60] - T[15]), "60-5": m(T[60] - T[5]), "15_earlier_than_5_pct": pct(T[15] < T[5]), "5_earlier_than_15_pct": pct(T[5] < T[15]), "10-5": m(T[10] - T[5]), "15-10": m(T[15] - T[10]), "15_same_as_5_pct": pct(T[15] == T[5])}


def by_steps(f, X, every, runs=1000):
    """別の作り：1回ずつ、部屋と受付をたどって足す"""
    xy = grid().tolist(); walk = lambda a, b: (abs(xy[a][0] - xy[b][0]) + abs(xy[a][1] - xy[b][1])) * STEP_S; out = []
    for r in range(runs):
        t = here = last = i = looks = 0
        while True:
            to = int(f.likely[r][i % f.n]); t += walk(here, to) + LOOK_S; here = to; i += 1
            if to == f.room[r] and t < X[r]:
                looks += 1
                if f.v[r, looks - 1] < f.find:
                    break
            if t - last >= every * 60:
                t += walk(here, 0) + ASK_S; here = 0; last = t
                if X[r] <= t:
                    break
        out.append(t)
    return np.array(out)


def main():
    out = start(); f = Field(); out["by_rate"] = {}; out["gaps"] = {}
    for q in RATES:
        out["by_rate"][f"{q:.2f}"], out["gaps"][f"{q:.2f}"] = one_rate(f, q)
    M = out["by_rate"]["0.02"]; none = cycle_time(f.likely, f.room, found_try(f.v), f.walk); far = np.full(RUNS, 10 ** 9)
    out["nobody_brings"] = {"no_visit": m(none)} | {e: m(desk(f, far, e)[0]) for e in (5, 15, 60)}
    out["best_every"] = {q: min(o, key=lambda e: o[e]["mean"][0]) for q, o in out["by_rate"].items()}
    write_csv(DATA / "by_every.csv", [{"bring_pct_per_min": round(float(q) * 100), "every_min": e, "mean": o[e]["mean"][0], "low": o[e]["mean"][1], "high": o[e]["mean"][2], "desk_pct": o[e]["desk_pct"][0], "visits": o[e]["visits"][0],
              "desk_minutes": o[e]["desk_minutes"][0], "wait_after_arrival": o[e]["wait_after_arrival"][0], "median": o[e]["dist"]["median"], "p90": o[e]["dist"]["p90"]} for q, o in out["by_rate"].items() for e in EVERY])
    redo = []
    for s in REDO:
        g = Field(seed=s); r = {}
        for q in RATES:
            o, d = one_rate(g, q, (5, 10, 15, 60)); r |= {f"{q:.2f}_{e}": o[e]["mean"] for e in o} | {f"{q:.2f}_{k}": v for k, v in d.items()}
            r |= {f"{q:.2f}_{e}_{x}": o[e][x] for e in o for x in ("desk_pct", "wait_after_arrival")}
        redo.append(r)
    out["remake"] = {k: spread(redo, k) for k in redo[0]}
    out["places"] = []
    for kd in KINDS:
        g = Field(kd); r = {"place": KINDS[kd]}
        for q in (.02, .01):
            o, d = one_rate(g, q, (5, 10, 15, 60)); t = f"{round(q * 100)}pct_"; r |= {f"{t}{e}": o[e]["mean"][0] for e in o} | {f"{t}15-5": d["15-5"][0], f"{t}15-5_low": d["15-5"][1], f"{t}15-5_high": d["15-5"][2], f"{t}60-15": d["60-15"][0]}
        out["places"].append(r)
    write_csv(RES / "places.csv", out["places"])
    X = arrival(f, .02); out["by_steps_1000_equal"] = {e: bool((by_steps(f, X, e) == desk(f, X, e)[0][:1000]).all()) for e in (5, 15, 60)}
    finish(out, "a3648_main.json")

    SRC = "出典：作成者が置いた架空の20部屋（乱数の種 3645）と受付に届く時刻（乱数の種 3648）。20,000回"
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 4.6), sharey=True)
    for a, q in zip(ax, RATES):
        o = out["by_rate"][f"{q:.2f}"]; y = np.array([o[e]["mean"] for e in EVERY]); a.errorbar(EVERY, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="o-", color=BLUE, capsize=3, label="平均（縦の線は幅）")
        for j, e in enumerate((5, 10, 15, 60)):
            a.plot([e + 1.6] * 5, [r[f"{q:.2f}_{e}"][0] for r in redo], "o", color=GRAY, ms=3, label="作り直し5通り" if j == 0 else None)
        b = out["best_every"][f"{q:.2f}"]; a.annotate(f"いちばん短い\n{b}分ごと", (b, o[b]["mean"][0]), (b + 9, o[b]["mean"][0] - 11), fontsize=9.5, arrowprops={"arrowstyle": "->", "color": INK})
        a.set_title(f"届ける割合が1分に{round(q * 100)}%"); a.set_xticks([5, 15, 30, 45, 60, 90]); a.set_xlabel("受付に戻る間隔（分）"); a.set_ylim(0, 60); a.set_xlim(0, 95)
    ax[0].set_ylabel("手もとに戻るまでの平均（分）"); ax[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.tight_layout(); save(fig, "a3648_by_every.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5)); x = np.arange(len(EVERY))
    for a, key, tt, fmt in ((ax[0], "desk_minutes", "受付へ歩いて、たずねた時間（1回の探しの平均）", "{:.2f}"), (ax[1], "wait_after_arrival", "届いてから受け取るまで（受付で受け取った回の平均）", "{:.1f}")):
        v = [M[e][key][0] for e in EVERY]; a.bar(x, v, .6, color=BLUE, label="届ける割合が1分に2%"); a.set_xticks(x, EVERY); a.set_xlabel("受付に戻る間隔（分）"); a.set_ylabel("分"); a.set_title(tt, fontsize=11.5); a.set_ylim(0, max(v) * 1.2)
        for i, w in enumerate(v):
            a.text(i, w + max(v) * .02, fmt.format(w), ha="center", fontsize=9.5)
    ax[0].legend(frameon=False, fontsize=9, loc="upper right"); ax[1].legend(frameon=False, fontsize=9, loc="upper left"); fig.tight_layout(); save(fig, "a3648_two_costs.png", SRC)

    fig, ax = plt.subplots(figsize=(9.4, 4.8)); P = out["places"]
    for i, r in enumerate(P):
        for t, dy, mk, fc in (("2pct_", -.14, "o", BLUE), ("1pct_", .14, "s", "white")):
            v = r[t + "15-5"]; ax.errorbar(v, i + dy, xerr=[[v - r[t + "15-5_low"]], [r[t + "15-5_high"] - v]], fmt=mk, ms=7, color=BLUE, mfc=fc, ecolor=INK, capsize=3, label=("届ける割合が1分に" + t[0] + "%") if i == 0 else None)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(range(len(P)), [r["place"] for r in P], fontsize=9.5); ax.set_ylim(len(P) - .4, -.6); ax.set_xlabel("15分ごと−5分ごと（分）　←15分ごとが早い　　5分ごとが早い→"); ax.legend(frameon=False, fontsize=9, loc="best"); ax.set_title("1分に1%なら、試したどの置き方でも15分ごとが早い")
    save(fig, "a3648_places.png", SRC)


if __name__ == "__main__":
    main()
