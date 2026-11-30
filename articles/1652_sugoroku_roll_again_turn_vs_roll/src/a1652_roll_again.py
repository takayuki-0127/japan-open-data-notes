"""A1652 「もう1回振る」マスを置くと、1番あたりの進みと1回振るあたりの進みはそれぞれどれだけ変わり、手数を番で数えるか振った回数で数えるかで、効き目の見え方はどう違うのか。
企画71の共通の場（60マスの基本の盤・サイコロ1つ・ちょうど上がる決まり・手数は番、振った回数は別に数える）と、場面12の「もう1回振る」マス（5・17・25・40・48）。
盤は決まった値なので場を作る乱数は使わない（種1641は使う所がない）。くり返しの乱数は seed 1652"""
import numpy as np

BACK = {13: 10, 27: 24, 38: 35, 46: 43, 55: 52}
REST = {19, 33, 51}
SHORT = {8: 21, 30: 42}


def make_board(N=60, back=None, rest=None, short=None, again=None, rule="exact", faces=None):
    back = dict(BACK if back is None else back)
    short = dict(SHORT if short is None else short)
    jump = dict(back); jump.update(short)
    return {"N": N, "jump": jump, "back": back, "short": short,
            "rest": set(REST if rest is None else rest), "again": set(again or ()),
            "rule": rule, "faces": faces if faces is not None else {d: 1 / 6 for d in range(1, 7)}}


def turn_paths(b, p):
    out = []

    def rec(pos, prob, rolls, landed, moved):
        for d, q in b["faces"].items():
            t = pos + d; pr = prob * q
            if t > b["N"] and b["rule"] == "exact":
                out.append((pr, pos, False, rolls + 1, 1, landed, moved)); continue
            if t >= b["N"]:
                out.append((pr, b["N"], False, rolls + 1, 0, landed, moved)); continue
            if t in b["jump"]:
                out.append((pr, b["jump"][t], False, rolls + 1, 0, landed + (t,), moved + (b["jump"][t],)))
            elif t in b["rest"]:
                out.append((pr, t, True, rolls + 1, 0, landed + (t,), moved))
            elif t in b["again"]:
                rec(t, pr, rolls + 1, landed + (t,), moved)
            else:
                out.append((pr, t, False, rolls + 1, 0, landed + (t,), moved))
    rec(p, 1.0, 0, (), ())
    return out


def chain(b):
    """状態＝(マス, 次の番が休みか)。index = pos*2+flag、上がり＝2N"""
    N = b["N"]; S = 2 * N + 1
    P = np.zeros((S, S)); rolls = np.zeros(S); over = np.zeros(S)
    for p in range(N):
        P[2 * p + 1, 2 * p] = 1.0
        for pr, e, fl, r, o, _, _ in turn_paths(b, p):
            j = S - 1 if e == N else 2 * e + int(fl)
            P[2 * p, j] += pr; rolls[2 * p] += pr * r; over[2 * p] += pr * o
    P[S - 1, S - 1] = 1.0
    return P, rolls, over


def exact_turns(b, tol=1e-12, maxt=100000):
    P, rolls, over = chain(b)
    S = P.shape[0]
    x = np.zeros(S); x[0] = 1.0
    pmf = []; e_rolls = 0.0; e_over = 0.0; e_rest = 0.0
    t = 0
    while x[:-1].sum() >= tol and t < maxt:
        live = x.copy(); live[-1] = 0
        e_rolls += live @ rolls; e_over += live @ over; e_rest += live[1::2][:b["N"]].sum()
        nx = live @ P
        pmf.append(nx[-1]); nx[-1] += x[-1]; x = nx; t += 1
    pmf = np.array(pmf)
    k = np.arange(1, len(pmf) + 1)
    return {"pmf": pmf, "mean": float((k * pmf).sum()), "rolls": e_rolls, "over": e_over, "rest": e_rest,
            "left": float(x[:-1].sum()), "turns_run": t}


def q_from_pmf(pmf, p):
    c = np.cumsum(pmf)
    return int(np.argmax(c >= p - 1e-15) + 1)


def q_from_sample(a, p):
    a = np.sort(np.asarray(a)); n = len(a)
    k = int(np.ceil(p * n - 1e-9))
    return int(a[max(k, 1) - 1])


def simulate(b, n, rng, maxturn=1000):
    N = b["N"]
    pos = np.zeros(n, int); rest = np.zeros(n, bool); done = np.zeros(n, bool)
    turns = np.zeros(n, int); rolls = np.zeros(n, int); overs = np.zeros(n, int); rests = np.zeros(n, int)
    jump = np.arange(N + 13); isrest = np.zeros(N + 13, bool); isagain = np.zeros(N + 13, bool)
    for k, v in b["jump"].items(): jump[k] = v
    for k in b["rest"]: isrest[k] = True
    for k in b["again"]: isagain[k] = True
    faces = np.array(list(b["faces"].keys())); fp = np.array(list(b["faces"].values()))
    cdf = np.cumsum(fp); cdf[-1] = 1.0
    for _ in range(maxturn):
        act = ~done
        if not act.any(): break
        turns[act] += 1
        r = act & rest; rest[r] = False; rests[r] += 1
        roll = act & ~r
        while roll.any():
            idx = np.nonzero(roll)[0]
            d = faces[np.searchsorted(cdf, rng.random(len(idx)), side="right")]
            rolls[idx] += 1
            t = pos[idx] + d
            fin = t >= N if b["rule"] == "over" else t == N
            ov = (t > N) & (b["rule"] == "exact")
            overs[idx[ov]] += 1
            done[idx[fin]] = True
            mv = ~fin & ~ov
            im = idx[mv]; tm = t[mv]
            pos[im] = jump[tm]
            rest[im] = isrest[tm]
            nxt = np.zeros(n, bool); nxt[im[isagain[tm]]] = True
            roll = nxt
    return {"turns": turns, "rolls": rolls, "overs": overs, "rests": rests, "cut": int((~done).sum())}




# ---------------------------------------------------------------- 記事 1652
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1652
SRC = "出典：架空のすごろく盤（作成者が置いた盤と乱数、seed 1652）"
NSIM = 100_000
AGAIN = {5, 17, 25, 40, 48}
BLANK = dict(back={}, rest=set(), short={})


def exact_rolls(b, tol=1e-12):
    """振った回数の分布：振るたびに1つ進む表（休み・もう1回振るは、いるマスを変えないので表に入れない）"""
    N = b["N"]
    P = np.zeros((N + 1, N + 1))
    for p in range(N):
        for d, q in b["faces"].items():
            t = p + d
            if t > N and b["rule"] == "exact": P[p, p] += q
            elif t >= N: P[p, N] += q
            else: P[p, b["jump"].get(t, t)] += q
    P[N, N] = 1.0
    x = np.zeros(N + 1); x[0] = 1.0; pmf = []
    while x[:-1].sum() >= tol:
        live = x.copy(); live[-1] = 0
        nx = live @ P; pmf.append(nx[-1]); nx[-1] += x[-1]; x = nx
    pmf = np.array(pmf)
    return pmf, float((np.arange(1, len(pmf) + 1) * pmf).sum())


CONDS = [  # (名前, 説明, 盤)
    ("basic", "基本の盤", dict()),
    ("again", "基本の盤＋もう1回振る（5・17・25・40・48）", dict(again=AGAIN)),
    ("again_one25", "もう1回振るを25の1か所だけ", dict(again={25})),
    ("again_early", "もう1回振るを1〜4・6に", dict(again={1, 2, 3, 4, 6})),
    ("again_late", "もう1回振るを44・47・49・50・53に", dict(again={44, 47, 49, 50, 53})),
    ("again_ten", "もう1回振るを10か所（5・17・25・40・48・3・15・29・36・45）", dict(again=AGAIN | {3, 15, 29, 36, 45})),
    ("blank", "無地の盤", dict(**BLANK)),
    ("blank_again", "無地の盤＋もう1回振る（5・17・25・40・48）", dict(again=AGAIN, **BLANK)),
    ("basic_over", "基本の盤・越えてもよい", dict(rule="over")),
    ("again_over", "もう1回振る（5・17・25・40・48）・越えてもよい", dict(again=AGAIN, rule="over")),
]

rng = np.random.default_rng(SEED)
rows, keep, pm = [], {}, {}
for name, label, kw in CONDS:
    b = make_board(**kw)
    ex = exact_turns(b)
    rp, rmean = exact_rolls(b)
    sm = simulate(b, NSIM, rng)
    if name in ("basic", "again"):
        keep[name] = sm; pm[name] = (ex["pmf"], rp)
    rows.append({"board": name, "label": label, "rule": b["rule"], "again": " ".join(map(str, sorted(b["again"]))),
                 "table_turns_mean": ex["mean"], "table_turns_q10": q_from_pmf(ex["pmf"], .1),
                 "table_turns_q50": q_from_pmf(ex["pmf"], .5), "table_turns_q90": q_from_pmf(ex["pmf"], .9),
                 "table_rolls_mean": rmean, "table_rolls_mean_by_turn_table": ex["rolls"],
                 "table_rolls_q10": q_from_pmf(rp, .1), "table_rolls_q50": q_from_pmf(rp, .5), "table_rolls_q90": q_from_pmf(rp, .9),
                 "table_rest_turns": ex["rest"], "table_overshoot_rolls": ex["over"],
                 "squares_per_turn": 60 / ex["mean"], "squares_per_roll": 60 / rmean, "rolls_per_turn": rmean / ex["mean"],
                 "sim_turns_mean": float(sm["turns"].mean()), "sim_turns_q10": q_from_sample(sm["turns"], .1),
                 "sim_turns_q50": q_from_sample(sm["turns"], .5), "sim_turns_q90": q_from_sample(sm["turns"], .9),
                 "sim_rolls_mean": float(sm["rolls"].mean()), "sim_rolls_q50": q_from_sample(sm["rolls"], .5),
                 "sim_cut": sm["cut"]})
df = pd.DataFrame(rows)
base = df.set_index("board")
for ref, names in [("basic", ["basic", "again", "again_one25", "again_early", "again_late", "again_ten"]),
                   ("blank", ["blank", "blank_again"]), ("basic_over", ["basic_over", "again_over"])]:
    for n in names:
        df.loc[df.board == n, "ref"] = ref
        df.loc[df.board == n, "turns_change_pct"] = 100 * (base.loc[n, "table_turns_mean"] / base.loc[ref, "table_turns_mean"] - 1)
        df.loc[df.board == n, "rolls_change_pct"] = 100 * (base.loc[n, "table_rolls_mean"] / base.loc[ref, "table_rolls_mean"] - 1)
        df.loc[df.board == n, "sim_turns_change_pct"] = 100 * (base.loc[n, "sim_turns_mean"] / base.loc[ref, "sim_turns_mean"] - 1)
        df.loc[df.board == n, "sim_rolls_change_pct"] = 100 * (base.loc[n, "sim_rolls_mean"] / base.loc[ref, "sim_rolls_mean"] - 1)
df.to_csv(RES / "boards.csv", index=False)
m = df.set_index("board")

L = max(len(pm["basic"][0]), len(pm["again"][0]), len(pm["basic"][1]))
def pad(a): return np.pad(a, (0, L - len(a)))
pd.DataFrame({"n": np.arange(1, L + 1), "turns_basic": pad(pm["basic"][0]), "turns_again": pad(pm["again"][0]),
              "rolls_basic": pad(pm["basic"][1]), "rolls_again": pad(pm["again"][1])}).to_csv(RES / "pmf_main.csv", index=False)
pd.DataFrame({"turns_basic": keep["basic"]["turns"], "rolls_basic": keep["basic"]["rolls"],
              "turns_again": keep["again"]["turns"], "rolls_again": keep["again"]["rolls"]}).rename_axis("game").to_csv(DATA / "sim_games_main.csv")
brd = [{"square": k, "kind": "3マス戻る", "to": v} for k, v in sorted(BACK.items())] + \
      [{"square": k, "kind": "1回休み", "to": ""} for k in sorted(REST)] + \
      [{"square": k, "kind": "近道", "to": v} for k, v in sorted(SHORT.items())] + \
      [{"square": k, "kind": "もう1回振る", "to": ""} for k in sorted(AGAIN)]
pd.DataFrame(brd).sort_values("square").to_csv(DATA / "board_again.csv", index=False)

sk, sa = keep["basic"], keep["again"]
main = {
    "seed": SEED, "n_sim": NSIM,
    "table": {k: {c: float(m.loc[k, c]) for c in ("table_turns_mean", "table_rolls_mean", "squares_per_turn", "squares_per_roll",
                                                  "rolls_per_turn", "table_rest_turns")} for k in m.index},
    "table_q": {k: {c: int(m.loc[k, c]) for c in ("table_turns_q10", "table_turns_q50", "table_turns_q90",
                                                  "table_rolls_q10", "table_rolls_q50", "table_rolls_q90")} for k in ("basic", "again")},
    "change_pct": {k: {"turns": float(m.loc[k, "turns_change_pct"]), "rolls": float(m.loc[k, "rolls_change_pct"]),
                       "sim_turns": float(m.loc[k, "sim_turns_change_pct"]), "sim_rolls": float(m.loc[k, "sim_rolls_change_pct"])}
                   for k in m.index if k not in ("basic", "blank", "basic_over")},
    "rolls_pmf_max_abs_diff_basic_vs_again": float(np.abs(pad(pm["basic"][1]) - pad(pm["again"][1])).max()),
    "rolls_mean_two_ways_max_abs_diff": float((df["table_rolls_mean"] - df["table_rolls_mean_by_turn_table"]).abs().max()),
    "extra_rolls_in_same_turn_per_game": float(m.loc["again", "table_rolls_mean"] - (m.loc["again", "table_turns_mean"] - m.loc["again", "table_rest_turns"])),
    "turns_saved": float(m.loc["basic", "table_turns_mean"] - m.loc["again", "table_turns_mean"]),
    "sim": {"basic_turns_mean": float(sk["turns"].mean()), "again_turns_mean": float(sa["turns"].mean()),
            "basic_rolls_mean": float(sk["rolls"].mean()), "again_rolls_mean": float(sa["rolls"].mean()),
            "share_games_with_again_turn_pct": float(100 * ((sa["rolls"] + sa["rests"]) > sa["turns"]).mean())},
    "sim_cut_total": int(df["sim_cut"].sum()),
    "max_abs_table_minus_sim_turns": float((df["table_turns_mean"] - df["sim_turns_mean"]).abs().max()),
    "max_abs_table_minus_sim_rolls": float((df["table_rolls_mean"] - df["sim_rolls_mean"]).abs().max()),
}

# 図1：番で数えるか、振った回数で数えるか
fig, ax = plt.subplots(figsize=(7.2, 4.2))
lab = ["番の数（手数）", "振った回数"]
vb = [m.loc["basic", "table_turns_mean"], m.loc["basic", "table_rolls_mean"]]
va = [m.loc["again", "table_turns_mean"], m.loc["again", "table_rolls_mean"]]
x = np.arange(2)
ax.bar(x - 0.18, vb, 0.34, color=LIGHT, label="基本の盤")
ax.bar(x + 0.18, va, 0.34, color=BLUE, label="もう1回振るマスを5か所足した盤")
for i in range(2):
    ax.text(i - 0.18, vb[i] + 0.4, f"{vb[i]:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.18, va[i] + 0.4, f"{va[i]:.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 27); ax.set_ylabel("1回の遊びあたりの平均")
ax.set_title("番では縮み、振った回数では変わらない（表の計算）")
ax.legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "a1652_turns_rolls.png", SRC)

# 図2：分布
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
n = np.arange(1, L + 1)
for a, (key, ttl) in zip(axs, [(0, "番の数（手数）"), (1, "振った回数")]):
    a.plot(n, pad(pm["basic"][key]) * 100, "-", color=GRAY, lw=2.4, label="基本の盤")
    a.plot(n, pad(pm["again"][key]) * 100, "--", color=BLUE, lw=1.4, label="もう1回振るを足した盤")
    a.set_xlim(0, 60); a.set_ylim(0, 8); a.set_xlabel(ttl); a.set_title(ttl + "の分布")
axs[0].set_ylabel("割合（%）"); axs[0].legend(frameon=False, fontsize=9)
fig.suptitle("振った回数の分布は2つの盤で同じ（作りどおり、表の計算）", y=1.02)
save(fig, "a1652_dist.png", SRC)

# 図3：置き方を変えた確かめ
fig, ax = plt.subplots(figsize=(8.4, 4.4))
vs = [("again", "5か所（基本）"), ("again_one25", "25の1か所"), ("again_early", "1〜4・6の5か所"), ("again_late", "44・47・49・50・53"),
      ("again_ten", "10か所"), ("blank_again", "無地の盤に5か所"), ("again_over", "越えてもよい決まりで5か所")]
for i, (k, lb) in enumerate(vs):
    tc, rc = m.loc[k, "turns_change_pct"], m.loc[k, "rolls_change_pct"]
    ax.barh(i - 0.18, tc, 0.34, color=BLUE, label="番の数の変化" if i == 0 else None)
    ax.barh(i + 0.18, rc, 0.34, color=ORANGE, label="振った回数の変化" if i == 0 else None)
    ax.text(tc - 0.3, i - 0.18, f"{tc:.2f}%", ha="right", va="center", fontsize=8)
    ax.text(0.3, i + 0.18, f"{rc:.2f}%", ha="left", va="center", fontsize=8)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(vs))); ax.set_yticklabels([v[1] for v in vs]); ax.invert_yaxis()
ax.set_xlim(-30, 5); ax.set_xlabel("もう1回振るマスがない盤と比べた平均の変化（%、表の計算）")
ax.set_title("どこに置いても、振った回数は変わらなかった（作りどおり）")
ax.legend(frameon=False, fontsize=8, loc="lower left")
save(fig, "a1652_variants.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1652_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
