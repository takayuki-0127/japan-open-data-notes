"""A1651 止まった回数を数えて「よく止まるマス」を決めると、なぜ戻るマスの行き先や近道の先が上に出て、目で着いたマスだけを数えると順位はどう入れかわるのか。
企画71の共通の場（60マスの基本の盤・サイコロ1つ・ちょうど上がる決まり・止まった回数の数え方）。
盤は決まった値なので場を作る乱数は使わない（種1641は使う所がない）。くり返しの乱数は seed 1651"""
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




# ---------------------------------------------------------------- 記事 1651
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1651
SRC = "出典：架空のすごろく盤（作成者が置いた盤と乱数、seed 1651）"
NSIM = 100_000
RULES = {"A": "目で着いたマス＋移った先（共通の場の数え方）", "B": "目で着いたマスだけ",
         "C": "番の終わりにいたマス（休みの番・越えて動けなかった番も数える）"}


def counted(rule, p, path):
    """1つの番の道筋で数えるマスの並び（0 と上がりは数えない）"""
    pr, e, fl, r, o, landed, moved = path
    if rule == "A": sq = list(landed) + list(moved)
    elif rule == "B": sq = list(landed)
    else: sq = [e]
    return [s for s in sq if 0 < s < 60]


def exact_counts(b):
    N = b["N"]; S = 2 * N + 1
    P, _, _ = chain(b)
    cnt = {k: np.zeros((S, N)) for k in RULES}
    paths = {p: turn_paths(b, p) for p in range(N)}
    for p in range(N):
        for path in paths[p]:
            for k in RULES:
                for s in counted(k, p, path): cnt[k][2 * p, s] += path[0]
        if 0 < p: cnt["C"][2 * p + 1, p] += 1.0          # 休みの番も、その番の終わりにいたマスとして数える
    x = np.zeros(S); x[0] = 1.0; vis = np.zeros(S)
    while x[:-1].sum() >= 1e-12:
        live = x.copy(); live[-1] = 0; vis += live
        nx = live @ P; nx[-1] += x[-1]; x = nx
    mean = {k: vis @ cnt[k] for k in RULES}
    # 1回以上止まる割合：そのマスを数えたら吸い込まれる表を作り、連立の式で解く
    hit = {k: np.zeros(N) for k in RULES}
    T = 2 * N
    for s in range(1, N):
        for k in RULES:
            Q = np.zeros((T, T)); bb = np.zeros(T)
            for p in range(N):
                Q[2 * p + 1, 2 * p] = 1.0
                for path in paths[p]:
                    if s in counted(k, p, path): bb[2 * p] += path[0]; continue
                    e = path[1]
                    if e == N: continue
                    Q[2 * p, 2 * e + int(path[2])] += path[0]
            h = np.linalg.solve(np.eye(T) - Q, bb)
            hit[k][s] = h[0]
    return mean, hit


def simulate_counts(b, n, rng, maxturn=1000):
    N = b["N"]
    pos = np.zeros(n, int); rest = np.zeros(n, bool); done = np.zeros(n, bool)
    cnt = {k: np.zeros((n, N + 1), np.int16) for k in RULES}
    jump = np.arange(N + 13); isrest = np.zeros(N + 13, bool)
    for k, v in b["jump"].items(): jump[k] = v
    for k in b["rest"]: isrest[k] = True
    isjump = jump != np.arange(N + 13)
    for _ in range(maxturn):
        act = ~done
        if not act.any(): break
        r = act & rest; rest[r] = False
        ir = np.nonzero(r)[0]; cnt["C"][ir, pos[ir]] += 1
        idx = np.nonzero(act & ~r)[0]
        d = rng.integers(1, 7, size=len(idx))
        t = pos[idx] + d
        fin = t >= N if b["rule"] == "over" else t == N
        ov = (t > N) & (b["rule"] == "exact")
        done[idx[fin]] = True
        io = idx[ov]; cnt["C"][io, pos[io]] += 1
        mv = ~fin & ~ov
        im = idx[mv]; tm = t[mv]
        cnt["A"][im, tm] += 1; cnt["B"][im, tm] += 1
        j = isjump[tm]
        cnt["A"][im[j], jump[tm[j]]] += 1
        pos[im] = jump[tm]; rest[im] = isrest[tm]
        cnt["C"][im, pos[im]] += 1
    for k in RULES: cnt[k][:, 0] = 0
    return cnt, int((~done).sum())


def rank_of(v):
    """多い順の順位（1〜59）。同じ値は小さいマスを上に"""
    sq = np.arange(1, 60)
    order = sorted(sq, key=lambda s: (-round(v[s], 12), s))
    rk = np.zeros(60, int)
    for i, s in enumerate(order): rk[s] = i + 1
    return rk


rng = np.random.default_rng(SEED)
boards = [("basic", "基本の盤", make_board()), ("blank", "無地の盤", make_board(back={}, rest=set(), short={})),
          ("basic_over", "基本の盤・越えてもよい", make_board(rule="over"))]
rows = []; store = {}
for name, label, b in boards:
    mean, hit = exact_counts(b)
    sc, cut = simulate_counts(b, NSIM, rng)
    ranks = {k: rank_of(mean[k]) for k in RULES}
    hranks = {k: rank_of(hit[k]) for k in RULES}
    store[name] = dict(mean=mean, hit=hit, ranks=ranks, hranks=hranks, cut=cut,
                       smean={k: sc[k].mean(0) for k in RULES}, shit={k: (sc[k] > 0).mean(0) for k in RULES})
    for s in range(1, 60):
        row = {"board": name, "square": s,
               "kind": ("3マス戻る" if s in b["back"] else "近道の元" if s in b["short"] else "1回休み" if s in b["rest"]
                        else "戻った先" if s in b["back"].values() else "近道の先" if s in b["short"].values() else "")}
        for k in RULES:
            row[f"count_{k}"] = mean[k][s]; row[f"rank_{k}"] = ranks[k][s]
            row[f"hit_pct_{k}"] = 100 * hit[k][s]; row[f"hit_rank_{k}"] = hranks[k][s]
            row[f"sim_count_{k}"] = store[name]["smean"][k][s]; row[f"sim_hit_pct_{k}"] = 100 * store[name]["shit"][k][s]
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(RES / "squares.csv", index=False)
bs = df[df.board == "basic"].set_index("square")
dests = [10, 24, 35, 43, 52, 21, 42]
specials = sorted(list(BACK) + list(REST) + list(SHORT))


def top(dd, col, k=10): return [int(s) for s in dd.sort_values([col.replace("count", "rank").replace("hit_pct", "hit_rank")]).index[:k]]


topA, topB, topC = top(bs, "count_A"), top(bs, "count_B"), top(bs, "count_C")
bo = df[df.board == "basic_over"].set_index("square")
bl = df[df.board == "blank"].set_index("square")
main = {
    "seed": SEED, "n_sim": NSIM, "rules": RULES,
    "top10": {"A": topA, "B": topB, "C": topC,
              "A_by_hit": top(bs, "hit_pct_A"), "B_by_hit": top(bs, "hit_pct_B"),
              "A_over_rule": top(bo, "count_A"), "B_over_rule": top(bo, "count_B")},
    "dest_in_topA": [s for s in topA if s in dests], "dest_in_topB": [s for s in topB if s in dests],
    "special_in_topA": [s for s in topA if s in specials],
    "dest_squares": {str(s): {"count_A": float(bs.loc[s, "count_A"]), "count_B": float(bs.loc[s, "count_B"]),
                               "share_from_move_pct": float(100 * (1 - bs.loc[s, "count_B"] / bs.loc[s, "count_A"])),
                               "share_by_die_pct": float(100 * bs.loc[s, "count_B"] / bs.loc[s, "count_A"]),
                               "rank_A": int(bs.loc[s, "rank_A"]), "rank_B": int(bs.loc[s, "rank_B"]),
                               "hit_pct_A": float(bs.loc[s, "hit_pct_A"]), "hit_pct_B": float(bs.loc[s, "hit_pct_B"])}
                     for s in dests},
    "over_rule_59": {"count_A": float(bo.loc[59, "count_A"]), "rank_A": int(bo.loc[59, "rank_A"]), "rank_B": int(bo.loc[59, "rank_B"])},
    "rank_change_A_to_B_max": int((bs["rank_A"] - bs["rank_B"]).abs().max()),
    "top10_overlap_A_B": len(set(topA) & set(topB)), "top10_overlap_A_C": len(set(topA) & set(topC)),
    "top10_overlap_B_C": len(set(topB) & set(topC)),
    "count_B_range_excl_1_6": [float(bs.loc[7:59, "count_B"].min()), float(bs.loc[7:59, "count_B"].max())],
    "count_A_max": [int(bs["count_A"].idxmax()), float(bs["count_A"].max())],
    "count_B_max": [int(bs["count_B"].idxmax()), float(bs["count_B"].max())],
    "count_C_max": [int(bs["count_C"].idxmax()), float(bs["count_C"].max())],
    "blank_count_mid_mean_20_50": float(bl.loc[20:50, "count_A"].mean()), "one_over_3_5": 1 / 3.5,
    "rest_squares_C": {str(s): {"count_B": float(bs.loc[s, "count_B"]), "count_C": float(bs.loc[s, "count_C"]),
                                "rank_B": int(bs.loc[s, "rank_B"]), "rank_C": int(bs.loc[s, "rank_C"]),
                                "C_over_B": float(bs.loc[s, "count_C"] / bs.loc[s, "count_B"])} for s in sorted(REST)},
    "near_goal_C": {str(s): {"count_B": float(bs.loc[s, "count_B"]), "count_C": float(bs.loc[s, "count_C"]),
                             "rank_B": int(bs.loc[s, "rank_B"]), "rank_C": int(bs.loc[s, "rank_C"]),
                             "C_over_B": float(bs.loc[s, "count_C"] / bs.loc[s, "count_B"])} for s in (56, 57, 58, 59)},
    "sum_counts_basic": {k: float(bs[f"count_{k}"].sum()) for k in RULES},
    "basic_turns_table": {k: float(v) for k, v in exact_turns(make_board()).items() if k in ("mean", "rolls", "over")},
    "sim_cut": {k: v["cut"] for k, v in store.items()},
    "max_abs_table_minus_sim_count": float(max((df[f"count_{k}"] - df[f"sim_count_{k}"]).abs().max() for k in RULES)),
    "max_abs_table_minus_sim_hit_pct": float(max((df[f"hit_pct_{k}"] - df[f"sim_hit_pct_{k}"]).abs().max() for k in RULES)),
}

pd.DataFrame([{"square": s, "kind": bs.loc[s, "kind"], "to": BACK.get(s, SHORT.get(s, ""))} for s in range(1, 60) if bs.loc[s, "kind"]]
             ).to_csv(DATA / "board_basic.csv", index=False)
sim_tab = []
for name in store:
    for k in RULES:
        for s in range(1, 60):
            sim_tab.append({"board": name, "rule": k, "square": s, "sim_mean_count": store[name]["smean"][k][s],
                            "sim_hit_share": store[name]["shit"][k][s]})
pd.DataFrame(sim_tab).to_csv(DATA / "sim_square_counts.csv", index=False)

sq = np.arange(1, 60)
# 図1：目で着いた分と移った先の分（基本の盤、共通の場の数え方 A）
fig, ax = plt.subplots(figsize=(9.6, 4.4))
cb = bs["count_B"].values; ca = bs["count_A"].values
ax.bar(sq, cb, color=LIGHT, width=0.8, label="サイコロの目で着いた分")
ax.bar(sq, ca - cb, bottom=cb, color=ORANGE, width=0.8, label="戻る・近道で移ってきた分")
for s in topA[:5]:
    ax.text(s, ca[s - 1] + 0.012, str(s), ha="center", fontsize=8, color=INK)
ax.axhline(1 / 3.5, color=GRAY, lw=1, ls="--")
ax.text(60.3, 1 / 3.5, "1÷3.5", fontsize=8, color=GRAY, va="center")
ax.set_xlim(0, 64); ax.set_ylim(0, 0.75); ax.set_xlabel("マス（基本の盤）"); ax.set_ylabel("1回の遊びあたりの止まった回数")
ax.set_title("移った先も数えると、戻った先・近道の先が上に出た（表の計算）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1651_counts.png", SRC)

# 図2：順位の入れかわり（A と B）
fig, ax = plt.subplots(figsize=(6.4, 8.4))
union = sorted(set(topA) | set(topB), key=lambda s: bs.loc[s, "rank_A"])
for s in union:
    ra, rb = bs.loc[s, "rank_A"], bs.loc[s, "rank_B"]
    c = ORANGE if s in dests else BLUE if s in specials else GRAY
    ax.plot([0, 1], [ra, rb], "-o", color=c, lw=1.5, ms=4)
    ax.text(-0.04, ra, f"{s}", ha="right", va="center", fontsize=8, color=c)
    ax.text(1.04, rb, f"{s}", ha="left", va="center", fontsize=8, color=c)
ax.set_xlim(-0.3, 1.3); ax.set_ylim(max(bs.loc[union, "rank_B"].max(), bs.loc[union, "rank_A"].max()) + 1.5, 0.3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["移った先も数える", "目で着いたマスだけ"])
ax.set_ylabel("止まった回数の順位（1が多い）")
ax.set_title("順位の入れかわり（どちらかの上位10マス）")
ax.text(0.5, -0.1, "橙：戻った先・近道の先　青：特別なマス　灰：そのほか", transform=ax.transAxes, ha="center", fontsize=8, color=INK)
ax.spines["bottom"].set_visible(False)
save(fig, "a1651_rank.png", SRC, y=-0.05)

# 図3：番の終わりにいたマスで数えると（C）
fig, ax = plt.subplots(figsize=(9.6, 4.4))
ax.bar(sq, bs["count_C"].values, color=GRAY, width=0.8, label="番の終わりにいたマス（休みの番・動けなかった番も数える）")
ax.plot(sq, bs["count_B"].values, "o", color=BLUE, ms=3, label="目で着いたマスだけ")
for s in sorted(REST) + [57, 58, 59]:
    ax.text(s, bs.loc[s, "count_C"] + 0.04, str(s), ha="center", fontsize=8)
ax.set_xlim(0, 61); ax.set_ylim(0, 3.5); ax.set_xlabel("マス（基本の盤）")
ax.set_ylabel("1回の遊びあたりの回数")
ax.set_title("番の終わりで数えると、上がりの手前が上位に、休みのマスは2倍に（表の計算）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1651_rules.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1651_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
