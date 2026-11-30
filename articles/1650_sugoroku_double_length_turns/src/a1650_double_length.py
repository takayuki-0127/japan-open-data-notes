"""A1650 盤の長さを60マスから120マスに2倍にすると、手数の平均は2倍になるのか、長さに比例しない分はどこから来るのか。
企画71の共通の場（60マスの基本の盤・サイコロ1つ・ちょうど上がる決まり・手数は番で数える）と、場面10の120マスの盤2つ。
盤は決まった値なので場を作る乱数は使わない（種1641は使う所がない）。くり返しの乱数は seed 1650"""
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




# ---------------------------------------------------------------- 記事 1650
import time, json
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1650
SRC = "出典：架空のすごろく盤（作成者が置いた盤と乱数、seed 1650）"
NSIM = 100_000
BLANK = dict(back={}, rest=set(), short={})


def doubled(back_len=3):
    """基本の盤の位置を2倍にした120マスの盤（戻るのは back_len マス、近道の長さは2倍）"""
    return dict(N=120, back={2 * k: 2 * k - back_len for k in BACK}, rest={2 * k for k in REST},
                short={2 * k: 2 * v for k, v in SHORT.items()})


CONDS = [  # (名前, 説明, 盤の作り)
    ("blank60", "無地60マス", dict(N=60, **BLANK)),
    ("basic60", "基本の盤60マス", dict(N=60)),
    ("blank120", "無地120マス", dict(N=120, **BLANK)),
    ("double120", "基本の盤の位置を2倍にした120マス", doubled()),
    ("blank60_over", "無地60マス・越えてもよい", dict(N=60, rule="over", **BLANK)),
    ("basic60_over", "基本の盤60マス・越えてもよい", dict(N=60, rule="over")),
    ("blank120_over", "無地120マス・越えてもよい", dict(N=120, rule="over", **BLANK)),
    ("double120_over", "位置を2倍にした120マス・越えてもよい", dict(rule="over", **doubled())),
    ("double120_back6", "位置を2倍にした120マス・戻るのを6マスに", doubled(6)),
]
for L in (30, 90, 180, 240):
    CONDS.append((f"blank{L}", f"無地{L}マス", dict(N=L, **BLANK)))
    CONDS.append((f"blank{L}_over", f"無地{L}マス・越えてもよい", dict(N=L, rule="over", **BLANK)))

rng = np.random.default_rng(SEED)
rows, pmfs, keep = [], {}, {}
for name, label, kw in CONDS:
    b = make_board(**kw)
    ex = exact_turns(b)
    sm = simulate(b, NSIM, rng)
    t = sm["turns"]
    pmfs[name] = ex["pmf"]
    if name in ("blank60", "basic60", "blank120", "double120"):
        keep[name] = t
    rows.append({"board": name, "label": label, "N": b["N"], "rule": b["rule"],
                 "back": " ".join(f"{k}->{v}" for k, v in sorted(b["back"].items())),
                 "rest": " ".join(map(str, sorted(b["rest"]))),
                 "short": " ".join(f"{k}->{v}" for k, v in sorted(b["short"].items())),
                 "table_mean": ex["mean"], "table_q10": q_from_pmf(ex["pmf"], .1), "table_q50": q_from_pmf(ex["pmf"], .5),
                 "table_q90": q_from_pmf(ex["pmf"], .9), "table_overshoot_turns": ex["over"], "table_rest_turns": ex["rest"],
                 "table_move_turns": ex["mean"] - ex["over"] - ex["rest"], "table_rolls": ex["rolls"],
                 "table_turns_run": ex["turns_run"], "table_left": ex["left"],
                 "length_over_3_5": b["N"] / 3.5, "extra_over_length_over_3_5": ex["mean"] - b["N"] / 3.5,
                 "sim_mean": float(t.mean()), "sim_q10": q_from_sample(t, .1), "sim_q50": q_from_sample(t, .5),
                 "sim_q90": q_from_sample(t, .9), "sim_overshoot_turns": float(sm["overs"].mean()),
                 "sim_rest_turns": float(sm["rests"].mean()), "sim_cut": sm["cut"]})
df = pd.DataFrame(rows)
df.to_csv(RES / "boards.csv", index=False)
m = df.set_index("board")

pm = pd.DataFrame({k: pd.Series(v) for k, v in pmfs.items() if k in keep}).fillna(0.0)
pm.index = pm.index + 1
pm.rename_axis("turn").to_csv(RES / "turn_pmf_main.csv")
pd.DataFrame(keep).rename_axis("game").to_csv(DATA / "sim_turns_main.csv")
brd = []
for name, label, kw in CONDS[:4]:
    b = make_board(**kw)
    for k, v in sorted(b["back"].items()): brd.append({"board": name, "square": k, "kind": "3マス戻る", "to": v})
    for k in sorted(b["rest"]): brd.append({"board": name, "square": k, "kind": "1回休み", "to": ""})
    for k, v in sorted(b["short"].items()): brd.append({"board": name, "square": k, "kind": "近道", "to": v})
pd.DataFrame(brd, columns=["board", "square", "kind", "to"]).to_csv(DATA / "boards_main.csv", index=False)

tm = m["table_mean"]
def r_(a, b_): return float(tm[a] / tm[b_])
dec_total = 2 * tm["basic60"] - tm["double120"]
dec_finish = 2 * tm["blank60"] - tm["blank120"]
dec_special = 2 * (tm["basic60"] - tm["blank60"]) - (tm["double120"] - tm["blank120"])
lens = [30, 60, 90, 120, 180, 240]
ext = {L: float(m.loc[f"blank{L}", "extra_over_length_over_3_5"]) for L in lens}
ext_o = {L: float(m.loc[f"blank{L}_over", "extra_over_length_over_3_5"]) for L in lens}
main = {
    "seed": SEED, "n_sim": NSIM,
    "mean": {k: float(tm[k]) for k in tm.index},
    "ratio_120_to_60": {"blank": r_("blank120", "blank60"), "basic_doubled": r_("double120", "basic60"),
                        "blank_over": r_("blank120_over", "blank60_over"), "basic_doubled_over": r_("double120_over", "basic60_over"),
                        "basic_doubled_back6": r_("double120_back6", "basic60")},
    "twice_basic60": float(2 * tm["basic60"]), "twice_blank60": float(2 * tm["blank60"]),
    "shortfall_vs_twice": {"total_basic": float(dec_total), "from_finish_rule_blank": float(dec_finish),
                           "from_specials": float(dec_special), "check_sum": float(dec_finish + dec_special - dec_total)},
    "special_effect": {"basic60_minus_blank60": float(tm["basic60"] - tm["blank60"]),
                       "double120_minus_blank120": float(tm["double120"] - tm["blank120"]),
                       "double120_back6_minus_blank120": float(tm["double120_back6"] - tm["blank120"])},
    "overshoot_turns": {k: float(m.loc[k, "table_overshoot_turns"]) for k in ("blank60", "basic60", "blank120", "double120")},
    "rest_turns": {k: float(m.loc[k, "table_rest_turns"]) for k in ("basic60", "double120")},
    "extra_over_N_div_3_5_blank": ext, "extra_over_N_div_3_5_blank_over": ext_o,
    "blank_extra_parts": {str(L): {"overshoot_turns": float(m.loc[f"blank{L}", "table_overshoot_turns"]),
                                   "move_turns_minus_N_div_3_5": float(m.loc[f"blank{L}", "table_move_turns"] - L / 3.5)}
                          for L in (60, 120)},
    "finish_rule_effect_blank": {str(L): float(tm[f"blank{L}"] - tm[f"blank{L}_over"]) for L in lens},
    "sim_cut_total": int(df["sim_cut"].sum()),
    "max_abs_table_minus_sim_mean": float((df["table_mean"] - df["sim_mean"]).abs().max()),
    "max_table_left": float(df["table_left"].max()),
}

# 図1：60マスと120マスの平均の手数
fig, ax = plt.subplots(figsize=(7.2, 4.2))
grp = [("無地の盤", "blank60", "blank120"), ("基本の盤（120は位置を2倍）", "basic60", "double120")]
for i, (lab, a, c) in enumerate(grp):
    ax.bar(i - 0.18, tm[a], 0.34, color=LIGHT, label="60マス" if i == 0 else None)
    ax.bar(i + 0.18, tm[c], 0.34, color=BLUE, label="120マス" if i == 0 else None)
    ax.plot([i + 0.01, i + 0.35], [2 * tm[a]] * 2, color=ORANGE, lw=2, ls="--", label="60マスの2倍" if i == 0 else None)
    ax.text(i - 0.18, tm[a] + 0.6, f"{tm[a]:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.18, tm[c] + 0.6, f"{tm[c]:.3f}", ha="center", fontsize=9)
    ax.text(i + 0.18, 2 * tm[a] + 0.6, f"{2 * tm[a]:.3f}", ha="center", fontsize=9, color=ORANGE)
ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in grp])
ax.set_ylim(0, 50); ax.set_ylabel("平均の手数（番）")
ax.set_title("長さを2倍にしても、平均の手数は2倍に届かなかった（表の計算）")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "a1650_means.png", SRC)

# 図2：盤の長さと、長さ÷3.5 を越える分（無地の盤）
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(lens, [ext[L] for L in lens], "o-", color=BLUE, label="ちょうど上がる決まり")
ax.plot(lens, [ext_o[L] for L in lens], "s-", color=GRAY, label="越えてもよい決まり")
for L in lens:
    ax.text(L, ext[L] + 0.15, f"{ext[L]:.3f}", ha="center", fontsize=8, color=BLUE)
    ax.text(L, ext_o[L] + 0.15, f"{ext_o[L]:.3f}", ha="center", fontsize=8, color=GRAY)
ax.set_ylim(0, 6); ax.set_xticks(lens); ax.set_xlabel("盤の長さ（マス、無地の盤）")
ax.set_ylabel("平均の手数 −（長さ÷3.5）（番）")
ax.set_title("長さ÷3.5 を越える分は、長さによらず一定だった（表の計算）")
ax.legend(frameon=False, loc="center right", fontsize=9)
save(fig, "a1650_length.png", SRC)

# 図3：手数の中身（振って動いた番・越えて動けなかった番・休みの番）
fig, ax = plt.subplots(figsize=(7.6, 3.8))
names = [("blank60", "無地60"), ("basic60", "基本60"), ("blank120", "無地120"), ("double120", "位置2倍120")]
for i, (k, lab) in enumerate(names):
    mv, ov, rs = m.loc[k, "table_move_turns"], m.loc[k, "table_overshoot_turns"], m.loc[k, "table_rest_turns"]
    ax.barh(i, mv, color=LIGHT, label="振って動いた番" if i == 0 else None)
    ax.barh(i, ov, left=mv, color=ORANGE, label="越える目で動けなかった番" if i == 0 else None)
    ax.barh(i, rs, left=mv + ov, color=GRAY, label="休みの番" if i == 0 else None)
    ax.text(mv / 2, i, f"{mv:.3f}", ha="center", va="center", fontsize=8)
    ax.text(mv + ov / 2, i, f"{ov:.3f}", ha="center", va="center", fontsize=8, color="white")
ax.set_yticks(range(4)); ax.set_yticklabels([n[1] for n in names]); ax.invert_yaxis()
ax.set_xlim(0, 45); ax.set_xlabel("1回の遊びあたりの平均の番の数（表の計算）")
ax.set_title("越える目で動けなかった番は、長さを2倍にしてもほぼ同じ")
ax.legend(frameon=False, fontsize=8, loc="upper right")
save(fig, "a1650_parts.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1650_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
