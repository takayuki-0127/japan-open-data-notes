"""1392 正答率が25%を下回る4択の問題は、難しいのか、点の高い人ほど選ぶ誤りの選択肢があるのか、正答の登録をまちがえたのか（問題の難しさ）

架空の会社の研修のあとの確認テスト（4択・40問）。答える人の力・問題の難しさ・誤りの選択肢の引き寄せを作成者が置き、乱数で答えを作る。seed 1392
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, GREEN

T0 = time.time()
SEED = 1392
SRC = "出典：架空の確認テスト（作成者が置いた力・難しさ・選択肢の引き寄せからの乱数、seed 1392）"
J = 40            # 問題の数
K = 4             # 選択肢の数
TYPES = ["難しい", "引き寄せる誤り", "登録まちがい"]
TYPE_KEYS = ["hard", "pull", "key_error"]


def make_test(rng, n_people, g, p_key, p_pull=0.08):
    """1回のテスト。選択肢0が本当の正答。"""
    th = rng.normal(0, 1, n_people)
    u = rng.random(J)
    typ = np.where(u < p_key, 2, np.where(u < p_key + p_pull, 1, 0))
    a = rng.uniform(0.8, 2.0, J)
    b = np.where(typ == 1, rng.normal(1.0, 0.7, J), rng.normal(0.0, 1.0, J))
    w = np.exp(rng.normal(0, 0.6, (J, K)))
    w[:, 0] = 1.0
    W = np.broadcast_to(w, (n_people, J, K)).copy()
    pull = typ == 1
    W[:, pull, 1] = np.exp(g * th[:, None] + 0.5)          # 点の高い人ほど引き寄せる誤りの選択肢（選択肢1）
    P = W / W.sum(2, keepdims=True)
    know = rng.random((n_people, J)) < 1 / (1 + np.exp(-1.7 * a * (th[:, None] - b)))
    c = (rng.random((n_people, J, 1)) > P.cumsum(2)).sum(2)
    c = np.minimum(c, K - 1)
    c[know] = 0
    key = np.zeros(J, int)
    ke = typ == 2
    key[ke] = rng.integers(1, K, ke.sum())                  # 誤りの選択肢を正答として登録
    return th, typ, a, b, w, c, key


def features(rng, c, key):
    n = c.shape[0]
    sc = (c == key[None, :]).astype(float)
    tot = sc.sum(1)
    k3 = n // 3
    rows = []
    for j in range(J):
        rest = tot - sc[:, j]                                # その問題を除いた39問の合計
        o = np.lexsort((rng.random(n), rest))
        lo, hi = o[:k3], o[-k3:]
        sh_hi = np.bincount(c[hi, j], minlength=K) / k3
        sh_lo = np.bincount(c[lo, j], minlength=K) / k3
        d = sh_hi - sh_lo
        others = [m for m in range(K) if m != key[j]]
        m_best = max(others, key=lambda m: (d[m], -m))
        rows.append(dict(p=sc[:, j].mean(), d_key=d[key[j]], d_best_wrong=d[m_best],
                         hi_share_best_wrong=sh_hi[m_best], hi_share_key=sh_hi[key[j]]))
    return rows


def classify(r, d_thr=0.15, hi_thr=0.7):
    if r["d_best_wrong"] < d_thr:
        return 0
    return 2 if r["hi_share_best_wrong"] >= hi_thr else 1


def run(rng, n_people, g, p_key, reps):
    out = []
    for rep in range(reps):
        th, typ, a, b, w, c, key = make_test(rng, n_people, g, p_key)
        for j, r in enumerate(features(rng, c, key)):
            r.update(rep=rep + 1, item=j + 1, true_type=int(typ[j]))
            out.append(r)
    return pd.DataFrame(out)


def confusion(df, **kw):
    M = np.zeros((3, 3), int)
    for _, r in df.iterrows():
        M[int(r.true_type), classify(r, **kw)] += 1
    return M


rng = np.random.default_rng(SEED)

# ---- 基本：300人・引き寄せの強さ1.2・登録まちがい4%・引き寄せる誤り8%、200回 ----
N0, G0, PK0, REPS = 300, 1.2, 0.04, 200
rng_rep1 = np.random.default_rng(SEED + 1)
th1, typ1, a1, b1, w1, c1, key1 = make_test(rng_rep1, N0, G0, PK0)
pd.DataFrame(c1 + 1, columns=[f"q{j+1:02d}" for j in range(J)]).assign(person=np.arange(1, N0 + 1)).set_index("person").to_csv(DATA / "answers_rep1.csv")
pd.DataFrame(dict(item=np.arange(1, J + 1), true_type=[TYPE_KEYS[t] for t in typ1], registered_key=key1 + 1, true_key=1,
                  slope=a1.round(4), difficulty=b1.round(4))).to_csv(DATA / "items_rep1.csv", index=False)

rep1 = pd.DataFrame(features(np.random.default_rng(SEED + 3), c1, key1))
rep1_info = dict(items_below_25=int((rep1.p < 0.25).sum()),
                 below_25_items=[int(j + 1) for j in np.flatnonzero(rep1.p.values < 0.25)],
                 below_25_p=[round(float(x), 4) for x in rep1.p.values[rep1.p.values < 0.25]],
                 below_25_true_type=[TYPE_KEYS[int(typ1[j])] for j in np.flatnonzero(rep1.p.values < 0.25)],
                 below_25_rule=[TYPE_KEYS[classify(r)] for _, r in rep1[rep1.p < 0.25].iterrows()])

base = run(rng, N0, G0, PK0, REPS)
base["low"] = base.p < 0.25
base["rule"] = [classify(r) for _, r in base.iterrows()]
low = base[base.low]
low_out = low[["rep", "item", "true_type", "p", "d_key", "d_best_wrong", "hi_share_best_wrong", "hi_share_key", "rule"]].copy()
low_out["true_type"] = [TYPE_KEYS[t] for t in low_out.true_type]
low_out["rule"] = [TYPE_KEYS[t] for t in low_out.rule]
low_out.round(4).to_csv(RES / "low_items.csv", index=False)
base.round(4).drop(columns=["low"]).to_csv(RES / "base_items.csv", index=False)

M = confusion(low)
by_type = {}
for t in range(3):
    s_all = base[base.true_type == t]
    s = low[low.true_type == t]
    by_type[TYPE_KEYS[t]] = dict(
        items=int(len(s_all)), items_below_25=int(len(s)),
        pct_of_type_below_25=round(100 * len(s) / len(s_all), 2),
        pct_of_below_25_items=round(100 * len(s) / len(low), 2),
        mean_p_below=round(float(s.p.mean()), 4),
        median_d_key_below=round(float(s.d_key.median()), 4),
        d_key_5_95_below=[round(float(x), 4) for x in np.percentile(s.d_key, [5, 95])],
        median_d_best_wrong_below=round(float(s.d_best_wrong.median()), 4),
        median_hi_share_best_wrong_below=round(float(s.hi_share_best_wrong.median()), 4),
        rule_correct_pct=round(100 * M[t, t] / M[t].sum(), 2),
    )
rule_acc_all = round(100 * np.trace(M) / M.sum(), 2)

# p だけで分けられるか：正答率の範囲が重なる割合（25%未満の中で、種類ごとの10〜90%の範囲）
p_ranges = {TYPE_KEYS[t]: [round(float(x), 4) for x in np.percentile(low[low.true_type == t].p, [10, 90])] for t in range(3)}

# 決まりの線を変える
thr_rows = []
for d_thr in [0.1, 0.15, 0.2]:
    for hi_thr in [0.5, 0.6, 0.7, 0.8]:
        Mt = confusion(low, d_thr=d_thr, hi_thr=hi_thr)
        thr_rows.append(dict(d_thr=d_thr, hi_thr=hi_thr, correct_pct_all=round(100 * np.trace(Mt) / Mt.sum(), 2),
                             **{f"correct_pct_{TYPE_KEYS[t]}": round(100 * Mt[t, t] / Mt[t].sum(), 2) for t in range(3)}))
thr = pd.DataFrame(thr_rows)
thr.to_csv(RES / "rule_thresholds.csv", index=False)

# 登録の正答の見分ける力の符号だけで2つを分ける決まり（別の決まり）
M_sign = np.zeros((3, 3), int)
for _, r in low.iterrows():
    pred = 0 if r.d_best_wrong < 0.15 else (2 if r.d_key < 0 else 1)
    M_sign[int(r.true_type), pred] += 1

# ---- 確かめ：人数×引き寄せの強さ×登録まちがいの割合（各80回） ----
grid_rows = []
for n in [50, 100, 300, 1000]:
    for g in [0.6, 1.2, 2.0]:
        for pk in [0.02, 0.04, 0.08]:
            df = run(rng, n, g, pk, 80)
            lo_ = df[df.p < 0.25]
            Mg = confusion(lo_)
            row = dict(n_people=n, pull_strength=g, key_error_pct=int(pk * 100), items_below_25=int(len(lo_)),
                       correct_pct_all=round(100 * np.trace(Mg) / Mg.sum(), 2))
            for t in range(3):
                row[f"pct_below_{TYPE_KEYS[t]}"] = round(100 * Mg[t].sum() / Mg.sum(), 2)
                row[f"items_below_{TYPE_KEYS[t]}"] = int(Mg[t].sum())
                row[f"correct_pct_{TYPE_KEYS[t]}"] = round(100 * Mg[t, t] / Mg[t].sum(), 2) if Mg[t].sum() else None
            grid_rows.append(row)
grid = pd.DataFrame(grid_rows)
grid.to_csv(RES / "grid.csv", index=False)


def rng_of(col):
    v = grid[col].dropna()
    return [round(float(v.min()), 2), round(float(v.max()), 2)]


grid_summary = dict(
    combos=int(len(grid)),
    correct_pct_all=rng_of("correct_pct_all"),
    **{f"correct_pct_{k}": rng_of(f"correct_pct_{k}") for k in TYPE_KEYS},
    **{f"pct_below_{k}": rng_of(f"pct_below_{k}") for k in TYPE_KEYS},
    by_n={int(n): dict(correct_pct_all=[round(float(grid[grid.n_people == n].correct_pct_all.min()), 2), round(float(grid[grid.n_people == n].correct_pct_all.max()), 2)],
                       mean_correct_pct_all=round(float(grid[grid.n_people == n].correct_pct_all.mean()), 2))
          for n in [50, 100, 300, 1000]},
    combos_key_error_majority=int((grid.pct_below_key_error > 50).sum()),
    items_below_pull=[int(grid.items_below_pull.min()), int(grid.items_below_pull.max())],
    top_third_people={str(n): n // 3 for n in [50, 100, 300, 1000]},
    by_strength={str(g): dict(correct_pct_pull=[round(float(grid[grid.pull_strength == g].correct_pct_pull.min()), 2), round(float(grid[grid.pull_strength == g].correct_pct_pull.max()), 2)],
                              correct_pct_all=[round(float(grid[grid.pull_strength == g].correct_pct_all.min()), 2), round(float(grid[grid.pull_strength == g].correct_pct_all.max()), 2)])
                 for g in [0.6, 1.2, 2.0]},
    by_key_error_pct={str(int(pk * 100)): dict(pct_below_key_error=[round(float(grid[grid.key_error_pct == int(pk * 100)].pct_below_key_error.min()), 2), round(float(grid[grid.key_error_pct == int(pk * 100)].pct_below_key_error.max()), 2)])
                      for pk in [0.02, 0.04, 0.08]},
)

main = dict(
    setting=dict(items=J, options=K, n_people=N0, pull_strength=G0, key_error_pct=4, pull_item_pct=8, reps=REPS,
                 rule="誤りの選択肢のどれかで（上位3分の1の選んだ割合−下位3分の1）が0.15以上なら、その選択肢を上位3分の1の7割以上が選んでいれば登録まちがい、そうでなければ引き寄せる誤り。どれも0.15未満なら難しい"),
    base=dict(items=int(len(base)), items_below_25=int(len(low)), by_type=by_type, rule_correct_pct_all=rule_acc_all,
              confusion=dict(rows_true=TYPE_KEYS, cols_rule=TYPE_KEYS, counts=M.tolist()),
              p_10_90_below=p_ranges,
              confusion_sign_rule=dict(note="点の高い人ほど選ぶ誤りの選択肢があるとき、登録の正答の見分ける力が負なら登録まちがいとする決まり",
                                       counts=M_sign.tolist(),
                                       correct_pct={TYPE_KEYS[t]: round(100 * M_sign[t, t] / M_sign[t].sum(), 2) for t in range(3)})),
    thresholds=dict(correct_pct_all=[float(thr.correct_pct_all.min()), float(thr.correct_pct_all.max())]),
    grid_summary=grid_summary,
    rep1=rep1_info,
)

# ---- 図1：例の3問の、点の帯ごとの選ばれ方 ----
ex_rng = np.random.default_rng(SEED + 2)
examples = {}
while len(examples) < 3:
    th, typ, a, b, w, c, key = make_test(ex_rng, N0, G0, PK0)
    sc = (c == key[None, :]).astype(float)
    tot = sc.sum(1)
    for j in range(J):
        t = int(typ[j])
        if t in examples or sc[:, j].mean() >= 0.25:
            continue
        rest = tot - sc[:, j]
        o = np.lexsort((ex_rng.random(N0), rest))
        groups = np.array_split(o, 5)
        shares = np.array([[np.mean(c[gi, j] == m) for m in range(K)] for gi in groups])
        examples[t] = dict(shares=shares, key=int(key[j]), p=float(sc[:, j].mean()))
ex_rows = []
for t in range(3):
    e = examples[t]
    for gi in range(5):
        for m in range(K):
            ex_rows.append(dict(true_type=TYPE_KEYS[t], score_band=gi + 1, option=m + 1, registered_key=int(m == e["key"]),
                                true_key=int(m == 0), share=round(float(e["shares"][gi, m]), 4)))
pd.DataFrame(ex_rows).to_csv(RES / "example_option_curves.csv", index=False)
main["examples"] = {TYPE_KEYS[t]: dict(p=round(examples[t]["p"], 4), registered_key_option=examples[t]["key"] + 1, true_key_option=1,
                                       band5_share_registered=round(float(examples[t]["shares"][4, examples[t]["key"]]), 4),
                                       band1_share_registered=round(float(examples[t]["shares"][0, examples[t]["key"]]), 4))
                    for t in range(3)}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
xs = np.arange(1, 6)
for ax, t in zip(axes, range(3)):
    e = examples[t]
    for m in range(K):
        reg = m == e["key"]
        lab = f"選択肢{m+1}" + ("（登録の正答）" if reg else "") + ("（本当の正答）" if m == 0 and not reg else "")
        ax.plot(xs, e["shares"][:, m], marker="o", lw=2.6 if reg else 1.4,
                color=ORANGE if reg else (BLUE if m == 0 else GRAY), ls="-" if (reg or m == 0) else "--", label=lab)
    ax.set_title(f"{TYPES[t]}（正答率{e['p']*100:.1f}%）")
    ax.set_xticks(xs, ["低い", "", "中", "", "高い"])
    ax.set_xlabel("その問題を除いた合計の点（5つの帯）")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
axes[0].set_ylabel("その選択肢を選んだ割合")
fig.suptitle("正答率25%未満の3問：点の帯ごとの選ばれ方（例）", y=1.02)
save(fig, "a1392_option_curves.png", SRC, y=-0.04)

# ---- 図2：正答率と登録の正答の見分ける力 ----
fig, ax = plt.subplots(figsize=(8, 5.2))
cols = [GRAY, GREEN, ORANGE]
for t in range(3):
    s = base[base.true_type == t]
    ax.scatter(s.p * 100, s.d_key, s=6 if t == 0 else 12, alpha=0.35 if t == 0 else 0.7, color=cols[t], label=TYPES[t] if t else "ふつう・難しい問題")
ax.axvline(25, color=INK, lw=1, ls=":")
ax.axhline(0, color=INK, lw=0.8)
ax.text(25.5, ax.get_ylim()[1] * 0.92, "正答率25%", fontsize=9)
ax.set_xlabel("登録の正答で数えた正答率（%）")
ax.set_ylabel("見分ける力（上位3分の1−下位3分の1の正答率）")
ax.set_title("正答率だけでは3つは分からない（基本の200回・8,000問）")
ax.legend(frameon=False, fontsize=9, markerscale=2)
save(fig, "a1392_scatter.png", SRC)

# ---- 図3：人数ごとの決まりの当たり（引き寄せの強さ1.2・登録まちがい4%） ----
sub = grid[(grid.pull_strength == 1.2) & (grid.key_error_pct == 4)]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
x = np.arange(len(sub))
wd = 0.25
for i, t in enumerate(range(3)):
    v = sub[f"correct_pct_{TYPE_KEYS[t]}"].values
    ax.bar(x + (i - 1) * wd, v, wd, color=cols[t] if t else BLUE, label=TYPES[t])
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 1) * wd, vi + 1, f"{vi:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(x, [f"{n}人" for n in sub.n_people])
ax.set_ylim(0, 105)
ax.set_ylabel("決まりで本当の種類に分けられた割合（%）")
ax.set_title("答える人数ごとの、正答率25%未満の問題の分け方の当たり（各80回）")
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
save(fig, "a1392_by_n.png", SRC, y=-0.1)
main["by_n_base_strength"] = sub[["n_people", "items_below_25", "correct_pct_all"] + [f"items_below_{k}" for k in TYPE_KEYS] + [f"correct_pct_{k}" for k in TYPE_KEYS]].to_dict("records")

with open(RES / "a1392_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print(f"{time.time() - T0:.1f} 秒")
