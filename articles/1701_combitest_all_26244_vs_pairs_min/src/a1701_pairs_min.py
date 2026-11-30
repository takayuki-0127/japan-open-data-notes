"""1701 全部の組み合わせ26,244件と、2つずつの組352組を全部含むテストの件数・下限（組み合わせテスト）"""
import itertools, json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1701
REBUILDS = 100
SRC = "出典：架空のプログラムの設定10項目（作成者が置いた企画76の共通の場 種1701、場面の乱数 種1701）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
fb = c.forbid_check()
assert fb == {"allowed_all": 19440, "allowed_pairs": 350}, fb
c.write_field_data(f)
base = f["base"]
K = len(c.LEVELS)

# ---- 式どおりの数 ----
kinds = {"3通りどうし": 0, "3通りと2通り": 0, "2通りどうし": 0}
kind_pairs = {"3通りどうし": 0, "3通りと2通り": 0, "2通りどうし": 0}
for i, j in itertools.combinations(range(K), 2):
    li, lj = c.LEVELS[i], c.LEVELS[j]
    key = "3通りどうし" if li == lj == 3 else ("2通りどうし" if li == lj == 2 else "3通りと2通り")
    kinds[key] += 1
    kind_pairs[key] += li * lj
per_test = math.comb(K, 2)
lb_max = sorted(c.LEVELS)[-1] * sorted(c.LEVELS)[-2]
lb_count = math.ceil(c.n_tuples(t=2) / per_test)
formula = {"n_all": c.n_all(), "n_all_expr": "3^8 × 2^2", "pairs_total": c.n_tuples(t=2),
           "item_pairs_by_kind": kinds, "value_pairs_by_kind": kind_pairs,
           "pairs_per_test": per_test, "lower_bound_two_largest": lb_max,
           "lower_bound_pairs_over_per_test": lb_count, "pairs_over_per_test_exact": round(c.n_tuples(t=2) / per_test, 4),
           "lower_bound": max(lb_max, lb_count)}

# ---- 基本のテスト（場の20件）で、1件ずつ足したときに新しく含む組 ----
seen = set()
rows = []
for n, row in enumerate(base, 1):
    new = 0
    for i, j in itertools.combinations(range(K), 2):
        key = (i, j, int(row[i]), int(row[j]))
        if key not in seen:
            seen.add(key); new += 1
    rows.append({"test": n, "new_pairs": new, "covered": len(seen), "covered_pct": round(100 * len(seen) / formula["pairs_total"], 2)})
growth = pd.DataFrame(rows)
growth.to_csv(c.RES / "new_pairs_per_test.csv", index=False)
def first_reach(p):
    return int(growth.loc[growth.covered >= p * formula["pairs_total"], "test"].iloc[0])
reach = {"50pct": first_reach(0.5), "90pct": first_reach(0.9), "100pct": first_reach(1.0)}
reach["half_pairs"] = formula["pairs_total"] / 2
reach["covered_at_90pct_test"] = int(growth.covered.iloc[reach["90pct"] - 1])
reach["pairs_left_after_90pct_test"] = formula["pairs_total"] - reach["covered_at_90pct_test"]
reach["tests_after_90pct_test"] = len(base) - reach["90pct"]
reach["slots_tests_x_pairs"] = len(base) * per_test

# ---- 組ごとに、それを含むテストの件数 ----
ph = c.pair_hits(base)
ph.to_csv(c.DATA / "pair_hits.csv", index=False, encoding="utf-8")
def kind_of(r):
    li, lj = c.LEVELS[r.item_i - 1], c.LEVELS[r.item_j - 1]
    return "3通りどうし" if li == lj == 3 else ("2通りどうし" if li == lj == 2 else "3通りと2通り")
ph["kind"] = ph.apply(kind_of, axis=1)
hits_tab = ph.groupby(["kind", "tests"]).size().unstack(0, fill_value=0).reindex(columns=list(kinds)).fillna(0).astype(int)
hits_tab.to_csv(c.RES / "pair_hits_dist.csv")
hits_summary = {k: {"mean": round(float(g.tests.mean()), 4), "min": int(g.tests.min()), "max": int(g.tests.max()),
                    "once_share_pct": round(100 * float((g.tests == 1).mean()), 2)} for k, g in ph.groupby("kind")}
hits_summary["全部"] = {"mean": round(float(ph.tests.mean()), 4), "mean_expr": f"{len(base)}×{per_test}÷{formula['pairs_total']}",
                      "min": int(ph.tests.min()), "max": int(ph.tests.max()),
                      "once_share_pct": round(100 * float((ph.tests == 1).mean()), 2)}

# ---- 作り直したときの件数（場面の乱数 種1701、100回） ----
rng = np.random.default_rng(SCENE_SEED)
counts = []
for r in range(REBUILDS):
    t = c.build_cover(rng)
    assert c.covered_tuples(t, t=2) == formula["pairs_total"]
    counts.append(len(t))
counts = np.array(counts)
pd.DataFrame({"rebuild": np.arange(1, REBUILDS + 1), "tests": counts}).to_csv(c.RES / "rebuild_counts.csv", index=False)
dist = pd.Series(counts).value_counts().sort_index()
rebuild = {"reps": REBUILDS, "mean": float(counts.mean()), "min": int(counts.min()), "max": int(counts.max()),
           "median": float(np.quantile(counts, 0.5)), "dist": {int(k): int(v) for k, v in dist.items()},
           "share_le_base_pct": round(100 * float((counts <= len(base)).mean()), 1),
           "min_over_lower_bound": round(counts.min() / formula["lower_bound"], 4)}

main = {"field_check": fc, "field_expected_match": True, "forbid_check": fb, "formula": formula,
        "base": {"tests": int(len(base)), "ratio_all_over_base": round(c.n_all() / len(base), 1),
                 "share_of_all_pct": round(100 * len(base) / c.n_all(), 4),
                 "over_lower_bound": round(len(base) / formula["lower_bound"], 4),
                 "first_test_new_pairs": int(growth.new_pairs.iloc[0]),
                 "last5_new_pairs": int(growth.new_pairs.iloc[-5:].sum()),
                 "last_test_new_pairs": int(growth.new_pairs.iloc[-1]),
                 "reach_tests": reach, "triples_covered": fc["base_triples_covered"]},
        "pair_hits": hits_summary, "rebuild": rebuild}
(c.RES / "a1701_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1), encoding="utf-8")

# ---- 図1：1件ずつ足したときの新しい組 ----
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(growth.test, growth.new_pairs, color=c.BLUE, label="新しく含んだ組（左の目盛り）")
ax.set_xlabel("テストの番号（作った順）"); ax.set_ylabel("新しく含んだ2つずつの組（組）"); ax.set_ylim(0, 48)
ax.set_xticks(growth.test)
ax2 = ax.twinx(); ax2.plot(growth.test, growth.covered, color=c.ORANGE, marker="o", ms=3, label="含んだ組の合計（右の目盛り）")
ax2.set_ylim(0, 380); ax2.set_ylabel("含んだ組の合計（組）"); ax2.axhline(formula["pairs_total"], color=c.GRAY, lw=0.8, ls="--")
ax2.spines["right"].set_visible(True)
ax2.text(20, formula["pairs_total"] + 6, f"全部 {formula['pairs_total']}組", ha="right", fontsize=9, color=c.INK)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=9, frameon=False)
ax.set_title(f"基本のテスト{len(base)}件：1件目は{per_test}組、終わりの5件は合わせて{main['base']['last5_new_pairs']}組")
c.save(fig, "a1701_new_pairs.png", SRC)

# ---- 図2：作り直した100回の件数と下限 ----
fig, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(min(8, counts.min()), counts.max() + 1)
ax.bar(xs, [int((counts == x).sum()) for x in xs], color=c.BLUE, width=0.7)
ax.axvline(formula["lower_bound"], color=c.ORANGE, ls="--", lw=1.2)
ax.text(formula["lower_bound"] + 0.15, ax.get_ylim()[1] * 0.9, f"下限 {formula['lower_bound']}件\n（3通り×3通り）", color=c.ORANGE, fontsize=9, va="top")
ax.axvline(len(base), color=c.INK, ls=":", lw=1)
ax.text(len(base) + 0.15, ax.get_ylim()[1] * 0.99, f"場の基本のテスト\n{len(base)}件", fontsize=9, va="top")
ax.set_xticks(xs); ax.set_xlabel("2つずつの組を全部含むまでの件数（件）"); ax.set_ylabel("回数（100回のうち）")
ax.set_title(f"同じ作り方で作り直した100回：{rebuild['min']}〜{rebuild['max']}件（平均{rebuild['mean']:.2f}件）")
c.save(fig, "a1701_rebuild_counts.png", SRC)

# ---- 図3：組ごとに含むテストの件数 ----
fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(hits_tab))
for k, col in zip(kinds, [c.BLUE, c.LIGHT, c.ORANGE]):
    ax.bar(hits_tab.index, hits_tab[k], bottom=bottom, color=col, label=f"{k}（{kind_pairs[k]}組）")
    bottom += hits_tab[k].values
ax.set_xticks(range(1, int(hits_tab.index.max()) + 1)); ax.set_ylim(0, bottom.max() * 1.12)
ax.set_xlabel("その組を含むテストの件数（件）"); ax.set_ylabel("組の数（組）")
ax.legend(fontsize=9, frameon=False)
ax.set_title(f"基本のテスト{len(base)}件の中で、352組はそれぞれ{hits_summary['全部']['min']}〜{hits_summary['全部']['max']}件に入る（平均{hits_summary['全部']['mean']:.4f}件）")
c.save(fig, "a1701_pair_hits.png", SRC)

print(json.dumps(main, ensure_ascii=False)[:3000])
print("sec", round(time.time() - t0, 1))
