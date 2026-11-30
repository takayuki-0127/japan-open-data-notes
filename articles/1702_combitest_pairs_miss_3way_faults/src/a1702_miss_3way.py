"""1702 2つずつの組を全部含むテストで、3項目の不具合5件のうち何件を見逃すか（組み合わせテスト）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1702
REBUILDS = 100
REPLACE_SETS = 1000
SRC = "出典：架空のプログラムの設定10項目（作成者が置いた企画76の共通の場 種1701、場面の乱数 種1702）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
c.write_field_data(f)
base, singles, pairs, triples = f["base"], f["singles"], f["pairs"], f["triples"]
n_tri = c.n_tuples(t=3)
lab = lambda x: "・".join(f"項目{i + 1}={v + 1}" for i, v in x)

# ---- 場の基本のテスト ----
any_fail = np.zeros(len(base), bool)
for x in singles + pairs + triples:
    any_fail |= c.fails(base, x)
base_res = {"tests": int(len(base)),
            "singles_found": int(sum(c.found(base, x) for x in singles)),
            "pairs_found": int(sum(c.found(base, x) for x in pairs)),
            "triples_found": int(sum(c.found(base, x) for x in triples)),
            "triples_missed": [lab(x) for x in triples if not c.found(base, x)],
            "triples_found_list": [{"fault": lab(x), "failing_tests": int(c.fails(base, x).sum())} for x in triples],
            "triples_covered": c.covered_tuples(base, t=3), "triples_total": n_tri,
            "triples_covered_pct": round(100 * c.covered_tuples(base, t=3) / n_tri, 2),
            "tests_failing_any": int(any_fail.sum()),
            "tests_failing_by_singles": int(np.any([c.fails(base, x) for x in singles], axis=0).sum())}
base_res["expected_miss_from_coverage"] = round(5 * (1 - base_res["triples_covered"] / n_tri), 4)

# ---- 作り直し100回（場面の乱数 種1702） ----
rng = np.random.default_rng(SCENE_SEED)
rows = []
for r in range(REBUILDS):
    t = c.build_cover(rng)
    s_f = sum(c.found(t, x) for x in singles); p_f = sum(c.found(t, x) for x in pairs)
    assert s_f == 10 and p_f == 20
    miss = [int(not c.found(t, x)) for x in triples]
    rows.append({"rebuild": r + 1, "tests": len(t), "triples_covered": c.covered_tuples(t, t=3),
                 "singles_found": s_f, "pairs_found": p_f, "triples_missed": sum(miss),
                 **{f"miss_t{k + 1}": m for k, m in enumerate(miss)}})
rb = pd.DataFrame(rows)
rb.to_csv(c.RES / "rebuild_100.csv", index=False)
miss_dist = {int(k): int((rb.triples_missed == k).sum()) for k in range(6)}
rebuild = {"reps": REBUILDS, "tests_mean": float(rb.tests.mean()), "tests_min": int(rb.tests.min()), "tests_max": int(rb.tests.max()),
           "missed_mean": float(rb.triples_missed.mean()), "missed_min": int(rb.triples_missed.min()),
           "missed_max": int(rb.triples_missed.max()), "missed_dist": miss_dist,
           "share_missed_ge1_pct": round(100 * float((rb.triples_missed >= 1).mean()), 1),
           "share_missed_0_pct": round(100 * float((rb.triples_missed == 0).mean()), 1),
           "triples_covered_mean": float(rb.triples_covered.mean()),
           "triples_covered_pct_mean": round(100 * float(rb.triples_covered.mean()) / n_tri, 2),
           "triples_covered_min": int(rb.triples_covered.min()), "triples_covered_max": int(rb.triples_covered.max()),
           "expected_miss_from_mean_coverage": round(5 * (1 - float(rb.triples_covered.mean()) / n_tri), 4),
           "per_fault_miss_pct": {lab(x): round(100 * float(rb[f"miss_t{k + 1}"].mean()), 1) for k, x in enumerate(triples)},
           "singles_always_found": True, "pairs_always_found": True}
# 件数ごとの見逃し
by_n = rb.groupby("tests").agg(reps=("rebuild", "size"), missed_mean=("triples_missed", "mean"),
                               covered_mean=("triples_covered", "mean")).reset_index()
by_n["missed_mean"] = by_n.missed_mean.round(4); by_n["covered_mean"] = by_n.covered_mean.round(2)
by_n.to_csv(c.RES / "rebuild_by_tests.csv", index=False)

# ---- 確かめ：3項目の不具合の置き方を引き直す（場の作り方の手順3と同じ決まり、1,000組、基本のテストのまま） ----
rng2 = np.random.default_rng(SCENE_SEED)
rep = []
for s in range(REPLACE_SETS):
    tri = []
    while len(tri) < 5:
        its = sorted(int(x) for x in rng2.choice(10, 3, replace=False))
        x = tuple((i, int(rng2.integers(0, c.LEVELS[i]))) for i in its)
        d = dict(x)
        if x in tri or any(y in singles for y in x) or c._has_forbid(d) or any(all(d.get(i) == v for i, v in p) for p in pairs):
            continue
        tri.append(x)
    rep.append(sum(int(not c.found(base, x)) for x in tri))
rep = np.array(rep)
# 式の目安：引き直しで選ばれうる3項目の組（1つの値の不具合の値・2項目の不具合の組・組み合わせてはいけない組を含まない）のうち、
# 基本のテストが含まない組の割合。1回の引きで組 x が出る見込みは 1÷(項目の選び方120通り×その3項目の値の数) に比例する
import itertools
w_all = w_miss = 0.0; n_elig = n_elig_cov = 0
for its in itertools.combinations(range(10), 3):
    for vals in itertools.product(*[range(c.LEVELS[i]) for i in its]):
        x = tuple(zip(its, vals)); d = dict(x)
        if any(y in singles for y in x) or c._has_forbid(d) or any(all(d.get(i) == v for i, v in p) for p in pairs):
            continue
        w = 1.0 / np.prod([c.LEVELS[i] for i in its]); cov = c.found(base, x)
        n_elig += 1; n_elig_cov += int(cov); w_all += w; w_miss += w * (not cov)
pd.DataFrame({"set": np.arange(1, REPLACE_SETS + 1), "triples_missed": rep}).to_csv(c.RES / "replace_faults_1000.csv", index=False)
replace = {"sets": REPLACE_SETS, "missed_mean": float(rep.mean()), "missed_min": int(rep.min()), "missed_max": int(rep.max()),
           "missed_dist": {int(k): int((rep == k).sum()) for k in range(6)},
           "share_missed_ge1_pct": round(100 * float((rep >= 1).mean()), 1),
           "share_missed_0_pct": round(100 * float((rep == 0).mean()), 1),
           "share_missed_ge3_pct": round(100 * float((rep >= 3).mean()), 1),
           "eligible_triples": n_elig, "eligible_covered": n_elig_cov,
           "eligible_covered_pct": round(100 * n_elig_cov / n_elig, 2),
           "expected_miss_formula": round(5 * w_miss / w_all, 4)}

main = {"field_check": fc, "field_expected_match": True, "base": base_res, "rebuild": rebuild, "replace_faults": replace}
(c.RES / "a1702_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1), encoding="utf-8")

# ---- 図1：作り直し100回の見逃した件数 ----
fig, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(6)
ax.bar(xs, [miss_dist[k] for k in xs], color=c.BLUE, width=0.65)
for x in xs:
    ax.text(x, miss_dist[x] + 0.8, f"{miss_dist[x]}回", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xlabel("3項目の不具合5件のうち、見逃した件数（件）"); ax.set_ylabel("回数（100回のうち）")
ax.set_ylim(0, max(miss_dist.values()) * 1.18)
ax.set_title(f"2つずつの組を全部含むテストを100回作り直す：見逃しは{rebuild['missed_min']}〜{rebuild['missed_max']}件（平均{rebuild['missed_mean']:.2f}件）")
c.save(fig, "a1702_miss_dist.png", SRC)

# ---- 図2：不具合ごとの見逃した割合 ----
fig, ax = plt.subplots(figsize=(8, 4))
names = list(rebuild["per_fault_miss_pct"]); vals = list(rebuild["per_fault_miss_pct"].values())
base_miss = [n in base_res["triples_missed"] for n in names]
ax.barh(range(5), vals, color=[c.ORANGE if b else c.BLUE for b in base_miss])
for k, v in enumerate(vals):
    ax.text(v + 0.8, k, f"{v:.1f}%", va="center", fontsize=9)
ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("100回の作り直しのうち、見逃した回の割合（%）")
ax.set_title("3項目の不具合ごとの見逃し（だいだい色は場の基本のテストで見逃した1件）", fontsize=11.5)
c.save(fig, "a1702_per_fault.png", SRC)

# ---- 図3：不具合の置き方を引き直した1,000組 ----
fig, ax = plt.subplots(figsize=(8, 4))
rd = replace["missed_dist"]
ax.bar(xs, [rd[k] for k in xs], color=c.LIGHT, width=0.65, edgecolor=c.BLUE)
for x in xs:
    ax.text(x, rd[x] + 6, f"{rd[x]}組", ha="center", fontsize=9)
ax.set_ylim(0, max(rd.values()) * 1.18)
ax.set_xticks(xs); ax.set_xlabel("3項目の不具合5件のうち、見逃した件数（件）"); ax.set_ylabel("組の数（1,000組のうち）")
ax.set_title(f"確かめ：場の基本のテスト20件のまま、不具合5件の置き方を引き直す（平均{replace['missed_mean']:.3f}件）", fontsize=11.5)
c.save(fig, "a1702_replace.png", SRC)

print(json.dumps(main, ensure_ascii=False)[:3500])
print(by_n)
print("sec", round(time.time() - t0, 1))
