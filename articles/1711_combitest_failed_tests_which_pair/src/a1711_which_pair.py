"""1711 組をそろえた少ない件数のテストで落ちたテストから、どの2つの組のせいかを見分けられるのか？
企画76の共通の場（種1701）の基本のテストを使い、場面の乱数は種1711。"""
import json, time, itertools, collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as C
from common import BLUE, ORANGE, GRAY, GREEN, LIGHT, save

T0 = time.time()
SEED = 1711
SRC = "出典：架空のプログラムの設定10項目と、2つずつの値の組352組を1つずつ不具合として置いた場合（作成者が作成、共通の場 seed 1701、場面 seed 1711）"

field = C.make_field()
check = C.field_check(field)
assert check["matches_expected"], check
base = field["base"]
L = C.LEVELS
PAIRS = [((i, a), (j, b)) for i, j in itertools.combinations(range(len(L)), 2) for a in range(L[i]) for b in range(L[j])]
SINGLES = [(i, v) for i in range(len(L)) for v in range(L[i])]
assert len(PAIRS) == 352


def analyze(tests):
    """2つずつの組を1つずつ不具合として置き、落ちたテストの並びが同じになる2つずつの組（候補）の数を数える"""
    fm = np.stack([C.fails(tests, p) for p in PAIRS])
    keys = [m.tobytes() for m in fm]
    cnt = collections.Counter(keys)
    single_keys = collections.Counter(C.fails(tests, s).tobytes() for s in SINGLES)
    nfail = fm.sum(1)
    ncand = np.array([cnt[k] if nf > 0 else 0 for k, nf in zip(keys, nfail)])
    nsingle = np.array([single_keys[k] if nf > 0 else 0 for k, nf in zip(keys, nfail)])
    return fm, nfail, ncand, nsingle


def summary(nfail, ncand):
    det = nfail > 0
    return {"pairs": len(nfail), "detected": int(det.sum()),
            "identified": int(((ncand == 1) & det).sum()),
            "identified_pct": round(100 * float(((ncand == 1) & det).mean()), 2),
            "cand_mean": round(float(ncand[det].mean()), 3), "cand_max": int(ncand.max()),
            "one_fail_pct": round(100 * float((nfail == 1).mean()), 2)}


# ---- 1. 基本のテスト（20件）で、352通りの置き方
fm, nfail, ncand, nsingle = analyze(base)
types = []
for (i, a), (j, b) in PAIRS:
    types.append(f"{L[i]}通り×{L[j]}通り")
rows = []
for k, p in enumerate(PAIRS):
    rows.append({"fault": C.fault_name(p), "type": types[k], "failing_tests": int(nfail[k]),
                 "failing_test_numbers": " ".join(str(x + 1) for x in np.flatnonzero(fm[k])),
                 "candidates": int(ncand[k]), "same_pattern_single_values": int(nsingle[k])})
pl = pd.DataFrame(rows)
base_sum = summary(nfail, ncand)
dist = pl.groupby("candidates").size().rename("placements").reset_index()
dist["pct"] = (100 * dist.placements / len(pl)).round(2)
byf = pl.groupby("failing_tests").agg(placements=("fault", "size"), cand_mean=("candidates", "mean"),
                                       identified=("candidates", lambda x: int((x == 1).sum()))).reset_index()
byf["identified_pct"] = (100 * byf.identified / byf.placements).round(2)
byf["cand_mean"] = byf.cand_mean.round(3)
byt = pl.groupby("type").agg(placements=("fault", "size"), failing_mean=("failing_tests", "mean"), cand_mean=("candidates", "mean"),
                             identified=("candidates", lambda x: int((x == 1).sum()))).reset_index()
byt["identified_pct"] = (100 * byt.identified / byt.placements).round(2)
byt[["failing_mean", "cand_mean"]] = byt[["failing_mean", "cand_mean"]].round(3)

# 例：落ちたテストが1件だけで候補のいちばん多い置き方の、候補の一覧
ex_k = int(pl[(pl.failing_tests == 1)].sort_values(["candidates", "fault"], ascending=[False, True]).index[0])
ex_cands = [C.fault_name(PAIRS[q]) for q in range(len(PAIRS)) if (fm[q] == fm[ex_k]).all()]
# 例2：落ちたテストが2件以上で候補が2つ以上
ex2_k = int(pl[(pl.failing_tests >= 2) & (pl.candidates >= 2)].sort_values(["candidates", "fault"], ascending=[False, True]).index[0])
ex2_cands = [C.fault_name(PAIRS[q]) for q in range(len(PAIRS)) if (fm[q] == fm[ex2_k]).all()]

# ---- 2. 確かめ（場面の乱数 seed 1711）
rng = np.random.default_rng(SEED)
re2 = []
for r in range(100):        # (a) 同じ作り方（2つずつの組をそろえる）で作り直す
    t = C.build_cover(rng)
    _, nf2, nc2, _ = analyze(t)
    re2.append({"rep": r + 1, "tests": len(t), **summary(nf2, nc2)})
re2 = pd.DataFrame(re2)
re3 = []
for r in range(100):        # (b) 3つずつの組をそろえる作り方と、(c) 同じ件数をでたらめに選ぶ
    t3 = C.build_cover(rng, t=3)
    _, nf3, nc3, _ = analyze(t3)
    idx = rng.choice(26244, len(t3), replace=False)
    tr = C.all_combos()[idx]
    _, nfr, ncr, _ = analyze(tr)
    s3, sr = summary(nf3, nc3), summary(nfr, ncr)
    re3.append({"rep": r + 1, "tests": len(t3), "cover3_identified_pct": s3["identified_pct"], "cover3_cand_mean": s3["cand_mean"],
                "cover3_one_fail_pct": s3["one_fail_pct"],
                "random_detected": sr["detected"], "random_identified_pct": sr["identified_pct"], "random_cand_mean": sr["cand_mean"],
                "random_one_fail_pct": sr["one_fail_pct"]})
re3 = pd.DataFrame(re3)
re20 = []
for r in range(100):        # (d) 基本のテストと同じ20件をでたらめに選ぶ
    tr = C.all_combos()[rng.choice(26244, len(base), replace=False)]
    _, nfr, ncr, _ = analyze(tr)
    re20.append({"rep": r + 1, "tests": len(base), **summary(nfr, ncr)})
re20 = pd.DataFrame(re20)


def rng3(s):
    return {"mean": round(float(s.mean()), 3), "min": round(float(s.min()), 3), "max": round(float(s.max()), 3)}


robust = {
    "rebuild_cover2_100": {"tests": rng3(re2.tests), "identified_pct": rng3(re2.identified_pct), "cand_mean": rng3(re2.cand_mean),
                           "one_fail_pct": rng3(re2.one_fail_pct),
                           "base_identified_rank_pct": round(100 * float((re2.identified_pct < base_sum["identified_pct"]).mean()), 1)},
    "cover3_100": {"tests": rng3(re3.tests), "identified_pct": rng3(re3.cover3_identified_pct), "cand_mean": rng3(re3.cover3_cand_mean),
                   "one_fail_pct": rng3(re3.cover3_one_fail_pct)},
    "random_same_n_as_cover3_100": {"detected": rng3(re3.random_detected), "identified_pct": rng3(re3.random_identified_pct),
                                    "cand_mean": rng3(re3.random_cand_mean), "one_fail_pct": rng3(re3.random_one_fail_pct)},
    "random_20_100": {"detected": rng3(re20.detected), "identified_pct": rng3(re20.identified_pct),
                      "cand_mean": rng3(re20.cand_mean), "one_fail_pct": rng3(re20.one_fail_pct)},
}

main = {"field_check": check, "base": base_sum,
        "base_single_values_same_pattern": int((nsingle > 0).sum()),
        "base_one_fail": {"placements": int((nfail == 1).sum()), "identified": int(((nfail == 1) & (ncand == 1)).sum()),
                          "cand_mean": round(float(ncand[nfail == 1].mean()), 3)},
        "base_two_plus_fail": {"placements": int((nfail >= 2).sum()), "identified": int(((nfail >= 2) & (ncand == 1)).sum()),
                               "cand_mean": round(float(ncand[nfail >= 2].mean()), 3)},
        "example_one_fail": {"fault": C.fault_name(PAIRS[ex_k]), "failing_tests": pl.loc[ex_k, "failing_test_numbers"],
                             "candidates": ex_cands},
        "example_two_plus": {"fault": C.fault_name(PAIRS[ex2_k]), "failing_tests": pl.loc[ex2_k, "failing_test_numbers"],
                             "candidates": ex2_cands},
        "robust": robust}

pl.to_csv(C.DATA / "placements_352.csv", index=False, encoding="utf-8")
pd.DataFrame(base + 1, columns=[f"item{i + 1}" for i in range(10)]).rename_axis("test").rename(index=lambda x: x + 1).to_csv(
    C.DATA / "base_tests.csv", encoding="utf-8")
dist.to_csv(C.RES / "candidates_dist.csv", index=False, encoding="utf-8")
byf.to_csv(C.RES / "by_failing_tests.csv", index=False, encoding="utf-8")
byt.to_csv(C.RES / "by_pair_type.csv", index=False, encoding="utf-8")
re2.to_csv(C.RES / "rebuild_cover2.csv", index=False, encoding="utf-8")
re3.to_csv(C.RES / "cover3_vs_random.csv", index=False, encoding="utf-8")
re20.to_csv(C.RES / "random_20.csv", index=False, encoding="utf-8")
with open(C.RES / "a1711_main.json", "w", encoding="utf-8") as fp:
    json.dump(main, fp, ensure_ascii=False, indent=1)

# ---- 図1：候補の数の分布（352通り）
fig, ax = plt.subplots(figsize=(8.5, 4.2))
one = pl[pl.failing_tests == 1].groupby("candidates").size()
two = pl[pl.failing_tests >= 2].groupby("candidates").size()
xs = np.arange(1, int(pl.candidates.max()) + 1)
y2 = np.array([two.get(x, 0) for x in xs]); y1 = np.array([one.get(x, 0) for x in xs])
ax.bar(xs, y2, color=BLUE, label="落ちたテストが2件以上")
ax.bar(xs, y1, bottom=y2, color=ORANGE, label="落ちたテストが1件だけ")
for x, a, b in zip(xs, y2, y1):
    ax.text(x, a + b, f"{a + b}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(xs); ax.set_xlabel("候補の数（落ちた・通ったの並びが同じになる2つずつの組。本当の組を含む）")
ax.set_ylabel("置き方の数（352通りのうち）"); ax.set_ylim(0, (y1 + y2).max() * 1.15); ax.legend(frameon=False)
ax.set_title(f"基本のテスト20件で1つに絞れたのは352通りのうち{base_sum['identified']}通り（{base_sum['identified_pct']}%）", fontsize=11.5)
save(fig, "a1711_candidates_dist.png", SRC, y=-0.05)

# ---- 図2：落ちたテストの件数ごとの、1つに絞れた割合
fig, ax = plt.subplots(figsize=(8, 4.2))
b = ax.bar(byf.failing_tests.astype(str), byf.identified_pct, color=BLUE)
for r, v, n in zip(b, byf.identified_pct, byf.placements):
    ax.text(r.get_x() + r.get_width() / 2, v, f"{v:g}%\n({n}通り)", ha="center", va="bottom", fontsize=8.5)
ax.set_ylim(0, 115); ax.set_xlabel("落ちたテストの件数"); ax.set_ylabel("1つに絞れた割合（%）")
ax.set_title("落ちたテストが1件だけだと、ほとんど1つに絞れなかった", fontsize=12)
save(fig, "a1711_by_failing_tests.png", SRC, y=-0.05)

# ---- 図3：作り方を変える（1つに絞れた割合。100回の平均と最小・最大）
R = robust
labels = ["基本のテスト\n（20件）", "20件を\nでたらめに選ぶ", f"2つずつをそろえて\n作り直す（平均{R['rebuild_cover2_100']['tests']['mean']:g}件）",
          f"3つずつを\nそろえる（平均{R['cover3_100']['tests']['mean']:g}件）", "3つずつと同じ件数を\nでたらめに選ぶ"]
keys = [None, "random_20_100", "rebuild_cover2_100", "cover3_100", "random_same_n_as_cover3_100"]
means = [base_sum["identified_pct"]] + [R[k]["identified_pct"]["mean"] for k in keys[1:]]
lo = [means[0]] + [R[k]["identified_pct"]["min"] for k in keys[1:]]
hi = [means[0]] + [R[k]["identified_pct"]["max"] for k in keys[1:]]
fig, ax = plt.subplots(figsize=(10, 4.4))
bb = ax.bar(range(5), means, color=[BLUE, GRAY, LIGHT, GREEN, GRAY])
ax.errorbar(range(1, 5), means[1:], yerr=[np.array(means[1:]) - np.array(lo[1:]), np.array(hi[1:]) - np.array(means[1:])],
            fmt="none", ecolor="#333333", capsize=5)
for r, v in zip(bb, means):
    ax.text(r.get_x() + r.get_width() * 0.62, v + 1, f"{v:g}%", ha="left", va="bottom", fontsize=9)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylim(0, 115)
ax.set_ylabel("1つに絞れた割合（%、352通りのうち）")
ax.set_title("1つに絞れた割合は、作り方より件数で大きく動いた", fontsize=12)
save(fig, "a1711_designs.png", SRC + "\n棒は100回の平均、線は最小〜最大（基本のテストは1つ）", y=-0.05)

print(json.dumps({k: main[k] for k in main if k != "field_check"}, ensure_ascii=False, indent=1))
print(dist.to_string()); print(byf.to_string()); print(byt.to_string())
print(f"{time.time() - T0:.1f}秒")
