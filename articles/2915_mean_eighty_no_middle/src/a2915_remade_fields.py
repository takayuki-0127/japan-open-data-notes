"""2915 の確かめ：場（2文字の続き方と表）を5通り作り直して、1問ごとの分かれ方がどれだけ動くかを数える

場の種 291501〜291505、問題の種 291511〜291515、400問ずつ（主な場は1,000問）。1,500文字、解き方②（揺さぶり30回）。
文字の出る割合（置いた値）と文ごとのくせの大きさは変えない。主な結果（a2915_main.json など）は書き換えない。
"""
import json
import numpy as np
from common import make_field, make_texts, run_pair, count2, pair_score, mean_band, share_band, ratio_band, FOLD, RATE71, RES

N, LEN = 400, 1500


def main():
    rows = []
    for j in range(1, 6):
        fs, ts = 291500 + j, 291510 + j
        f = make_field(fs); Q, L = f["Q"], f["L"]; X = FOLD[make_texts(Q, N, LEN, ts)]
        a = run_pair(X, f["rate"], L, ts); t, full = a["token"], a["full"]; half = t < .5; wrong = np.rint((1 - t) * LEN)
        c2 = count2(X, 46); st, sg = pair_score(c2, L, np.tile(np.arange(46), (N, 1))), pair_score(c2, L, a["guess"])
        row = {"field_seed": fs, "text_seed": ts, "pair_info_bits": float((Q * np.log2(Q / np.outer(RATE71, RATE71))).sum())}
        for k, v in (("mean_pct", mean_band(t)), ("full_pct", share_band(full)), ("below_half_pct", share_band(half)), ("middle_70_90_pct", share_band((t >= .7) & (t < .9))),
                     ("at_least_90_pct", share_band(t >= .9)), ("wrong_letters_in_below_half_pct", ratio_band(wrong * half, wrong))):
            row.update({k: 100 * v[0], k + "_low": 100 * v[1], k + "_high": 100 * v[2]})
        row.update({"middle_70_90_problems": int(((t >= .7) & (t < .9)).sum()), "below_half_problems": int(half.sum()), "below_half_true_higher_problems": int((half & (st > sg)).sum())})
        rows.append(row); print(row, flush=True)
    keys = ("mean_pct", "full_pct", "below_half_pct", "middle_70_90_pct", "at_least_90_pct", "wrong_letters_in_below_half_pct", "pair_info_bits")
    out = {"problems_each": N, "letters": LEN, "fields": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in keys}}
    with open(RES / "a2915_remade_fields.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
