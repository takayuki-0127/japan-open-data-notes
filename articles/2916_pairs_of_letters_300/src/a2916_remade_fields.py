"""2916 の確かめ：場（2文字の続き方と表）を5通り作り直して、①から②への上がり幅がどれだけ動くかを数える

場の種 291601〜291605、問題の種 291611〜291615、500問ずつ（主な場は2,000問）。300文字、解き方②は揺さぶり30回。
文字の出る割合（置いた値）と文ごとのくせの大きさは変えない。主な結果（a2916_main.json など）は書き換えない。
"""
import json
import numpy as np
from common import make_field, make_texts, run_pair, run_rank, mean_band, share_band, FOLD, RATE71, RES

N, LEN = 500, 300


def main():
    rows = []
    for j in range(1, 6):
        fs, ts = 291600 + j, 291610 + j
        f = make_field(fs); Q = f["Q"]; X = FOLD[make_texts(Q, N, LEN, ts)]
        a, b = run_pair(X, f["rate"], f["L"], ts)["token"], run_rank(X, f["rate"], ts)["token"]
        row = {"field_seed": fs, "text_seed": ts, "pair_info_bits": float((Q * np.log2(Q / np.outer(RATE71, RATE71))).sum())}
        for k, v in (("rank_pct", mean_band(b)), ("pair_pct", mean_band(a)), ("gain_points", mean_band(a - b)), ("pair_lower_pct", share_band(a < b))):
            row.update({k: 100 * v[0], k + "_low": 100 * v[1], k + "_high": 100 * v[2]})
        rows.append(row); print(row, flush=True)
    keys = ("rank_pct", "pair_pct", "gain_points", "pair_lower_pct", "pair_info_bits")
    out = {"problems_each": N, "letters": LEN, "fields": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in keys}}
    with open(RES / "a2916_remade_fields.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
