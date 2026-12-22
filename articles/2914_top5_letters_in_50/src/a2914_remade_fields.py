"""2914 の確かめ：場（2文字の続き方と表）を5通り作り直して、入れかわる文字の数がどれだけ動くかを数える

場の種 291401〜291405、問題の種 291411〜291415、5,000問ずつ。同じ回数の並べ方は [問題の種, 20]。
文字の出る割合（置いた値）と文ごとのくせの大きさは変えない。主な結果（a2914_main.json など）は書き換えない。
"""
import json
import numpy as np
from common import make_field, make_texts, count1, mean_band, share_band, FOLD, KANA46, RES

N, LENS = 5000, (50, 300, 2000)


def main():
    rows = []
    for j in range(1, 6):
        fs, ts = 291400 + j, 291410 + j
        f = make_field(fs); r = f["rate"]; top = np.argsort(-r, kind="stable")[:5]
        X = FOLD[make_texts(f["Q"], N, 2000, ts)]; row = {"field_seed": fs, "text_seed": ts, "table_top5": "".join(KANA46[i] for i in top)}
        for n in LENS:
            C = count1(X[:, :n], 46); o = np.argsort(-(C + np.random.default_rng([ts, 20]).random(C.shape) * .5), 1)[:, :5]
            u = 5 - np.isin(o, top).sum(1); m = mean_band(u)
            row.update({f"changed_{n}": m[0], f"changed_{n}_low": m[1], f"changed_{n}_high": m[2]})
            if n == 50:
                s = share_band(u >= 3); row.update({"same_members_50_pct": 100 * float((u == 0).mean()), "three_or_more_50_pct": 100 * s[0], "three_or_more_50_low": 100 * s[1], "three_or_more_50_high": 100 * s[2]})
        rows.append(row); print(row, flush=True)
    out = {"problems_each": N, "fields": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in ("changed_50", "changed_300", "changed_2000", "same_members_50_pct", "three_or_more_50_pct")}}
    with open(RES / "a2914_remade_fields.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
