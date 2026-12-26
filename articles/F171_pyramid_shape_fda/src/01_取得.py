"""01 取得：国勢調査の不詳補完値（年齢各歳・男女・市区町村）を CSV にまとめる。

使う表（e-Stat、どちらも Excel、各16MB前後）
- 令和7年国勢調査 参考表：不詳補完値 人口等基本集計 第2-5表
  「男女、年齢（各歳）、国籍総数か日本人別人口、平均年齢及び年齢中位数－全国、都道府県、市区町村（2000年（平成12年）市区町村含む）」
  statInfId=000040506657（2025年）
- 同 令和2年国勢調査に関する不詳補完値（遡及集計） 同じ表 statInfId=000040317624（2020年）

2026-12-27 に手元の PC で2つの Excel を取り、国籍総数の行（「2000年市区町村」の行＝地域識別コード 9 は除く）を
data/census_age_single_2020_2025.csv に書き出した。手元で作り直すときは、上の2ファイルを
data/raw/ に w2025.xlsx・w2020.xlsx の名前で置いてこのスクリプトを実行する
（https://www.e-stat.go.jp/stat-search/file-download?statInfId=<id>&fileKind=0）。

前の版（2015・2020年、令和2年の不詳補完結果）の取り方は、このファイルの git の履歴にある。
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "census_age_single_2020_2025.csv"

if OUT.exists() and not (RAW / "w2025.xlsx").exists():
    print("data/census_age_single_2020_2025.csv をそのまま使います")
else:
    rows = []
    for y in (2025, 2020):
        a = pd.read_excel(RAW / f"w{y}.xlsx", header=None, dtype=object).fillna("")
        hr = a.index[a.apply(lambda r: r.astype(str).str.startswith("001_0歳").any(), axis=1)][0]
        lab = a.index[(a.index > hr) & a.apply(lambda r: r.astype(str).str.contains("地域識別コード").any(), axis=1)][0]
        h = list(a.loc[hr])
        i0, i1 = h.index("000_総数"), h.index("101_100歳以上")
        for _, r in a.loc[lab + 1:].iterrows():
            # 列：0 国籍、1 男女、2 地域識別コード、3〜5 2000年の地域、6 その年の都道府県、7 その年の地域コード、8 地域名
            if r[0] != "0_国籍総数" or str(r[2]) == "9":  # 9 は2000年の旧市区町村
                continue
            vals = [0 if v in ("-", "") else int(v) for v in r[i0:i1 + 1]]
            rows.append([y, str(r[2]), str(r[1]).split("_")[0], str(r[7]), str(r[8]).split("_", 1)[1], *vals])
    cols = ["year", "level", "sex", "code", "name"] + [f"{i:03d}" for i in range(0, 102)]
    pd.DataFrame(rows, columns=cols).to_csv(OUT, index=False)
    print("wrote", OUT)
