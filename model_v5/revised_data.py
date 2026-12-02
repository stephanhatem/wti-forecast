"""Exploratory reconstructed weekly history. Current-vintage EIA values may be revised."""
import pandas as pd
from src.data import estimate_release_dates
from .download_eia import OUT

def main():
    path="data/PET_SUM_SNDW_DCUS_NUS_W.xls"
    spec={"Data 1":{"Weekly U.S. Field Production of Crude Oil":"production"},
          "Data 2":{"Weekly U.S. Refiner Net Input of Crude Oil":"refinery"},
          "Data 6":{"Weekly U.S. Ending Stocks excluding SPR of Crude Oil":"crude_stock",
                    "Weekly U.S. Ending Stocks of Total Gasoline":"gasoline_stock",
                    "Weekly U.S. Ending Stocks of Distillate Fuel Oil":"distillate_stock"},
          "Data 8":{"Weekly U.S. Imports of Crude Oil":"imports"},
          "Data 9":{"Weekly U.S. Exports of Crude Oil":"exports"}}
    series=[]
    for sheet,keys in spec.items():
        f=pd.read_excel(path,sheet_name=sheet,header=2,index_col=0)
        for prefix,name in keys.items():
            match=[c for c in f if str(c).strip().startswith(prefix) and
                   str(c).strip().removeprefix(prefix).lstrip().startswith("(")]
            if len(match)!=1:
                raise ValueError(f"Ambiguous series {prefix}: {match}")
            s=f[match[0]].rename(name)
            if name.endswith("_stock"): s=s/1000
            series.append(s)
    f=pd.concat(series,axis=1).sort_index()
    f.index=pd.DatetimeIndex(f.index)
    f.insert(0,"release",estimate_release_dates(f.index))
    f.to_csv(OUT/"revised_reports.csv",index=False)
    print(f.notna().sum())


if __name__=="__main__":
    main()
