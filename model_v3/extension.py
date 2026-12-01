"""Score the frozen quote-only model on newly available origins beyond Oct 20."""
import json
import pandas as pd
import numpy as np

from model_v2.download_reference import EIA_FILE
from .quotes_only import design, read
from .train import OUT, infer
from .sources import RAW


def main():
    original = read(OUT/"origin_snapshot.csv")
    eia = pd.read_excel(EIA_FILE,sheet_name="Data 1",header=2,index_col=0).iloc[:,0].dropna()
    extra = eia.loc[(eia.index>original.index.max()) & (eia.index<="2026-11-24")]
    spot = pd.concat([original.wti_raw,extra])
    cl = read(RAW/"yahoo_cl_futures.csv").close.reindex(spot.index)
    risk = read(RAW/"yahoo_oil_risk.csv").reindex(spot.index).ffill(limit=2)
    macro = read(RAW/"v3_macro.csv").reindex(spot.index).ffill(limit=2)
    energy = read(RAW/"yahoo_energy_markets.csv").reindex(spot.index)
    q = design(original,cl,risk,energy,macro)
    old = read(OUT/"quote_inputs.csv")
    np.testing.assert_allclose(q.loc[old.index],old,atol=1e-8,equal_nan=True)
    p = pd.DataFrame({"wti_raw":spot,"wti_target":spot.shift(-20),"market":cl,
                      "target_date":spot.index.to_series().shift(-20)}).loc[extra.index].dropna()
    state = json.loads((OUT/"quote_weights.json").read_text())["frozen"]
    p["quotes_only"] = infer(state,p.market,q.loc[p.index])
    p.index.name="date"
    p.to_csv(OUT/"extension.csv")
    q.loc[p.index].to_csv(OUT/"extension_inputs.csv",index_label="date")
    print(p.round(2))


if __name__ == "__main__":
    main()
