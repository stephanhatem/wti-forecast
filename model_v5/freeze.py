"""Freeze the existing defensible v3 selection and v4 risk overlay."""
import hashlib
import json
from pathlib import Path
from .download_eia import OUT


def main():
    root=OUT.parent
    previous=json.loads((root/"model_v3/weights.json").read_text())
    if previous["winner"]!="market":
        raise RuntimeError("Unexpected v3 predeclared selection")
    interval=json.loads((root/"model_v4/fixed_scale.json").read_text())
    config=dict(point="Yahoo CL=F close",selection="v3 development selected market",
                status="conditional: v5 first-release EIA comparison unavailable",
                interval="v4 frozen implied volatility scaled empirical 80%",
                interval_quantiles=interval["quantiles"],interval_last_label=interval["last_label"],
                interval_state_sha256=hashlib.sha256((root/"model_v4/fixed_scale.json").read_bytes()).hexdigest(),
                prospective_claims="none; forecasts must be recorded before outcome")
    path=OUT/"final_config.json"
    if path.exists() and json.loads(path.read_text())!=config:
        raise RuntimeError("A different frozen configuration exists")
    path.write_text(json.dumps(config,indent=2)+"\n")
    print(json.dumps(config,indent=2))


if __name__=="__main__":
    main()
