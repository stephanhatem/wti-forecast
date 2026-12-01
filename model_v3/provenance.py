"""Record source snapshots, pinned LM files and the reference Python environment."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from .sources import RAW, LOCAL, MODEL, REV
from .train import OUT


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    packages = ["numpy","pandas","torch","scipy","scikit-learn","matplotlib","xlrd",
                "yfinance","requests","transformers","tokenizers","safetensors","huggingface-hub"]
    manifest = dict(python=platform.python_version(),packages={p:version(p) for p in packages},
                    language_model=MODEL,revision=REV)
    inputs = [OUT/"origin_snapshot.csv",OUT/"quote_inputs.csv",OUT/"extension_inputs.csv",
              *[RAW/n for n in ["v3_macro.csv","yahoo_energy_markets.csv","yahoo_oil_risk.csv",
                               "yahoo_cl_futures.csv","eia_wti_reference.xls"]], *sorted(LOCAL.glob("*"))]
    manifest["sha256"] = {str(p.relative_to(OUT.parent)).replace("\\","/"):digest(p) for p in inputs if p.is_file()}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
