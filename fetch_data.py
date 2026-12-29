"""Retrieve a published dataset and persist only the approved non-personal fields."""
import io, hashlib, urllib.request, pandas as pd
from train import RENAME, ROOT
URL="https://raw.githubusercontent.com/Rabe3aa/DataCo-Supply-Chain/master/DataCoSupplyChainDataset.csv"
OFFICIAL_SHA256="fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6"
def main():
    with urllib.request.urlopen(URL,timeout=120) as f: raw=f.read()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=OFFICIAL_SHA256 and hashlib.sha256(raw.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()!=OFFICIAL_SHA256:
        raise SystemExit(f"Published file checksum differs ({digest}); obtain official CSV from https://data.mendeley.com/datasets/8gx2fvg2k6/5 and use the approved column allowlist.")
    df=pd.read_csv(io.BytesIO(raw),encoding="latin-1",usecols=list(RENAME))
    del raw
    df.to_csv(ROOT/"data_filtered.csv",index=False)
    print(f"Verified SHA256 (with CRLF normalization if needed); retained {len(df):,} rows and {len(df.columns)} allowed columns.")
if __name__=="__main__":main()
