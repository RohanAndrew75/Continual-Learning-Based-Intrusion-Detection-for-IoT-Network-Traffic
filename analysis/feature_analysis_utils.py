"""Memory-bounded helpers for the Feature Analysis Streamlit application."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

def load_top30(path: str | Path) -> list[str]:
    """Load the ordered project list; never recompute feature selection."""
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data,list) or not all(isinstance(x,str) for x in data): raise ValueError("Top30 JSON must be an ordered list of feature names.")
    return data
def csv_columns(path: str | Path) -> list[str]: return pd.read_csv(path,nrows=0).columns.tolist()
def bounded_stratified_sample(csv_path: str | Path, columns: Sequence[str], target: str, cap: int, chunksize: int, seed: int):
    """Streaming priority-reservoir sample; retains at most cap rows per class."""
    use=list(dict.fromkeys([*columns,target])); missing=[x for x in use if x not in csv_columns(csv_path)]
    if missing: raise ValueError("Columns absent from CSV: "+", ".join(missing))
    rng=np.random.default_rng(seed); reservoirs={}; rows=chunks=0
    for chunk in pd.read_csv(csv_path,usecols=use,chunksize=chunksize,low_memory=False):
        chunks+=1; rows+=len(chunk); chunk=chunk.dropna(subset=[target]).copy(); chunk["__priority"]=rng.random(len(chunk))
        for label, group in chunk.groupby(target,sort=False,dropna=False):
            key=str(label); combined=pd.concat([reservoirs.get(key,pd.DataFrame()),group],ignore_index=True)
            reservoirs[key]=combined.nsmallest(cap,"__priority")
    sample=pd.concat(reservoirs.values(),ignore_index=True) if reservoirs else pd.DataFrame(columns=use)
    return sample.drop(columns="__priority",errors="ignore"), {"rows_scanned":rows,"chunks_read":chunks,"sampled_rows":len(sample),"classes_sampled":len(reservoirs),"cap_per_class":cap}
def numeric_frame(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    data=frame.loc[:,list(features)].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    return data.fillna(data.median(numeric_only=True)).fillna(0.0)
def high_correlation_pairs(correlation: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows=[]; names=list(correlation.columns)
    for i,left in enumerate(names):
        for right in names[i+1:]:
            value=correlation.loc[left,right]
            if pd.notna(value) and abs(value)>=threshold: rows.append({"Feature A":left,"Feature B":right,"Pearson r":float(value),"|r|":abs(float(value))})
    return pd.DataFrame(rows).sort_values("|r|",ascending=False) if rows else pd.DataFrame(columns=["Feature A","Feature B","Pearson r","|r|"])
