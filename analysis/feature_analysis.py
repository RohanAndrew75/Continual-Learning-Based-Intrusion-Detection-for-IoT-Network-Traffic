"""Interactive, bounded-sample exploration of Phase 2 Top30 NIDS features."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.feature_analysis_utils import (
    bounded_stratified_sample,
    high_correlation_pairs,
    load_top30,
    numeric_frame
)

def style(): plt.rcParams.update({"axes.facecolor":"#0d1b2b","figure.facecolor":"#0d1b2b","axes.labelcolor":"#dce8f4","xtick.color":"#b8cad9","ytick.color":"#b8cad9","text.color":"#eaf6ff"})
def main():
    st.set_page_config(page_title="NIDS LAB | Feature Analysis",page_icon="📊",layout="wide"); st.title("Feature Analysis")
    st.caption("Bounded-sample exploration of the existing Top30 selection. The feature list is never recomputed or replaced.")
    json_path=st.sidebar.text_input("Top30 JSON","src/datasets/top_30_features.json"); csv=st.sidebar.text_input("NF-UQ-NIDS-v2 CSV path",""); target=st.sidebar.text_input("Target column","label")
    cap=st.sidebar.number_input("Maximum rows per class",100,200000,5000,100); chunksize=st.sidebar.number_input("CSV chunk size",1000,1000000,100000,1000); seed=st.sidebar.number_input("Random seed",0,2147483647,42)
    try: features=load_top30(ROOT/json_path)
    except Exception as error: st.error(f"Cannot load Top30 file: {error}"); return
    st.subheader("Top30 Feature Overview"); search=st.text_input("Search ordered features"); rows=[(i+1,x) for i,x in enumerate(features) if search.lower() in x.lower()]
    st.dataframe(pd.DataFrame(rows,columns=["Order","Feature"]),hide_index=True,use_container_width=True); st.caption("The ordering above comes directly from the project JSON.")
    if not csv: st.info("Enter a CSV path in the sidebar to enable sample-based analysis."); return
    if not Path(csv).exists(): st.error("CSV path does not exist."); return
    if st.button("Load bounded analysis sample",type="primary"):
        try:
            with st.spinner("Streaming a bounded, reproducible sample…"): frame,details=bounded_stratified_sample(csv,features,target,int(cap),int(chunksize),int(seed))
            st.session_state.fa_frame=frame; st.session_state.fa_details=details
        except Exception as error: st.error(f"Sampling failed: {error}")
    if "fa_frame" not in st.session_state: return
    frame=st.session_state.fa_frame; details=st.session_state.fa_details
    st.warning(f"Sample-based analysis: {details['sampled_rows']:,} retained rows from {details['rows_scanned']:,} scanned across {details['chunks_read']:,} chunks; cap {details['cap_per_class']:,}/class, seed {seed}. These are not full-dataset statistics.")
    available=[x for x in features if x in frame.columns]; values=numeric_frame(frame,available); style(); corr_tab,dist_tab,class_tab=st.tabs(["Correlation","Distributions","Class comparison"])
    with corr_tab:
        corr=values.corr(method="pearson"); fig,ax=plt.subplots(figsize=(12,10)); image=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm"); ax.set_xticks(range(len(available)),available,rotation=90,fontsize=7); ax.set_yticks(range(len(available)),available,fontsize=7); fig.colorbar(image,ax=ax,label="Pearson r"); fig.tight_layout(); st.pyplot(fig,clear_figure=True)
        threshold=st.slider("High-correlation threshold |r|",.5,1.0,.9,.01); st.dataframe(high_correlation_pairs(corr,threshold),hide_index=True,use_container_width=True)
        x=st.selectbox("Relationship X",available); y=st.selectbox("Relationship Y",available,index=min(1,len(available)-1)); fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(values[x],values[y],c=pd.factorize(frame[target].astype(str))[0],cmap="viridis",alpha=.35,s=10); ax.set(xlabel=x,ylabel=y,title=f"{x} vs {y} (sample)"); fig.tight_layout(); st.pyplot(fig,clear_figure=True)
    with dist_tab:
        feature=st.selectbox("Feature for distribution",available,key="distribution"); labels=sorted(frame[target].astype(str).unique()); selected=st.multiselect("Classes to compare",labels,default=labels[:2]); bins=st.slider("Histogram bins",10,100,40); fig,ax=plt.subplots(figsize=(9,5))
        for label in selected: ax.hist(values.loc[frame[target].astype(str)==label,feature],bins=bins,density=True,alpha=.45,label=label)
        ax.set(title=f"Feature distribution: {feature}",xlabel=feature,ylabel="Density"); ax.legend(); fig.tight_layout(); st.pyplot(fig,clear_figure=True)
    with class_tab:
        labels=sorted(frame[target].astype(str).unique()); benign_default="Benign" if "Benign" in labels else labels[0]; benign=st.selectbox("Reference class",labels,index=labels.index(benign_default)); attacks=[x for x in labels if x!=benign]; attack_default="Infilteration" if "Infilteration" in attacks else attacks[0]; attack=st.selectbox("Attack class",attacks,index=attacks.index(attack_default)); feature=st.selectbox("Comparison feature",available,key="box")
        fig,ax=plt.subplots(figsize=(8,5)); groups=[values.loc[frame[target].astype(str)==name,feature].dropna() for name in [benign,attack]]; ax.boxplot(groups,labels=[benign,attack],showfliers=False); ax.set(title=f"{feature}: {benign} vs {attack} (sample)",ylabel=feature); fig.tight_layout(); st.pyplot(fig,clear_figure=True)
        st.caption("Use this view to investigate overlap, including Benign versus Infilteration. It is sample-dependent.")
if __name__=="__main__": main()
