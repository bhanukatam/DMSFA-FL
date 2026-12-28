#!/usr/bin/env python3
"""E2 validation-only plots. Reads the run's output CSV; no test data access."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def make_figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)
    data=pd.read_csv(out/'final_validation_summary.csv')
    if not (out/'RUN_COMPLETE.txt').exists():
        raise RuntimeError('This run is incomplete; graphs suppressed.')
    names=data['method'].tolist()
    charts=[
        ('global_union_macro_f1','Validation Macro-F1 (global union mask)','Macro-F1',
         'e2_macro_f1_vs_method.png'),
        ('feature_selection_wall_seconds','Feature selection wall time (training-only)',
         'Seconds','e2_selection_seconds_vs_method.png'),
        ('mean_client_features','Features selected per client',
         'Average number of features','e2_mean_features_vs_method.png'),
        ('inference_latency_ms_per_sample','Batched global inference latency (process)',
         'Milliseconds per sample','e2_inference_latency_vs_method.png')]
    for col,title,ylabel,filename in charts:
        vals=pd.to_numeric(data[col],errors='coerce')
        fig,ax=plt.subplots(figsize=(10.5,5.5))
        bars=ax.bar(range(len(names)),vals)
        ax.set_xticks(range(len(names)),names,rotation=26,ha='right',fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        for i,v in enumerate(vals):
            if pd.notna(v):
                ax.annotate(f'{v:.4f}' if col=='global_union_macro_f1' else f'{v:.2f}',
                            xy=(i,v),xytext=(0,4),textcoords='offset points',
                            ha='center',fontsize=8)
        ax.margins(y=.15)
        fig.text(.02,.01,'Exploratory validation only · single seed · virtual-resource model · not final test',
                fontsize=8,alpha=.7)
        fig.tight_layout(rect=(0,.035,1,1))
        fig.savefig(out/filename,dpi=160)
        plt.close(fig)
    print('E2 figures written to',out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',required=True)
    args=p.parse_args()
    make_figures(args.results)

if __name__=='__main__':main()
