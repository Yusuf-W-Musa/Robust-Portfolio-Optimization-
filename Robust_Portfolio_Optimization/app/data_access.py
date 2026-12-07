"""Read-only access to the frozen project data and notebook outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'outputs' / 'tables'
STRATEGIES = ['Equal weight','Markowitz','Robust box','Robust ellipsoid','Market']

def read_table(name, index_col=0, dates=False):
    return pd.read_csv(TABLES / f'{name}.csv', index_col=index_col, parse_dates=dates)

def load_project():
    returns=pd.read_csv(ROOT/'data/processed/industry_returns_daily.csv',index_col='Date',parse_dates=True)
    factors=pd.read_csv(ROOT/'data/processed/factor_returns_daily.csv',index_col='Date',parse_dates=True)
    names=pd.read_csv(ROOT/'data/processed/industry_names.csv').set_index('industry_code').industry_name
    if (returns.shape[1]!=49 or not returns.index.equals(factors.index) or not returns.index.is_unique
        or not returns.index.is_monotonic_increasing or not np.isfinite(returns.to_numpy()).all()
        or not np.isfinite(factors.to_numpy()).all() or not set(returns.columns)<=set(names.index)):
        raise ValueError('Frozen data failed app integrity checks. Re-run notebook data audit.')
    manifest=json.loads((ROOT/'outputs/run_manifest.json').read_text())
    integer=json.loads((ROOT/'outputs/integer_extension_manifest.json').read_text())
    net=read_table('test_net_returns',dates=True)
    perf=read_table('test_performance')
    if not set(STRATEGIES)<=set(net.columns) or not set(STRATEGIES)<=set(perf.index) or not net.index.is_unique or not np.isfinite(net.to_numpy()).all():
        raise ValueError('Saved backtest outputs failed integrity checks')
    return returns,factors,names,manifest,integer,net,perf

def wealth_drawdown(net):
    wealth=(1+net).cumprod()*100
    dd=wealth/wealth.cummax().clip(lower=100)-1
    return wealth,dd

def allocation_table(capital, w, names, p, engine):
    df=engine.allocate_capital(capital,pd.Series(w,index=names.index))
    df.insert(0,'Industry',names.reindex(df.index))
    df['Estimated annual mean']=pd.Series(p.mu,index=names.index).reindex(df.index)
    df['Estimated annual volatility']=pd.Series(np.sqrt(np.diag(p.cov)),index=names.index).reindex(df.index)
    return df.rename_axis('Code').reset_index()
