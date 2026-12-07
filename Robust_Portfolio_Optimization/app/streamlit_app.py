"""DAMO600 Group 8 — interactive research decision-support application."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import engine as e
from data_access import load_project, read_table, wealth_drawdown, allocation_table, STRATEGIES, ROOT

st.set_page_config(page_title='Robust Portfolio Lab | Group 8',page_icon='📊',layout='wide')
COLORS={'Equal weight':'#94a3b8','Markowitz':'#4f83e5','Robust box':'#d6a345','Robust ellipsoid':'#19a89c','Market':'#a18af0'}

@st.cache_data(show_spinner=False)
def data(): return load_project()
try:
    R,F,names,manifest,integer,net,perf=data()
except Exception as exc:
    st.error(f'Unable to load project files: {exc}'); st.stop()
names=names.reindex(R.columns)

def heading(title, sub):
    st.title(title); st.caption(sub)

def chart(fig, height=410):
    fig.update_layout(height=height, margin=dict(l=12,r=18,t=45,b=14), legend_title_text='', font=dict(size=13), hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig, use_container_width=True)

CRISES = [('2000-01-01','2002-12-31','Dot-com'),('2007-01-01','2009-12-31','Financial crisis'),('2020-01-01','2020-12-31','2020'),('2022-01-01','2022-12-31','2022')]

def line(frame, y, percent=False, log=False, crises=False, end_labels=False):
    fig=px.line(frame,x=frame.index,y=list(frame.columns),color_discrete_map=COLORS,labels={'value':y,'variable':'Series','x':'Date'})
    fig.update_layout(hovermode='x unified')
    if percent: fig.update_yaxes(tickformat='.0%')
    if log: fig.update_yaxes(type='log')
    if crises:
        for start,end,label in CRISES:
            a=max(pd.Timestamp(start),frame.index.min()); b=min(pd.Timestamp(end),frame.index.max())
            if a<b: fig.add_vrect(x0=a,x1=b,fillcolor='#94a3b8',opacity=.12,line_width=0,layer='below')
    if end_labels:
        # Endpoint values are placed in the legend to avoid overlapping labels.
        for trace in fig.data:
            name=trace.name; trace.name=f'{name} · {frame[name].iloc[-1]:,.1f}'
    chart(fig)

def show_table(frame, percentages=(), decimals=(), hide_index=False, currency=(), precision=None, best=None):
    # Numeric cells remain numeric, so interactive sorting is meaningful.
    formats={c:'{:.2%}' for c in percentages}
    formats.update({c:'{:.4f}' for c in decimals})
    formats.update({c:'${:,.2f}' for c in currency})
    formats.update(precision or {})
    sty=frame.style.format(formats,na_rep='—')
    if best:
        for col,direction in best.items():
            if col not in frame: continue
            value=frame[col].min() if direction=='min' else frame[col].max()
            sty=sty.apply(lambda v, value=value: ['background-color: #146b60; color: white; font-weight: bold' if pd.notna(x) and np.isclose(x,value,rtol=1e-9,atol=1e-10) else '' for x in v],subset=[col])
    st.dataframe(sty,use_container_width=True,hide_index=hide_index)

st.sidebar.markdown('### Group 8 | DAMO600 - Prescriptive Analytics')
st.sidebar.caption('Robust Portfolio Lab · research prototype')
page=st.sidebar.radio('Workspace',['Research overview','Market intelligence','Portfolio optimizer','Stress & sensitivity','Methods & governance'])
st.sidebar.divider()
st.sidebar.caption(f'Historical sample: {R.index.min():%Y}–{R.index.max():%Y} · {len(R):,} sessions · {R.shape[1]} industries')
st.sidebar.caption(f'Saved research solver: {manifest["backend"].title()} · Available default solver: {e.BACKEND.title()}')
st.sidebar.caption('Each accepted portfolio displays its actual solver and certificate.')
st.sidebar.info('Historical research portfolios; not directly tradable securities. No live prices or execution.')
st.sidebar.divider()

st.sidebar.markdown(
    '<div style="height: 100px;"></div>',
    unsafe_allow_html=True
)

st.sidebar.caption("Master of Data Analytics")
st.sidebar.caption("University of Niagara Falls Canada")
st.sidebar.caption("December 2026")

if page=='Research overview':
    heading('Robust Portfolio Lab','Empirical analysis of US industry portfolios | 1980–2025')
    st.markdown('**Research question:** Does accounting for expected-return estimation uncertainty improve portfolio decisions relative to traditional mean–variance optimization?')
    a,b,c,d=st.columns(4)
    a.metric('Industry portfolios',R.shape[1]); b.metric('Daily observations',f'{len(R):,}')
    c.metric('Test decisions per strategy',len(read_table('markowitz_weights')))
    d.metric('Historical solver','Gurobi' if manifest['backend']=='gurobi' else manifest['backend'])
    st.subheader('Out-of-sample strategy comparison · 2000–2025')
    fields=['CAGR','annual_vol','Sharpe','max_drawdown','annual_turnover','mean_effective_industries']
    show_table(perf[fields].rename(columns={'annual_vol':'Volatility','max_drawdown':'Max drawdown','annual_turnover':'Turnover','mean_effective_industries':'Effective industries'}),['CAGR','Volatility','Max drawdown','Turnover'],['Sharpe'],precision={'Effective industries':'{:.2f}'},best={'CAGR':'max','Volatility':'min','Sharpe':'max','Max drawdown':'max','Turnover':'min','Effective industries':'max'})
    choices=st.multiselect('Strategies to display',STRATEGIES,default=STRATEGIES,key='overview_strats')
    if choices:
        w,dd=wealth_drawdown(net[choices]); st.subheader('Growth of an initial index of 100')
        scale=st.radio('Wealth axis',['Linear','Logarithmic'],horizontal=True)
        line(w,'Portfolio value',log=scale=='Logarithmic',end_labels=True)
        with st.expander('Peak-to-trough drawdown',expanded=True):
            line(dd,'Drawdown',True,crises=True)
            st.caption('Shaded intervals: dot-com, financial crisis, 2020 and 2022.')
    a,b,c=st.columns(3)
    a.metric('Highest historical Sharpe · Equal weight',f'{perf.loc["Equal weight","Sharpe"]:.3f}')
    b.metric('Best optimized Sharpe · Robust ellipsoid',f'{perf.loc["Robust ellipsoid","Sharpe"]:.3f}')
    h=read_table('paired_HAC_inference'); pv=h.loc[(h.strategy=='Robust ellipsoid')&(h.metric=='Sharpe')&(h.lag==21),'Holm_p'].iloc[0]
    c.metric('Ellipsoid vs Markowitz · adjusted p',f'{pv:.4f}')
    st.markdown('**Interpretation of the saved experiment.** Equal weighting achieved the highest historical Sharpe ratio. Ellipsoidal optimization improved observed risk-adjusted performance relative to Markowitz, but the difference was not statistically significant. These are historical findings, not a guarantee.')
    st.download_button('Download saved performance table',perf.to_csv().encode(),'historical_performance.csv','text/csv')
    st.caption(f'Saved results: {manifest["test_start"]} to {manifest["test_end"]}; {manifest["window_years"]}-year windows; {manifest["information_lag_sessions"]}-session lag; proportional cost {manifest["cost_per_L1"]*10000:g} bp per dollar traded for the four constructed strategies. Market benchmark excludes those costs.')

elif page=='Market intelligence':
    heading('Market intelligence','Inspect the historical inputs to the optimization problem')
    bounds=st.slider('Year range',1980,2025,(1980,1989))
    sample=R.loc[str(bounds[0]):str(bounds[1])]
    stat=pd.DataFrame({'Return':252*sample.mean(),'Volatility':np.sqrt(252)*sample.std(),'Industry':names})
    selected=st.multiselect('Industries for rolling analysis',list(R.columns),default=['Banks','Softw','Hlth','Oil'],format_func=lambda v:names[v])
    corr_all=sample.corr(); median_corr=np.median(corr_all.to_numpy()[np.triu_indices(len(corr_all),1)])
    a,b,c,d=st.columns(4)
    a.metric('Trading sessions',f'{len(sample):,}')
    b.metric('Highest annualized mean',f'{stat.Return.max():.2%}'); b.caption(stat.loc[stat.Return.idxmax(),'Industry'])
    c.metric('Highest annualized volatility',f'{stat.Volatility.max():.2%}'); c.caption(stat.loc[stat.Volatility.idxmax(),'Industry'])
    d.metric('Median pairwise correlation',f'{median_corr:.2f}')
    st.subheader('Industry risk and return')
    stat['Selection']=np.where(stat.index.isin(selected),'Selected','Other industries')
    fig=px.scatter(stat,x='Volatility',y='Return',hover_name='Industry',color='Selection',color_discrete_map={'Selected':'#19a89c','Other industries':'#94a3b8'},labels={'Return':'Annualized arithmetic mean','Volatility':'Annualized volatility'})
    fig.update_traces(marker=dict(size=9)); fig.update_xaxes(tickformat='.0%'); fig.update_yaxes(tickformat='.0%'); chart(fig)
    show_table(stat[['Industry','Return','Volatility']].sort_values('Volatility',ascending=False).rename(columns={'Return':'Annualized mean','Volatility':'Annualized volatility'}),['Annualized mean','Annualized volatility'])
    if selected:
        rolling=sample[selected].rolling(252,min_periods=252)
        st.subheader('252-session rolling annualized volatility'); line((rolling.std()*np.sqrt(252)).rename(columns=names),'Volatility',True,crises=True)
        st.subheader('252-session rolling annualized mean return'); line((rolling.mean()*252).rename(columns=names),'Arithmetic mean',True,crises=True)
        st.caption('Rolling mean changes illustrate parameter instability; they are not direct measurements of estimation error. The optimizer uses a separate Newey–West estimation covariance.')
        st.subheader('Selected industry return correlations')
        corr=sample[selected].corr().rename(index=names,columns=names)
        fig=px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale='RdBu_r',text_auto='.2f',aspect='auto')
        chart(fig, max(330,min(800,38*len(selected)+170)))
        if len(selected)>1:
            vals=corr.to_numpy()[np.triu_indices(len(selected),1)]
            st.markdown(f'**Selected-period insight:** pairwise correlations range from {vals.min():.2f} to {vals.max():.2f}. Lower correlations may support diversification; the relationships can change over time.')
    else: st.info('Select at least one industry to view rolling measures.')
    st.caption('Exploratory display only. Changing this range does not recalibrate the saved out-of-sample experiment.')

elif page=='Portfolio optimizer':
    heading('Portfolio optimizer','Solve an actual historical allocation problem; no preset weights')
    st.info('Decision month uses only the preceding historical window and a one-session information lag. The frozen data ends in 2025; this is a research simulation, not a live recommendation.')
    models={'Equal weight':'equal','Traditional Markowitz':'nominal','Robust box':'box','Robust ellipsoid':'ellipsoid'}
    # Widgets outside a form allow applicability controls to react immediately.
    # Solving remains an explicit action; editing a setting never reruns the solver.
    a,b,c=st.columns(3)
    month=a.selectbox('Historical decision month',list(reversed(pd.period_range('1990-01','2025-12',freq='M').astype(str))),help='Uses only observations available before the selected historical month.')
    model=b.selectbox('Optimization strategy',list(models),index=3)
    kind=models[model]
    backend_options=['Automatic','SciPy']+(['Gurobi'] if e.BACKEND=='gurobi' else [])
    backend=c.selectbox('Solver',backend_options,help='Automatic uses Gurobi when its environment is available; otherwise SciPy. The actual solver is recorded below.')
    a,b,c=st.columns(3)
    lam=a.number_input('Risk aversion (λ)',.1,100.,float(manifest['risk_aversion']),step=.5,disabled=kind=='equal',help='Larger values penalize estimated portfolio variance more strongly.')
    k=b.number_input('Uncertainty strength (k)',0.,10.,float(manifest['uncertainty']['ellipsoid']),step=.25,disabled=kind not in ['box','ellipsoid'],help='Scales the expected-return uncertainty set. Zero recovers the nominal model; this is not a probability.')
    cap=c.number_input('Maximum industry allocation (%)',2.05,100.,100.,step=1.,help='Upper bound on each industry weight. The portfolio must still allocate 100% in total.')/100
    years=st.selectbox('Estimation window (years)',[3,5,10],index=1)
    integer_supported=kind in ['nominal','box']
    integer_mode=st.checkbox('Apply integer selection policy (Markowitz or box only)',disabled=not integer_supported) and integer_supported
    a,b=st.columns(2)
    m=a.number_input('Maximum selected industries (integer policy)',1,49,8,disabled=not integer_mode)
    lo=b.number_input('Minimum selected weight (%) (integer policy)',.1,100.,2.,step=.5,disabled=not integer_mode)/100
    current=(month,model,backend,float(lam),float(k) if kind in ['box','ellipsoid'] else 0.,float(cap),years,integer_mode,int(m) if integer_mode else None,float(lo) if integer_mode else None)
    if integer_mode and (m*cap < 1-1e-10 or lo>cap):
        st.warning('Infeasible policy: the maximum number of industries times the allocation cap must cover 100%, and the minimum weight cannot exceed the cap.')
    submitted=st.button('Solve portfolio',type='primary')
    if submitted:
        st.session_state.pop('portfolio_result',None)
        st.session_state.pop('solved_config',None)
        kind=models[model]
        try:
            if integer_mode and kind not in ['nominal','box']: raise ValueError('Choose Markowitz or robust box for the integer policy.')
            p=e.historical_parameters(R,month,years)
            chosen=None if backend=='Automatic' else backend.lower()
            with st.spinner('Solving and independently checking the solution…'):
                w,log=e.decision(p,kind,float(lam),float(k) if kind in ['box','ellipsoid'] else 0.,cap,chosen,int(m) if integer_mode else None,lo)
            if integer_mode and not log['within_tolerance']:
                st.warning('Solver returned a feasible incumbent without the required optimality certificate. No capital allocation is released; try a simpler policy or Gurobi.')
                st.json(log)
            else:
                st.session_state['portfolio_result']=(p,w,log,month,model,kind,lam,k,cap,years,integer_mode)
                st.session_state['solved_config']=current
        except Exception as exc:
            st.error(f'Optimization not accepted: {exc}. Check policy feasibility or explicitly retry using SciPy.')
    if 'portfolio_result' in st.session_state:
        if st.session_state.get('solved_config')!=current: st.warning('Inputs have changed. The results below are from the last accepted solve. Click Solve portfolio to update them.')
        p,w,log,month,model,kind,lam,k,cap,years,integer_mode=st.session_state['portfolio_result']
        actual_k=k if kind in ['box','ellipsoid'] else 0.
        st.subheader(f'{model} · {month}')
        st.caption(f'Last solved settings: λ={lam:g}; k={actual_k:g}; cap={cap:.2%}; {years} years; integer policy={integer_mode}. Estimation data: {p.first:%Y-%m-%d}–{p.last:%Y-%m-%d} ({p.n:,} sessions).')
        a,b,c,d=st.columns(4)
        a.metric('Estimated annual mean',f'{p.mu@w:.2%}'); b.metric('Estimated annual volatility',f'{np.sqrt(w@p.cov@w):.2%}')
        c.metric('Worst-case expected mean',f'{p.mu@w-e.penalty(w,p,kind,actual_k):.2%}'); d.metric('Effective industries',f'{1/(w@w):.2f}')
        st.success(f'Accepted solution · {log["backend"]} · {log["status"]} · gap bound {log.get("gap_bound",log.get("absolute_gap",0)):.3g}')
        st.caption('Worst-case expected mean is defined within the model uncertainty set; it is not a bound on realized losses. Estimates are annualized arithmetic quantities.')
        capital=st.number_input('Illustrative capital (USD)',min_value=0.,max_value=1e12,value=100000.,step=1000.,format='%.2f')
        alloc=allocation_table(capital,w,names,p,e).sort_values(['Weight','Industry'],ascending=[False,True]).reset_index(drop=True)
        active=alloc[alloc.Weight>1e-7]
        a,b=st.columns([3,2])
        fig=px.bar(active.head(15).sort_values('Weight'),x='Weight',y='Industry',orientation='h',color_discrete_sequence=['#0d9488'],title='Largest 15 positive allocations')
        fig.update_traces(texttemplate='%{x:.1%}',textposition='auto'); fig.update_xaxes(tickformat='.0%'); fig.update_layout(height=420,margin=dict(t=45,l=5,r=5,b=5))
        a.plotly_chart(fig,use_container_width=True)
        b.metric('Capital allocated',f'${alloc.Allocation_USD.sum():,.2f}'); b.metric('Positive weights',len(active)); b.metric('Largest weight',f'{w.max():.2%}')
        b.caption('Changing capital rescales existing weights without rerunning optimization.')
        st.markdown(f'**Allocation insight:** {len(active)} industries have meaningful positive weights; the largest represents {w.max():.2%} of capital. The model uncertainty penalty is {100*e.penalty(w,p,kind,actual_k):.2f} percentage points of estimated annual mean return.')
        selected_only=st.checkbox('Show only positive allocations',value=True)
        show_table(active if selected_only else alloc,['Weight','Estimated annual mean','Estimated annual volatility'],hide_index=True,currency=['Allocation_USD'])
        st.download_button('Download all 49 allocations',alloc.to_csv(index=False).encode(),f'allocation_{month}_{kind}.csv','text/csv')
        with st.expander('Solver certificate and diagnostics'): st.json(log)

elif page=='Stress & sensitivity':
    heading('Stress & sensitivity','Saved notebook experiments; not new calibration or live forecasts')
    stress=read_table('historical_stress')
    period=st.selectbox('Historical episode',stress.period.unique())
    s=stress.loc[stress.period==period]
    metric_labels={'Maximum drawdown':'max_drawdown','Cumulative return':'cumulative_return','Annualized volatility':'annual_vol'}
    label=st.radio('Compare stress metric',list(metric_labels),horizontal=True)
    col=metric_labels[label]
    fig=px.bar(s,x='strategy',y=col,color='strategy',color_discrete_map=COLORS,labels={col:label,'strategy':'Strategy'})
    fig.update_traces(texttemplate='%{y:.2%}',textposition='outside',cliponaxis=False); fig.update_yaxes(tickformat='.0%'); fig.update_layout(showlegend=False); chart(fig)
    show_table(s.drop(columns='period').rename(columns={'strategy':'Strategy','cumulative_return':'Cumulative return','annual_vol':'Annualized volatility','max_drawdown':'Maximum drawdown'}),['Cumulative return','Annualized volatility','Maximum drawdown'],hide_index=True)
    dd=s.set_index('strategy').max_drawdown
    st.markdown(f'**Episode insight:** {dd.idxmax()} had the smallest peak-to-trough loss ({dd.max():.2%}). Ellipsoidal drawdown relative to Markowitz changed by {100*(dd["Robust ellipsoid"]-dd["Markowitz"]):+.2f} percentage points. Positive means a smaller loss.')
    st.subheader('Sensitivity to modelling decisions')
    sens=read_table('strategy_sensitivity'); scenario=st.selectbox('Scenario',sens.scenario.unique())
    fields=['Sharpe','CAGR','drawdown','turnover']
    base=sens.loc[sens.scenario=='Primary'].set_index('strategy')[fields]
    chosen=sens.loc[sens.scenario==scenario].set_index('strategy')[fields]
    left,right=st.columns(2)
    with left:
        st.markdown('**Primary baseline**'); show_table(base,['CAGR','drawdown','turnover'],['Sharpe'])
    with right:
        st.markdown(f'**{scenario}**'); show_table(chosen,['CAGR','drawdown','turnover'],['Sharpe'])
    delta=chosen-base
    st.markdown('**Change from baseline (percentage points except Sharpe)**')
    for col in ['CAGR','drawdown','turnover']: delta[col]*=100
    show_table(delta.rename(columns={'CAGR':'CAGR (pp)','drawdown':'Drawdown (pp)','turnover':'Turnover (pp)','Sharpe':'Sharpe change'}),precision={'CAGR (pp)':'{:+.2f}','Drawdown (pp)':'{:+.2f}','Turnover (pp)':'{:+.2f}','Sharpe change':'{:+.4f}'})
    st.subheader('Price of robustness')
    por=read_table('price_of_robustness'); fig=px.line(por,x='k',y='nominal_utility_loss',color='family',color_discrete_map={'box':COLORS['Robust box'],'ellipsoid':COLORS['Robust ellipsoid']},markers=True,labels={'k':'Uncertainty strength','nominal_utility_loss':'Nominal utility sacrificed'})
    chart(fig)
    st.latex(r'\mathrm{PoR}(k)=f_0(x_0^*)-f_0(x_k^*)')
    st.caption('Single-date nominal objective sacrificed relative to the nominal optimum, not a realized return loss. Sensitivity results are exploratory and must not be used to retune the already observed test period.')
    with st.expander('Integer selection experiment'):
        st.caption(f'Saved experiment backend: {", ".join(integer["backends_used"])} · {integer["scope"]}')
        ip=read_table('integer_policy_comparison'); mi=ip[ip.policy=='MIQP'].copy()
        fig=px.bar(mi,x='m',y='selected',color='family',barmode='group',text='selected',color_discrete_map={'Nominal':COLORS['Markowitz'],'Box':COLORS['Robust box']},labels={'m':'Maximum industries','selected':'Industries selected'}); chart(fig,320)
        fig=px.line(mi,x='m',y='utility_at_common_lambda',color='family',markers=True,color_discrete_map={'Nominal':COLORS['Markowitz'],'Box':COLORS['Robust box']},labels={'m':'Maximum industries','utility_at_common_lambda':'Model-specific utility'}); chart(fig,320)
        st.caption('Compare utility within a model family; robust and nominal objectives differ. Timing is specific to the saved solver and machine.')
        show_table(ip[['family','policy','m','backend','status','selected','objective','seconds','absolute_gap','within_tolerance']],decimals=['objective','seconds'],precision={'absolute_gap':'{:.2e}'},hide_index=True)

else:
    heading('Methods & governance','Transparency, limitations and reproducibility')
    st.subheader('Mathematical framework')
    st.markdown('**1 · Traditional Markowitz (convex QP)**')
    st.latex(r'\max_{x\geq0,\;\mathbf{1}^Tx=1}\;\hat\mu^Tx-\lambda x^T\Sigma x')
    st.markdown('**2 · Robust box (convex QP)**')
    st.latex(r'\max_x\;(\hat\mu-ks)^Tx-\lambda x^T\Sigma x\quad\text{(box)}')
    st.markdown('**3 · Robust ellipsoid (convex conic / QCP)**')
    st.latex(r'\max_x\;\hat\mu^Tx-k\|A^Tx\|_2-\lambda x^T\Sigma x\quad\text{(ellipsoid)}')
    st.markdown('All continuous models use full investment, long-only weights and a configurable upper allocation bound.')
    st.latex(r'\mathbf{1}^Tx=1,\quad 0\leq x_i\leq c')
    st.markdown('**4 · Integer selection (MIQP, Markowitz or box)**')
    st.latex(r'y_i\in\{0,1\},\quad \ell y_i\leq x_i\leq c y_i,\quad \sum_i y_i\leq m')
    st.markdown('Notation: $x$ = industry weights; $\\hat\\mu$ = estimated annual mean; $\\Sigma$ = annualized return covariance; $\\lambda$ = risk aversion; $k$ = uncertainty strength; $s$ = mean-estimation standard errors; $A A^T$ = mean-estimation covariance; $c$ = weight cap; $\\ell$ = minimum selected weight; $m$ = maximum selected industries.')
    st.markdown('Expected-return estimation covariance is estimated with a five-lag Newey–West estimator. The return covariance is held fixed within each optimization. Integer selection adds binary variables, a maximum cardinality and conditional minimum/maximum weights. Continuous solutions must satisfy independent objective and gap checks; integer solutions must meet the same absolute gap target before allocations are released.')
    st.subheader('Evidence and controls')
    q=read_table('quality_gate'); v=read_table('solver_verification'); iv=read_table('integer_verification'); audit=read_table('test_solver_audit')
    a,b,c,d=st.columns(4)
    a.metric('Data checks',f'{q.passed.sum()}/{len(q)}'); b.metric('Core solver checks',f'{v["pass"].sum()}/{len(v)}'); c.metric('Integer checks (saved)',f'{iv["pass"].sum()}/{len(iv)}'); d.metric('Core optimization solves',int(audit.loc[audit.index!='Equal weight','decisions'].sum()))
    h=read_table('paired_HAC_inference'); lag=st.radio('HAC lag (sessions)',sorted(h.lag.unique().tolist()),horizontal=True)
    h=h[h.lag==lag].copy(); h['Decision at 5%']=np.where(h.Holm_p<.05,'Reject equality','Fail to reject equality')
    show_table(h.rename(columns={'strategy':'Strategy','metric':'Metric','lag':'Lag','difference':'Difference','SE':'Std. error','CI_low':'95% CI lower','CI_high':'95% CI upper','p':'Raw p','Holm_p':'Adjusted p'}),decimals=['Difference','Std. error','95% CI lower','95% CI upper','Raw p','Adjusted p'],hide_index=True)
    st.caption('Paired HAC inference accounts for dependence; Holm adjustment addresses multiple comparisons. Confidence intervals shown are individual intervals, not simultaneous Holm-adjusted intervals. Failure to reject equality does not prove equivalence.')
    st.markdown('**Limitations:** historical research portfolios are not directly tradable; future performance is uncertain; proportional costs are assumptions; no live market data, investor suitability assessment, or trade execution is provided. Robustness is conditional on the specified uncertainty set. The observed test period must not be used to tune a replacement strategy without fresh validation.')
    st.markdown('**Governance:** independent feasibility and objective verification, explicit solver status, controlled historical cutoffs, documented provenance, human review and a separate production validation process before any real deployment.')
    st.subheader('Responsible-use controls')
    show_table(pd.DataFrame([('Estimation error','Calibrate uncertainty on historical validation only.'),('Concentration','Review caps and diversification before use.'),('Solver failure','Withhold allocations that fail numerical checks.'),('Data leakage','Use dated historical windows and an information lag.'),('Non-investable research assets','Do not interpret allocations as executable orders.'),('Model drift','Require fresh validation before changing the production policy.'),('Human accountability','Independent review, audit records and suitability checks before real deployment.')],columns=['Risk','Safeguard']),hide_index=True)
    with st.expander('Primary run manifest'): st.json(manifest)
    with st.expander('Integer extension manifest'): st.json(integer)
    st.markdown('**References:** Markowitz (1952), [Portfolio Selection](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x); Goldfarb & Iyengar (2003), [Robust Portfolio Selection Problems](https://doi.org/10.1287/moor.28.1.1.14260); Kovalenko et al. (2026), [Active Portfolio Management Using Robust Optimization](https://doi.org/10.1007/s10479-025-06757-8); [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).')
st.divider()

st.subheader("Project Contributors & Acknowledgements")
st.caption("Group 8 · DAMO600 – Prescriptive Analytics")

contributors = [
    "Yusuf Musa",
    "Okemena Ojuederie",
    "Israel Obokohwo",
]

cols = st.columns(2)

for i, name in enumerate(contributors):
    with cols[i % 2]:
        with st.container(border=True):
            st.markdown(f"**{name}**")
            st.caption("Project Contributor")

st.markdown("### Academic Affiliation")

st.markdown("""
**University of Niagara Falls Canada**  
Master of Data Analytics  
DAMO600 – Prescriptive Analytics  
December 2026
""")

st.markdown("### Acknowledgements")

st.markdown("""
We acknowledge the Kenneth R. French Data Library for
providing the historical financial datasets and the
academic researchers whose work established the
theoretical and mathematical foundations of this project.
""")