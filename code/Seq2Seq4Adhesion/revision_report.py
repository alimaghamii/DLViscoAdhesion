"""Tables, paper-style figures and LaTeX fragments from completed revision jobs.

Plots use content-hashed local evidence; no git staging/commit is performed.
The user explicitly requested immediate export after training. Provenance records
this departure from the figure skill's usual committed-results requirement.
"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from revision_data import ROOT,sha,write_json,read_prepared
from revision_metrics import evaluate,summarize
from paper_figure_style import apply_style,figure_size


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def tex(s):
    return str(s).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
def fmt(value):
    if value is None:return '--'
    if isinstance(value,(float,np.floating)):
        return '--' if not np.isfinite(value) else f'{value:.4g}'
    return tex(value)


def paired_interval(a,b):
    """Paired t interval over independent training seeds, not pseudo-replicated cases."""
    from scipy.stats import t
    delta=np.asarray(a)-np.asarray(b)
    if len(delta)<2:raise ValueError('At least two seeds are required')
    mean=float(delta.mean());half=float(t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta)))
    return dict(mean=mean,lower=mean-half,upper=mean+half,n=len(delta),sd=float(delta.std(ddof=1)))


def table(folder,name,frame,caption,label):
    frame.to_csv(folder/f'{name}.csv',index=False)
    columns='l'+'r'*(len(frame.columns)-1)
    body=' & '.join(tex(c) for c in frame.columns)+r' \\ \midrule'+'\n'
    body+='\n'.join(' & '.join(fmt(v) for v in row)+r' \\' for row in frame.itertuples(index=False,name=None))
    text=(r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'+
          r'\resizebox{\linewidth}{!}{\begin{tabular}{'+columns+r'}\toprule'+'\n'+body+'\n'+r'\bottomrule\end{tabular}}\end{table}'+'\n')
    (folder/f'{name}.tex').write_text(text,encoding='utf-8')


def figure(folder,name,draw,caption,provenance,values):
    apply_style('0.5x1.0')
    plt.rcParams.update({'axes.titlesize':10,'legend.fontsize':8,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=figure_size('0.5x1.0'))
    fig.subplots_adjust(left=.135,right=.97,bottom=.22,top=.92,wspace=.60)
    draw(axes)
    for i,ax in enumerate(axes):
        ax.text(.98,.98,f'({chr(97+i)})',transform=ax.transAxes,ha='right',va='top',fontsize=13,color='black',zorder=20,bbox=dict(facecolor='white',edgecolor='none',pad=1.))
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.canvas.draw()
    # Check text extents on the actual fixed canvas; do not hide clipping by tight cropping.
    renderer=fig.canvas.get_renderer();bounds=fig.bbox
    texts=[]
    for ax in axes:
        texts.extend([ax.xaxis.label,ax.yaxis.label,ax.xaxis.get_offset_text(),ax.yaxis.get_offset_text(),*ax.texts])
        if ax.get_legend():texts.extend(ax.get_legend().get_texts())
        for positions,labels,limits in [(ax.get_xticks(),ax.get_xticklabels(),ax.get_xlim()),(ax.get_yticks(),ax.get_yticklabels(),ax.get_ylim())]:
            texts.extend(label for pos,label in zip(positions,labels) if min(limits)<=pos<=max(limits))
    for text in texts:
        if not text.get_visible() or not text.get_text():continue
        bb=text.get_window_extent(renderer)
        if bb.width and bb.height and (bb.x0<-.5 or bb.y0<-.5 or bb.x1>bounds.x1+.5 or bb.y1>bounds.y1+.5):
            raise ValueError(f'{name}: clipped text {text.get_text()!r}; adjust fixed layout')
    for ext in ('png','svg'):fig.savefig(folder/f'{name}.{ext}',dpi=300)
    plt.close(fig)
    (folder/f'{name}.caption.tex').write_text(caption,encoding='utf-8')
    write_json(folder/f'{name}.caption-values.json',values)
    write_json(folder/f'{name}.provenance.json',dict(provenance,outputs={ext:sha(folder/f'{name}.{ext}') for ext in ('png','svg')}))


def generate(output):
    output=Path(output).resolve();manifest,arrays,splits=read_prepared(output/'data')
    campaign=read(output/'campaign.json');runs=read(output/'run_inventory.json');selection=read(output/'selection.json')
    frames={}
    for r in runs:
        path=output/'jobs'/r['run_id'];done=read(path/'test_complete.json')
        for file,value in done.items():
            if sha(path/file)!=value:raise ValueError(f'Changed result: {path/file}')
        frame=pd.read_csv(path/'test_metrics.csv')
        required={'fms_symlog_mse','fms_dtw_rmse','fms_po_pct','fms_hysteresis_pct','fms_complete_loop'}
        if not required.issubset(frame.columns):
            with np.load(path/'test_predictions.npz') as saved:
                frame=evaluate(saved['w'],saved['indices'],arrays,manifest,output/'data',r['n'],r['run_id'])
        frames[r['run_id']]=frame
    figures=output/'figures';tables=output/'tables'
    figures.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
    provenance=dict(dataset_id=manifest['dataset_id'],campaign_sha256=sha(output/'campaign.json'),
                    result_sha256={key:sha(output/'jobs'/key/'test_metrics.csv') for key in frames},
                    plot_code_sha256=sha(__file__),style_sha256=sha(Path(__file__).with_name('fig_sizes.py')),
                    versioning='Content-hashed local run; automatic post-training export authorized; git commit not required',
                    smoke=manifest['smoke'],hardware=campaign['hardware'])
    reference=next(r for r in runs if r['run_id']==selection['reference'])
    ref=frames[reference['run_id']]
    def pick(**conditions):return next(r for r in runs if all(r[k]==v for k,v in conditions.items()))
    def mean(r,key):return float(frames[r['run_id']][key].mean())
    def row(r):
        f=frames[r['run_id']]
        return {'Run':r['name'] if r['ablation']=='full' else r['ablation'], 'N':r['n'], 'Cases':len(f),
                'MSE':f.fms_symlog_mse.mean(),'DTW':f.fms_dtw_rmse.mean(),
                'Pull-off (%)':f.fms_po_pct.mean(),'Loop (%)':f.fms_hysteresis_pct.mean(),
                'Loops':int(f.fms_complete_loop.sum())}
    def native_row(r):
        f=frames[r['run_id']]
        return {'Run':r['name'] if r['ablation']=='full' else r['ablation'], 'N':r['n'], 'Cases':len(f),
                'DTW':f.dtw_rmse.mean(),'Pull-off (%)':f.po_pct.mean(),'Time (%)':f.po_time_pct.mean(),
                'Loop (%)':f.hysteresis_pct.mean(),'Loops':int(f.complete_loop.sum())}
    pop=[]
    for band in manifest['band_spec']['bands']:
        ids=splits[band['label']]
        pop.append({'Band':band['label'],'Min mu':band['mu_min'],'Max mu':band['mu_max'],
                    'Train':len(ids['train']),'Validation':len(ids['val']),'Test':len(ids['test'])})
    table(tables,'bands_population',pd.DataFrame(pop),
          'Empirical Tabor bands formed at the nearest cumulative sample quartiles while keeping equal Tabor values together. B1 and B4 are one-sided holdouts; B2 and B3 are internal gaps.','tab:revision_bands')
    band_runs=[pick(split=f'B{i}') for i in range(1,5)]
    bf=pd.DataFrame([dict(row(r),Run=r['split']) for r in band_runs])
    table(tables,'bands_accuracy',bf,'Generalization on withheld Tabor bands. Time error is normalized by prescribed unloading duration. Loop errors include only complete observed loops; counts are reported.','tab:revision_band_errors')
    resolution=[pick(name='M1-concat',split='random',ablation='full',seed=1337,n=n) for n in (90,120,150)]
    rr=[]
    for r in resolution:
        rr.append(dict(native_row(r),Run='M1-concat'))
        oracle=pd.read_csv(output/'oracle'/f'N{r["n"]}_metrics.csv')
        rr.append({'Run':'FMS reconstruction','N':r['n'],'Cases':len(oracle),'DTW':oracle.dtw_rmse.mean(),
                   'Pull-off (%)':oracle.po_pct.mean(),'Time (%)':oracle.po_time_pct.mean(),
                   'Loop (%)':oracle.hysteresis_pct.mean(),'Loops':int(oracle.complete_loop.sum())})
    table(tables,'resolution_accuracy',pd.DataFrame(rr),
          'Resolution sensitivity after independent retraining. The FMS reconstruction is interpolated directly from resampled BEM values and isolates representation error; its support ends at the last observed FMS node and can be shorter than model evaluation support. Undefined or unsupported events are excluded with counts in the accompanying CSV files.','tab:revision_resolution')
    subset_rows=[]
    for r in resolution:
        for _,s in summarize(frames[r['run_id']]).iterrows():
            subset_rows.append({'N':r['n'],'Subset':s['subset'],'Cases':int(s['count']),
                                'Pull-off (%)':s['po_pct_mean'],'Time (%)':s['po_time_pct_mean'],
                                'Near pull-off RMSE':s['near_po_rmse_mean'],'Dwell RMSE':s['dwell_rmse_mean']})
    pd.DataFrame(subset_rows).to_csv(tables/'physical_subsets.csv',index=False)
    table(tables,'physical_subsets',pd.DataFrame(subset_rows),
          r'Physical errors by predeclared subset: high Tabor parameter means $\mu\ge2.45$, fast rates are at least 100, and slow rates at most 1. Rates are dimensionless. Empty subsets are retained. RMSE values use the tensile-positive manuscript force convention $P=W$.','tab:revision_subsets')
    compare=[reference,pick(name=selection['comparator'],seed=1337,n=120,split='random'),pick(name='XGBoost')]
    comp=pd.DataFrame([dict(row(r),**{'Fit (h)':r['fit_seconds']/3600,'Inference (s)':r['latency']['mean']}) for r in compare])
    table(tables,'baseline_accuracy',comp,
          'Matched-data comparison at $N=120$ and seed 1337. XGBoost uses 120 independent scalar regressors with a flattened prescribed-history vector. Fit time excludes its other search candidates; inference is a warm batch-one forward evaluation.','tab:revision_baseline')
    seed_rows=[]
    for name in ('M1-concat',selection['comparator']):
        for seed in campaign['settings']['seeds']:
            r=pick(name=name,seed=seed,n=120,split='random',ablation='full')
            seed_rows.append(dict(Model=name,Seed=seed,MSE=mean(r,'fms_symlog_mse'),
                                  DTW=mean(r,'fms_dtw_rmse'),Pull_off=mean(r,'fms_po_pct'),
                                  Hysteresis=mean(r,'fms_hysteresis_pct')))
    seed_frame=pd.DataFrame(seed_rows);seed_frame.to_csv(tables/'seeds_individual.csv',index=False)
    uncertainty={}
    sr=[]
    for key in ('MSE','DTW','Pull_off','Hysteresis'):
        a=seed_frame.loc[seed_frame.Model=='M1-concat',key].to_numpy()
        b=seed_frame.loc[seed_frame.Model==selection['comparator'],key].to_numpy()
        ci=paired_interval(a,b);uncertainty[key]=ci
        sr.append({'Metric':key,'M1 mean':np.mean(a),'M1 SD':np.std(a,ddof=1),'Other mean':np.mean(b),
                   'Other SD':np.std(b,ddof=1),'Delta lower':ci['lower'],'Delta upper':ci['upper']})
    table(tables,'seed_uncertainty',pd.DataFrame(sr),
          r'Variation over matched training seeds. Delta is M1-concat minus the validation-selected comparator; limits are paired 95\% Student-$t$ intervals over seed-level test means. Five seeds provide a limited uncertainty estimate; test trajectories are not treated as independent training replicates.','tab:revision_seeds')
    write_json(tables/'seed_uncertainty.json',uncertainty)
    abl=[reference]+[pick(ablation=a) for a in ('no_velocity','no_edge','no_mu','time_indentation')]
    ar=[]
    for r in abl:
        f=frames[r['run_id']].set_index('source_id').loc[ref.source_id]
        delta=f.dtw_rmse.to_numpy()-ref.dtw_rmse.to_numpy()
        rng=np.random.default_rng(42);boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)])
        ar.append(dict(row(r),**{'Delta low':np.quantile(boot,.025),'Delta high':np.quantile(boot,.975)}))
    table(tables,'feature_ablation',pd.DataFrame(ar),
          'Input ablations at $N=120$, seed 1337, with unchanged network size. Removed standardized channels are set to zero. Time--indentation retains Tabor conditioning and removes velocity and edge channels jointly. Delta limits are paired trajectory-bootstrap intervals for DTW change relative to full input; they do not include training-seed uncertainty.','tab:revision_ablation')
    matched_bem=float(ref.bem_seconds.mean());latency=reference['end_to_end_latency']['mean']
    data_hours=sum(r['bem_seconds'] for r in manifest['records'])/3600
    new_training=sum(r.get('search_seconds',r['fit_seconds']) for r in runs)/3600
    scenarios=[]
    for sweeps in (1,2,3):
        offline=478.26167+108*sweeps
        be=math.ceil(offline*3600/(matched_bem-latency)) if matched_bem>latency else None
        scenarios.append(dict(Scenario=f'{sweeps} sweep allowance',Offline_h=offline,Break_even=be))
    table(tables,'cost_scenarios',pd.DataFrame(scenarios),
          r'Illustrative historical amortization on the revision test workload. Successful-run cost is 478.262 h; each equivalent search-sweep allowance is $18\times6=108$ h. These are sensitivity scenarios, not recovered historical search totals. Unknown failed BEM and exploratory costs are excluded.','tab:revision_cost')
    cost=dict(successful_archive_hours=478.26167,eligible_native_hours=data_hours,matched_test_bem_seconds=matched_bem,
              warm_forward_seconds=reference['latency'],end_to_end_seconds=reference['end_to_end_latency'],
              reference_fit_hours=reference['fit_seconds']/3600,completed_revision_fit_hours=new_training,
              includes_interrupted_attempts=False,historical_search='unmeasured; 108/216/324 h equivalent-sweep allowances',scenarios=scenarios,
              hardware=campaign['hardware'])
    write_json(tables/'cost_ledger.json',cost)
    def band_plot(ax):
        colors=['#4477AA','#66CCEE','#228833','#CCBB44']
        for i,b in enumerate(manifest['band_spec']['bands']):
            values=[r['mu'] for r in manifest['records'] if r['band']==b['label']]
            ax[0].hist(values,bins=np.linspace(.2,3.2,42),color=colors[i],label=b['label'],alpha=.8)
        ax[0].set(xlabel=r'Tabor parameter $\mu$',ylabel='Trajectories');ax[0].legend(loc='upper center')
        for i,r in enumerate(band_runs):
            f=frames[r['run_id']]
            bins=pd.cut(f.mu,np.linspace(f.mu.min()-1e-8,f.mu.max()+1e-8,7),include_lowest=True)
            agg=f.groupby(bins,observed=True).agg(mu=('mu','mean'),err=('po_pct','mean'))
            ax[1].plot(agg.mu,agg.err,'o-',color=colors[i],label=r['split'])
        ax[1].set(xlabel=r'Withheld $\mu$',ylabel='Mean pull-off error (%)');ax[1].legend(loc='best')
    figure(figures,'tabor_bands',band_plot,
           'Empirical Tabor coverage and withheld-band performance. (a) The bands approximate sample quartiles with tied values kept together. (b) Mean pull-off error in six equal-width display bins within each held-out band; these plotting bins do not define the training split.',provenance,dict(population=pop))
    def fms_plot(ax):
        for i,key in enumerate(('po_pct','po_time_pct')):
            ax[i].plot([90,120,150],[mean(r,key) for r in resolution],'o-',label='M1-concat')
            ax[i].plot([90,120,150],[pd.read_csv(output/'oracle'/f'N{n}_metrics.csv')[key].mean() for n in (90,120,150)],'s--',label='FMS reconstruction')
            ax[i].set(xlabel='FMS points',ylabel='Pull-off error (%)' if i==0 else 'Pull-off time error (%)',xticks=[90,120,150]);ax[i].legend(loc='best')
    figure(figures,'fms_resolution',fms_plot,
           'Influence of FMS resolution on (a) pull-off force and (b) pull-off timing. Each network is retrained on the same protocol split. FMS reconstruction measures representation error on its observed support; this is not a strict lower bound on learned-model error. Timing is normalized by the prescribed unloading duration.',provenance,dict(rows=rr))
    def seed_plot(ax):
        for i,key in enumerate(('DTW','Pull_off')):
            for name,marker in [('M1-concat','o'),(selection['comparator'],'s')]:
                f=seed_frame[seed_frame.Model==name]
                ax[i].plot(np.arange(len(f))+1,f[key],marker+'-',label=name)
            ax[i].set(xlabel='Matched seed index',ylabel='Mean DTW-RMSE' if i==0 else 'Mean pull-off error (%)');ax[i].legend(loc='best')
    figure(figures,'seed_comparison',seed_plot,
           r'Matched-seed comparison of M1-concat and the comparator chosen using validation data before test evaluation. (a) Fixed-grid DTW-RMSE in symlog force. (b) Pull-off force error. Seed-level intervals are reported in Table~\ref{tab:revision_seeds}.',provenance,dict(uncertainty=uncertainty))
    def ablation_plot(ax):
        labels=['Full','No v','No edge','No mu','t, delta']
        for i,key in enumerate(('dtw_rmse','po_pct')):
            ax[i].bar(np.arange(5),[mean(r,key) for r in abl],color='#4477AA')
            ax[i].set(xticks=np.arange(5),xticklabels=labels,ylabel='Mean DTW-RMSE' if i==0 else 'Mean pull-off error (%)')
            ax[i].tick_params(axis='x',labelrotation=30)
    figure(figures,'feature_ablation',ablation_plot,
           'Input ablations at fixed network size and seed. (a) DTW-RMSE. (b) Pull-off force error. The time--indentation configuration retains the Tabor input. These are single-seed feature diagnostics, not a repeated-seed architecture ranking.',provenance,dict(rows=ar))
    def cost_plot(ax):
        q=np.linspace(0,max(30000,2*max([s['Break_even'] or 0 for s in scenarios])),120)
        ax[0].plot(q,q*matched_bem/3600,'k-',label='BEM')
        for s in scenarios:ax[0].plot(q,s['Offline_h']+q*latency/3600,label=s['Scenario'])
        ax[0].set(xlabel='New prescribed histories',ylabel='Equivalent elapsed time (h)');ax[0].legend(loc='best',fontsize=7)
        ax[1].bar(['M1','Other','XGB'],[r['latency']['mean'] for r in compare],color='#4477AA')
        ax[1].set(ylabel='Warm forward latency (s)')
    figure(figures,'computational_cost',cost_plot,
           'Computational cost accounting. (a) Historical offline-cost sensitivity scenarios versus the matched revision-test mean BEM runtime. Failed BEM attempts and unknown exploratory costs are excluded; the workload distribution is assumed unchanged. (b) Newly measured warm batch-one forward latency on the recorded CPU environment, excluding feature preparation and inverse transforms.',provenance,cost)
    # Representative force histories selected by prescribed inputs, not prediction errors.
    ids=splits['random']['test'];metadata=pd.DataFrame([manifest['records'][i] for i in ids])
    selected=[int(metadata.sort_values(['mu','v_unload'],ascending=False).index[0]),int(metadata.sort_values('dwell',ascending=False).index[0])]
    pred=np.load(output/'jobs'/reference['run_id']/'test_predictions.npz')['w']
    def history_plot(ax):
        for axis,j in zip(ax,selected):
            index=ids[j];record=manifest['records'][index]
            with np.load(output/'data/native'/record['cache']) as z:t=z['t'][:len(z['w'])];w=z['w']
            axis.plot(t,w,'k-',label='Native BEM')
            f=arrays[120][index];use=f[:,0]<=t[-1]
            axis.plot(f[use,0],pred[j,use],'--',color='#4477AA',label='M1-concat')
            axis.set(xlabel='Dimensionless time',ylabel='Dimensionless force');axis.legend(loc='best')
    figure(figures,'native_histories',history_plot,
           'Representative native-support trajectories selected before inspecting prediction errors: (a) the largest test Tabor parameter, with unloading rate as a tie-breaker; (b) the longest test dwell. The plotted force is tensile-positive; uncomputed BEM tails are omitted.',provenance,
           dict(source_ids=[manifest['records'][ids[j]]['source_id'] for j in selected]))
    def learning_plot(ax):
        for r in [reference,pick(name=selection['comparator'],seed=1337,n=120,split='random')]:
            h=read(output/'jobs'/r['run_id']/'history.json')
            ax[0].plot([v['epoch'] for v in h],[v['val_loss'] for v in h],label=r['name'])
        ax[0].set(xlabel='Epoch',ylabel='Validation loss',yscale='log');ax[0].legend(loc='best')
        ax[1].bar(['M1','Other','XGB'],[mean(r,'dtw_rmse') for r in compare],color='#4477AA')
        ax[1].set(ylabel='Mean DTW-RMSE')
    figure(figures,'baseline_comparison',learning_plot,
           'Revision model comparison on a fixed native-source population. (a) Validation histories for M1-concat and the validation-selected comparator at seed 1337. (b) Held-out DTW-RMSE including the flattened-history XGBoost baseline. The selected XGBoost configuration is recorded in the search ledger.',provenance,dict(comparator=selection['comparator']))
    ci=uncertainty['DTW'];conclusion=('The interval includes zero, so these runs do not establish a resolved difference in mean DTW-RMSE.' if ci['lower']<=0<=ci['upper'] else 'The interval excludes zero in this matched-seed comparison; this does not establish a universal architectural advantage.')
    overview=(f"The revision campaign uses {manifest['eligible_count']} unique eligible native protocols from {manifest['source_count']} files; "
              f"{manifest['excluded_count']} files are excluded and {manifest['duplicate_count']} repeated protocols are removed. "
              f"The frozen random split contains {len(splits['random']['train'])}, {len(splits['random']['val'])}, and {len(splits['random']['test'])} training, validation, and test protocols, respectively. "
              f"The validation-selected comparator is {selection['comparator']}. Across {len(campaign['settings']['seeds'])} matched seeds, the mean DTW difference (M1 minus comparator) is {ci['mean']:.4g}, with a 95\\% interval [{ci['lower']:.4g}, {ci['upper']:.4g}]. {conclusion} "
              f"The newly measured M1 warm forward latency is {reference['latency']['mean']:.4g} s and the end-to-end latency is {latency:.4g} s. "
              f"Completed revision fits, including selected and rejected XGBoost trials, total {new_training:.3g} h; interrupted attempts, extraction, evaluation, and plotting are additional costs.")
    # Include paths are resolved from the repository root; review documents define RevisionRoot.
    relative=output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else str(output).replace('\\','/')
    main=r'\subsection{Additional revision experiments}\label{sec:revision_results}'+'\n'+overview+'\n'
    for name in ['bands_population','bands_accuracy','resolution_accuracy','baseline_accuracy','seed_uncertainty','feature_ablation','cost_scenarios']:
        main+=r'\input{'+relative+'/tables/'+name+'.tex}\n'
    main+=r'\paragraph{Physical errors.} Detailed counts, means, medians and 90th percentiles for every predeclared subset are deposited alongside the results. Pull-off refers to the maximum observed tensile unloading force. Boundary maxima are flagged in the deposited records. Its timing is distinct from the exact instant of contact loss; a trajectory ending before detachment cannot validate post-detachment behavior.'+'\n'
    for name in ['tabor_bands','fms_resolution','seed_comparison','feature_ablation','native_histories','baseline_comparison','computational_cost']:
        caption=(figures/f'{name}.caption.tex').read_text(encoding='utf-8')
        main+=r'\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{'+relative+'/figures/'+name+'.png}\n'+r'\caption{'+caption+r'}\label{fig:revision_'+name+r'}\end{figure}'+'\n'
    main+=r'\input{'+relative+'/tables/physical_subsets.tex}\n'
    if manifest['smoke']:main=r'\textbf{SMOKE TEST ONLY: these values are not scientific results.}'+'\n'+main
    (output/'manuscript_results.tex').write_text(main,encoding='utf-8')
    (output/'rebuttal_results.tex').write_text(r'\section*{Completed revision campaign: quantitative summary}'+'\n'+overview+'\n'+
          r'The complete matched comparisons, physical-subset counts and computational-cost scenarios are included in the blue revision section of the manuscript. The results should be interpreted within the adopted SLS--BEM setting; no test of a different relaxation spectrum or an experimental controller was performed.'+'\n',encoding='utf-8')
    (output/'todo_results.tex').write_text(r'\section*{Campaign output and final author checks}'+'\n'+overview+'\n'+
          r'The campaign has completed its configured runs. Inspect exclusion reasons, band populations, the seed interval, XGBoost selection, masked-tail counts and physical-subset CSV files before submission. Resolve the legacy split audit explicitly. No new operating-rate extrapolation, experimental validation, or control demonstration is implied.'+'\n',encoding='utf-8')
    write_json(output/'report_manifest.json',dict(provenance,files={str(p.relative_to(output)):sha(p) for folder in (tables,figures) for p in folder.iterdir() if p.is_file()}))
    print(f'[report] {len(runs)} jobs; 7 figures and quantitative tables exported to {output}',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('output');generate(parser.parse_args().output)
