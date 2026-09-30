"""Reproducible revision campaign. Run --help; imports never start training.

Completed jobs resume by content identity. An interrupted fit restarts that job;
its partial history/checkpoint remains available in the attempt directory.
Original models, CSV files, MAT files and manuscript sources are never written.
"""
from __future__ import annotations
import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import uuid
import numpy as np
import pandas as pd
import joblib
from revision_data import DEFAULT_RAW, ROOT, prepare, read_prepared, digest, sha, write_json, save_npz, invlog
from revision_metrics import evaluate, summarize, dtw_batch


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def code_identity():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('revision_*.py'))} | {'run_revision.py':sha(__file__)}


def hardware():
    import subprocess
    info = dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count())
    if os.name == 'nt':
        command = "[pscustomobject]@{CPU=(Get-CimInstance Win32_Processor).Name;RAM_GB=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,2);GPU=(Get-CimInstance Win32_VideoController).Name}|ConvertTo-Json -Compress"
        try: info.update(json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',command],text=True)))
        except (subprocess.SubprocessError,ValueError): pass
    info['packages'] = {p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','scikit-learn','tensorflow','xgboost','matplotlib']}
    return info


def metrics_write(frame, folder, prefix):
    frame.to_csv(folder/f'{prefix}_metrics.csv',index=False)
    summarize(frame).to_csv(folder/f'{prefix}_summary.csv',index=False)


def timed(fn, repeats=30):
    for _ in range(3): fn()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter(); fn(); values.append(time.perf_counter()-start)
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),p90=float(np.quantile(values,.9)),repeats=repeats)


class Campaign:
    def __init__(self,args):
        self.args=args
        self.out=Path(args.output).resolve()
        self.prepared=self.out/'data'
        self.manifest,self.data,self.splits=read_prepared(self.prepared)
        if bool(self.manifest['smoke']) != bool(args.smoke):
            raise ValueError('Smoke data and production data must have separate output directories')
        self.mu=np.asarray([r['mu'] for r in self.manifest['records']])
        self.settings=dict(dataset_id=self.manifest['dataset_id'],code=code_identity(),
                           epochs=args.epochs,batch=args.batch,seeds=args.seeds,threads=args.threads,
                           smoke=args.smoke,tf_device='CPU',xgb_configs=2 if args.smoke else 8,
                           xgb_trees=3 if args.smoke else 1500)
        path=self.out/'campaign.json'
        if path.exists() and read(path)['settings'] != self.settings:
            old=read(path)['settings']
            # A status-only runner addition is compatible with an interrupted
            # campaign. Core data/model/metric/report code changes remain fatal.
            old_code=old.get('code',{}); new_code=self.settings['code']
            only_runner_changed=(set(old_code)^set(new_code))==set() and all(
                old_code.get(k)==new_code.get(k) for k in old_code if k!='run_revision.py') and \
                old_code.get('run_revision.py')!=new_code.get('run_revision.py') and \
                {k:v for k,v in old.items() if k!='code'}=={k:v for k,v in self.settings.items() if k!='code'}
            if not only_runner_changed:
                raise ValueError('Campaign code/settings/data changed. Use a new --output directory; completed evidence is immutable.')
            print('[resume] runner-only status update detected; core campaign identity is unchanged',flush=True)
        if not path.exists():write_json(path,dict(settings=self.settings,hardware=hardware(),created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        self.jobs=self.out/'jobs'; self.jobs.mkdir(exist_ok=True)

    def neural(self,name='M1-concat',n=120,split='random',seed=1337,ablation='full'):
        from revision_models import build,reset,fit_scalers,prepare_inputs,prediction,EpochLog
        import tensorflow as tf
        run_id=f'{name}_N{n}_{split}_{ablation}_s{seed}'
        folder=self.jobs/run_id; folder.mkdir(exist_ok=True)
        done=folder/'complete.json'
        if done.exists():
            result=read(done)
            for file,hash_value in result['hashes'].items():
                if sha(folder/file)!=hash_value:raise ValueError(f'Corrupted completed artifact: {folder/file}')
            print(f'[resume] {run_id}',flush=True)
            return result
        attempt=folder/f'attempt-{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:6]}'
        attempt.mkdir()
        indices=self.splits[split]
        reset(seed)
        scalers=fit_scalers(self.data[n],self.mu,indices['train'])
        inputs,target=prepare_inputs(self.data[n],self.mu,scalers,ablation)
        model=build(name,n)
        select=lambda key:[x[indices[key]] for x in inputs]
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(attempt/'best.keras'),monitor='val_loss',save_best_only=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=20,min_lr=1e-7),
                   tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=30,restore_best_weights=True),
                   tf.keras.callbacks.TerminateOnNaN(),EpochLog(run_id,attempt/'history.json')]
        print(f'[fit] {run_id}: train/val/test={[len(indices[k]) for k in ("train","val","test")]}',flush=True)
        start=time.perf_counter()
        model.fit(select('train'),target[indices['train']],validation_data=(select('val'),target[indices['val']]),
                  epochs=self.args.epochs,batch_size=self.args.batch,shuffle=True,callbacks=callbacks,verbose=0)
        seconds=time.perf_counter()-start
        history=read(attempt/'history.json')
        if not history or not all(np.isfinite(r['loss']) and np.isfinite(r['val_loss']) for r in history):
            raise FloatingPointError(f'Non-finite training in {run_id}')
        model=tf.keras.models.load_model(attempt/'best.keras')
        val=prediction(model,select('val'),scalers)
        # Selection uses validation FMS error only, never held-out outcomes.
        from revision_data import symlog
        mask=self.data[n][indices['val'],:,3].astype(bool)
        error=(symlog(val)-symlog(self.data[n][indices['val'],:,2]))**2
        score=float(np.mean(np.sum(error*mask,axis=1)/mask.sum(axis=1)))
        one=[x[:1] for x in select('val')]
        direct=lambda:model(one,training=False).numpy()
        latency=timed(direct,3 if self.args.smoke else 30)
        def end_to_end():
            xx,_=prepare_inputs(self.data[n][indices['val'][:1]],self.mu[indices['val'][:1]],scalers,ablation)
            yy=model(xx,training=False).numpy()[...,0]
            return invlog(scalers['y'].inverse_transform(yy.reshape(-1,1)))
        total_latency=timed(end_to_end,3 if self.args.smoke else 30)
        shutil.copy2(attempt/'best.keras',folder/'best.keras')
        shutil.copy2(attempt/'history.json',folder/'history.json')
        joblib.dump(scalers,folder/'scalers.joblib')
        save_npz(folder/'validation_predictions.npz',indices=indices['val'],w=val)
        result=dict(run_id=run_id,name=name,n=n,split=split,seed=seed,ablation=ablation,
                    validation_mse=score,fit_seconds=seconds,epochs=len(history),best_epoch=int(np.argmin([r['val_loss'] for r in history])+1),
                    parameters=model.count_params(),model_bytes=(folder/'best.keras').stat().st_size,latency=latency,end_to_end_latency=total_latency,
                    attempt=str(attempt.relative_to(self.out)),hashes={f:sha(folder/f) for f in ['best.keras','scalers.joblib','history.json','validation_predictions.npz']})
        write_json(done,result)
        return result

    def test(self,run):
        folder=self.jobs/run['run_id']
        if (folder/'test_complete.json').exists():
            for file,hash_value in read(folder/'test_complete.json').items():
                if sha(folder/file)!=hash_value:raise ValueError(f'Test artifact changed: {folder/file}')
            return
        print(f'[evaluate] {run["run_id"]}',flush=True)
        n=run['n'];idx=self.splits[run['split']]['test']
        from revision_models import prepare_inputs,prediction
        scalers=joblib.load(folder/'scalers.joblib')
        inputs,_=prepare_inputs(self.data[n][idx],self.mu[idx],scalers,run['ablation'])
        if run['name']=='XGBoost':
            import xgboost as xgb
            flat=np.concatenate([inputs[0].reshape(len(idx),-1),inputs[1]],axis=1)
            values=[]
            for j in range(n):
                model=xgb.XGBRegressor();model.load_model(folder/f'target_{j:03d}.ubj');values.append(model.predict(flat))
            z=np.asarray(values).T
            pred=invlog(scalers['y'].inverse_transform(z.reshape(-1,1)).reshape(z.shape))
        else:
            import tensorflow as tf
            model=tf.keras.models.load_model(folder/'best.keras')
            pred=prediction(model,inputs,scalers)
        save_npz(folder/'test_predictions.npz',indices=idx,w=pred)
        frame=evaluate(pred,idx,self.data[n],self.manifest,self.prepared,n,run['run_id'])
        training_mu=np.sort(self.mu[self.splits[run['split']]['train']])
        positions=np.searchsorted(training_mu,frame.mu.to_numpy())
        lower=training_mu[np.maximum(positions-1,0)]
        upper=training_mu[np.minimum(positions,len(training_mu)-1)]
        frame['distance_to_training_mu']=np.minimum(abs(frame.mu.to_numpy()-lower),abs(frame.mu.to_numpy()-upper))
        frame['training_mu_min']=float(training_mu[0]);frame['training_mu_max']=float(training_mu[-1])
        metrics_write(frame,folder,'test')
        write_json(folder/'test_complete.json',{f:sha(folder/f) for f in ['test_predictions.npz','test_metrics.csv','test_summary.csv']})

    def xgboost(self):
        import xgboost as xgb
        from revision_models import fit_scalers,prepare_inputs
        from revision_data import symlog
        folder=self.jobs/'XGBoost_N120_random_full_s1337';folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            result=read(folder/'complete.json')
            for file,value in result['hashes'].items():
                if sha(folder/file)!=value:raise ValueError('Corrupted XGBoost artifact')
            return result
        indices=self.splits['random'];tr,va=indices['train'],indices['val']
        scalers=fit_scalers(self.data[120],self.mu,tr)
        inputs,target=prepare_inputs(self.data[120],self.mu,scalers)
        flat=np.concatenate([inputs[0].reshape(len(self.mu),-1),inputs[1]],axis=1)
        configs=[dict(max_depth=d,learning_rate=lr,min_child_weight=mc) for d in (3,6) for lr in (.03,.1) for mc in (1,5)]
        if self.args.smoke:configs=configs[:2]
        trials=[];best=np.inf;campaign_start=time.perf_counter()
        for c,config in enumerate(configs):
            trial=folder/f'trial_{c:02d}';trial.mkdir(exist_ok=True)
            if (trial/'complete.json').exists():
                row=read(trial/'complete.json');z=np.load(trial/'validation.npy')
            else:
                start=time.perf_counter();z=np.empty((len(va),120));trees=[]
                for j in range(120):
                    train=tr[target[tr,j,1].astype(bool)]; valid=va[target[va,j,1].astype(bool)]
                    if len(train)<2:raise ValueError(f'XGBoost target {j}: fewer than two observed training labels')
                    config_j=dict(config,n_estimators=3 if self.args.smoke else 1500,tree_method='hist',
                                  n_jobs=self.args.threads,random_state=1337,objective='reg:squarederror',subsample=.9,colsample_bytree=.9)
                    if len(valid):config_j['early_stopping_rounds']=2 if self.args.smoke else 50
                    model=xgb.XGBRegressor(**config_j)
                    model.fit(flat[train],target[train,j,0],eval_set=[(flat[valid],target[valid,j,0])] if len(valid) else None,verbose=False)
                    z[:,j]=model.predict(flat[va]);model.save_model(trial/f'target_{j:03d}.ubj')
                    trees.append(int(model.get_booster().num_boosted_rounds()))
                log_pred=scalers['y'].inverse_transform(z.reshape(-1,1)).reshape(z.shape)
                mask=target[va,:,1].astype(bool)
                error=(log_pred-symlog(self.data[120][va,:,2]))**2
                row=dict(config=config,validation_mse=float(np.mean(np.sum(error*mask,axis=1)/mask.sum(axis=1))),
                         fit_seconds=time.perf_counter()-start,trees=trees,index=c)
                np.save(trial/'validation.npy',z);write_json(trial/'complete.json',row)
            trials.append(row)
            print(f'[XGBoost {c+1}/{len(configs)}] validation MSE={row["validation_mse"]:.6g}',flush=True)
            if row['validation_mse']<best:
                best=row['validation_mse'];winner=c
        selected=trials[winner]
        for j in range(120):shutil.copy2(folder/f'trial_{winner:02d}'/f'target_{j:03d}.ubj',folder/f'target_{j:03d}.ubj')
        models=[]
        for j in range(120):
            model=xgb.XGBRegressor();model.load_model(folder/f'target_{j:03d}.ubj');models.append(model)
        latency=timed(lambda:np.array([m.predict(flat[va[:1]]) for m in models]),3 if self.args.smoke else 30)
        def end_to_end():
            xx,_=prepare_inputs(self.data[120][va[:1]],self.mu[va[:1]],scalers)
            ff=np.concatenate([xx[0].reshape(1,-1),xx[1]],axis=1)
            zz=np.array([m.predict(ff) for m in models]).T
            return invlog(scalers['y'].inverse_transform(zz.reshape(-1,1)))
        total_latency=timed(end_to_end,3 if self.args.smoke else 30)
        joblib.dump(scalers,folder/'scalers.joblib');write_json(folder/'search.json',trials)
        files=['scalers.joblib','search.json']+[f'target_{j:03d}.ubj' for j in range(120)]
        result=dict(run_id=folder.name,name='XGBoost',n=120,split='random',ablation='full',seed=1337,
                    validation_mse=best,fit_seconds=selected['fit_seconds'],search_seconds=sum(r['fit_seconds'] for r in trials),
                    epochs=None,parameters=None,model_bytes=sum((folder/f'target_{j:03d}.ubj').stat().st_size for j in range(120)),latency=latency,end_to_end_latency=total_latency,
                    selected_config=selected['config'],hashes={f:sha(folder/f) for f in files})
        write_json(folder/'complete.json',result)
        return result

    def run(self):
        from revision_audit import audit
        audit(self.out)
        seeds=self.args.seeds
        reference=self.neural(seed=seeds[0])
        candidates=[self.neural(name=name,seed=seeds[0]) for name in ['M4-concat','M4-film','M1-film']]
        # Nearest validation score, predeclared independently of test outcomes.
        closest=min(candidates,key=lambda r:abs(r['validation_mse']-reference['validation_mse']))
        write_json(self.out/'selection.json',dict(rule='closest absolute validation symlog-MSE to M1-concat among M4-concat, M4-film and M1-film',
                    reference=reference['run_id'],comparator=closest['name'],candidate_scores={r['name']:r['validation_mse'] for r in candidates},
                    chosen_before_test=True))
        runs=[reference,*candidates]
        for seed in seeds[1:]:
            runs.extend([self.neural(seed=seed),self.neural(name=closest['name'],seed=seed)])
        runs.extend(self.neural(split=f'B{i}') for i in range(1,5))
        runs.extend(self.neural(n=n) for n in (90,150))
        runs.extend(self.neural(ablation=a) for a in ['no_velocity','no_edge','no_mu','time_indentation'])
        runs.append(self.xgboost())
        write_json(self.out/'run_inventory.json',runs)
        for run in runs:self.test(run)
        idx=self.splits['random']['test']
        oracle=self.out/'oracle';oracle.mkdir(exist_ok=True)
        for n in (90,120,150):
            frame=evaluate(self.data[n][idx,:,2],idx,self.data[n],self.manifest,self.prepared,n,f'FMS-oracle-{n}',oracle=True)
            metrics_write(frame,oracle,f'N{n}')
        from revision_report import generate
        generate(self.out)
        write_json(self.out/'COMPLETE.json',dict(dataset_id=self.manifest['dataset_id'],smoke=self.args.smoke,
                    campaign_sha256=sha(self.out/'campaign.json'),completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        print(f'Campaign complete. Reports and manuscript fragments: {self.out}',flush=True)


@contextlib.contextmanager
def lock(output):
    """OS advisory lock releases after crashes; no unsafe stale-PID heuristic."""
    output.mkdir(parents=True,exist_ok=True)
    with open(output/'.run.lock','a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:raise RuntimeError(f'Another campaign owns {output}') from exc
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','prepare','report','status'])
    parser.add_argument('--raw-root',default=str(DEFAULT_RAW))
    parser.add_argument('--output',default=str(ROOT/'results/revision/R1'))
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--epochs',type=int,default=2000)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1337,1338,1339,1340,1341])
    parser.add_argument('--smoke',action='store_true',help='48 native records, 1 epoch, 2 seeds; requires an isolated output directory')
    args=parser.parse_args(argv)
    if args.threads<1 or args.epochs<1 or args.batch<1:parser.error('threads, epochs and batch must be positive')
    if args.seeds[0]!=1337 or len(set(args.seeds))!=len(args.seeds):parser.error('Seeds must be unique and start with 1337')
    if args.smoke:
        args.epochs=1;args.seeds=[1337,1338]
        if Path(args.output).resolve()==(ROOT/'results/revision/R1').resolve():parser.error('--smoke requires a different --output')
    elif len(args.seeds)<5:parser.error('Production uncertainty assessment requires at least five seeds')
    output=Path(args.output).resolve()
    if args.command=='status':
        print(f'Output: {output}')
        if not output.exists():
            print('No campaign output exists.')
            return
        complete=output/'COMPLETE.json'
        print('Campaign complete:', complete.exists())
        jobs=output/'jobs'
        if not jobs.exists():
            print('No jobs have started.')
            return
        for folder in sorted(jobs.iterdir()):
            if not folder.is_dir(): continue
            done=folder/'complete.json'; test=folder/'test_complete.json'
            attempts=sorted(folder.glob('attempt-*/history.json'), key=lambda p:p.stat().st_mtime)
            epoch='--'; val='--'
            if attempts:
                try:
                    history=json.loads(attempts[-1].read_text(encoding='utf-8'))
                    if history:
                        epoch=str(history[-1].get('epoch','--')); val=f"{history[-1].get('val_loss',float('nan')):.6g}"
                except (OSError,ValueError,TypeError): pass
            print(f'{folder.name}: fit={done.exists()} test={test.exists()} attempts={len(attempts)} last_epoch={epoch} last_val_loss={val}')
        return
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
    os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
    os.environ['OMP_NUM_THREADS']=str(args.threads)
    os.environ['TF_NUM_INTRAOP_THREADS']=str(args.threads)
    os.environ['TF_NUM_INTEROP_THREADS']='1'
    with lock(output):
        if args.command=='report':
            from revision_report import generate
            generate(output);return
        start=time.perf_counter()
        prepare(args.raw_root,output/'data',limit=48 if args.smoke else None)
        write_json(output/'prepare_timing.json',dict(last_invocation_seconds=time.perf_counter()-start,
                                                   note='May use compact cache; not total historical extraction time'))
        if args.command=='run':Campaign(args).run()


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc()
        print('Stopped without discarding completed jobs. Correct the cause and rerun the same command; use a new output after changing campaign code/settings.',file=sys.stderr)
        sys.exit(1)
