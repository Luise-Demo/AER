"""Python 3.7 subprocess entrypoint for the pinned, unmodified NoMAD source.

No project torch modules are imported into the legacy TensorFlow environment.
Inputs are explicit arrays; adaptation files must contain neural arrays only.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import resource

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # This runner is explicitly CPU-authorized.
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')


def initialize(vendor, seed):
    sys.path[:0] = [str(vendor/'lfads_tf2'), str(vendor/'nomad')]
    import numpy as np
    import tensorflow as tf
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    return np, tf


def forward(model, x):
    import numpy as np
    import tensorflow as tf
    from lfads_tf2.tuples import LFADSInput
    model.training.assign(False)
    value = LFADSInput(tf.convert_to_tensor(x), tf.zeros(x.shape[:-1]+(0,)),
                       tf.fill((len(x),), ''), tf.zeros(x.shape[:-1]+(2,)))
    configs=[]
    for cfg in (model.cfg,model.decoder.rnn.cell.cfg_node):
        if all(id(cfg)!=id(other) for other in configs):
            configs.append(cfg)
    flags=[cfg.MODEL.SAMPLE_POSTERIORS for cfg in configs]
    try:
        for cfg in configs:
            cfg.defrost();cfg.MODEL.SAMPLE_POSTERIORS=False;cfg.freeze()
        return model(value).predicted_behavior.numpy()
    finally:
        for cfg,flag in zip(configs,flags):
            cfg.defrost();cfg.MODEL.SAMPLE_POSTERIORS=flag;cfg.freeze()


def base_config(vendor, directory, bins, batch):
    from lfads_tf2.subclasses.behavior.defaults import get_cfg_defaults
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(vendor/'demo/configs/lfads.yaml'))
    cfg.MODEL.DATA_DIM = 96
    cfg.MODEL.BEHAVIOR_DIM = 2
    cfg.MODEL.SEQ_LEN = bins
    cfg.MODEL.NORMALIZE = False
    cfg.MODEL.SAMPLE_POSTERIORS = True
    cfg.TRAIN.MODEL_DIR = str(directory)
    cfg.TRAIN.OVERWRITE = False
    cfg.TRAIN.BATCH_SIZE = batch
    cfg.TRAIN.DATA.AUGMENT.JITTER_WIDTH = 0
    cfg.TRAIN.USE_TB = False
    cfg.TRAIN.TUNE_MODE = True
    # Public eager mode avoids the author's pandas/.numpy() validation side
    # effects inside tf.function. No author source or gradient rule is replaced.
    cfg.TRAIN.EAGER_MODE = True
    cfg.TRAIN.LR.DECAY = 1.0
    cfg.TRAIN.MAX_EPOCHS = 10001
    cfg.TRAIN.PATIENCE = 10001
    # Fixed compact training schedule; demo uses a 100-epoch ramp.
    cfg.TRAIN.L2.INCREASE_EPOCH = 10
    cfg.TRAIN.KL.INCREASE_EPOCH = 10
    cfg.TRAIN.DECODE.INCREASE_EPOCH = 10
    return cfg


def train(args, arrays, *, updates=None):
    import numpy as np
    import h5py
    from lfads_tf2.subclasses.behavior.models import BehaviorLFADS
    from lfads_tf2.tuples import LoadableData
    tx, ty, vx, vy = [arrays[k] for k in ('train_x','train_y','valid_x','valid_y')]
    cfg = base_config(args.vendor, args.directory, tx.shape[1], min(args.batch, len(tx)))
    # The author constructor always loads a dataset before accepting public
    # array-based epochs. Its startup fixture contains permitted SOURCE data only.
    startup=args.directory.with_name(args.directory.name+'_source_startup')
    startup.mkdir(parents=True,exist_ok=True)
    with h5py.File(str(startup/'lfads_source.h5'),'w') as f:
        for name,value in [('train_data',tx[:2]),('valid_data',vx[:2]),
                           ('train_behavior',ty[:2]),('valid_behavior',vy[:2])]:
            f[name]=value
        f['train_inds']=np.arange(2);f['valid_inds']=np.arange(2,4)
    cfg.TRAIN.DATA.DIR=str(startup)
    cfg.TRAIN.DATA.PREFIX='lfads_'
    model = BehaviorLFADS(cfg_node=cfg)
    forward(model,tx[:2])  # Build subclass layers before eager trainable_variables.
    best, history, step_times = float('inf'), [], []
    cap = args.updates if updates is None else updates
    # Each public train_epoch receives one reproducibly sampled training batch.
    # This makes the update cap exact, independently of source cohort size.
    for step in range(cap):
        tick=time.perf_counter()
        ids = np.random.randint(len(tx), size=cfg.TRAIN.BATCH_SIZE)
        with (args.directory/'source_sampling.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(update=step+1,sequence_indices=ids.tolist()))+'\n')
        # Source validation is fixed and disjoint, never target behavior.
        # Native bookkeeping validation uses a fixed permitted two-example
        # fixture; actual selection below uses every registered validation group.
        # With fixed LR and no early stopping it cannot select or change training.
        data = LoadableData({'':tx[ids]}, {'':vx[:2]}, None, None,
                            {'':ty[ids]}, {'':vy[:2]}, None, None)
        model.train_epoch(loadable_data=data)
        step_times.append(time.perf_counter()-tick)
        if (step+1)%100==0 or step+1==cap:
            pred = np.concatenate([forward(model, v)[:, -1] for v in np.array_split(vx, max(1, int(np.ceil(len(vx)/128))))])
            groups=arrays['valid_groups'] if 'valid_groups' in arrays else np.zeros(len(vx),int)
            scores=[]
            for group in np.unique(groups):
                truth=vy[groups==group,-1];prediction=pred[groups==group]
                sst=np.square(truth-truth.mean(0)).sum(0)
                if np.all(sst>0):
                    scores.append(float(np.mean(1-np.square(truth-prediction).sum(0)/sst)))
            score=-float(np.mean(scores)) if scores else float('nan')
            history.append({'updates':step+1, 'source_validation_session_mean_r2':-score})
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite LFADS source validation')
            if score < best:
                best = score
                model.save_weights(str(args.directory/'selected_weights'))
    model.load_weights(str(args.directory/'selected_weights'))
    # AlignLFADS loads the most-recent author checkpoint; publish selected weights
    # there using its own checkpoint manager, with optimizer/training provenance.
    model.mrc_manager.save(checkpoint_number=int(model.cur_epoch.numpy()))
    model.lve_manager.save(checkpoint_number=int(model.cur_epoch.numpy()))
    return model, dict(updates=cap, history=history,
                       mean_step_s_after_two_warmups=float(np.mean(step_times[2:])) if cap>2 else None,
                       source_validation_sequences=len(vx),batch_size=cfg.TRAIN.BATCH_SIZE,
                       lfads_optimizer_updates=int(model.optimizer.iterations.numpy()),
                       behavior_optimizer_updates=int(model.behavior_optimizer.iterations.numpy()),
                       source_learning_rate=float(model.cfg.TRAIN.LR.INIT),
                       behavior_learning_rate=float(model.cfg.TRAIN.LR.DECODER),
                       shared_parameters=int(sum(np.prod(v.shape) for v in model.weights)))


def adapt(args, arrays, *, epochs=None):
    import numpy as np
    import tensorflow as tf
    from nomad.models import AlignLFADS
    from nomad.defaults import get_cfg_defaults
    from nomad.tuples import AlignInput
    if set(arrays.files if hasattr(arrays, 'files') else arrays) != {'source_train','source_valid','target_train','target_valid'}:
        raise PermissionError('No labels or query arrays may enter NoMAD adaptation')
    sx, sv, tx, tv = [arrays[k] for k in ('source_train','source_valid','target_train','target_valid')]
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(args.vendor/'demo/configs/nomad.yaml'))
    cfg.MODEL.DATA_DIM = 96
    cfg.MODEL.SEQ_LEN = tx.shape[1]
    cfg.MODEL.SAMPLE_POSTERIORS = True
    cfg.TRAIN.MODEL_DIR = str(args.source)
    cfg.TRAIN.ALIGN_DIR = str(args.directory)
    cfg.TRAIN.OVERWRITE = False
    cfg.TRAIN.BATCH_SIZE = min(args.batch, len(tx), len(sx))
    cfg.TRAIN.VALID_BATCH_SIZE = min(args.batch, len(tv), len(sv))
    cfg.TRAIN.USE_TB = False
    cfg.TRAIN.LR.DECAY = 1.0
    cfg.TRAIN.NLL.INCREASE_EPOCH = 10
    model = AlignLFADS(cfg_node=cfg)
    model.load_datasets(AlignInput(sx, sv, tx, tv, np.arange(len(sx)), np.arange(len(sv)),
                                   np.arange(len(tx)), np.arange(len(tv))))
    cap = args.updates if epochs is None else epochs
    history,step_times = [],[]
    before=[v.numpy().copy() for v in model.lfads_day0.weights]
    best=float('inf')
    for step in range(cap):
        tick=time.perf_counter()
        # One registered optimization update per iteration, rather than a
        # context-length-dependent number hidden behind an epoch count.
        model.cur_epoch.assign_add(1)
        model.update_ramping_weights()
        # The pinned native dispatcher declares four input arguments for a
        # three-argument _step. Call the unchanged author objective/gradient step
        # directly from this explicitly named project dispatcher instead.
        ids=np.random.randint(len(tx),size=cfg.TRAIN.BATCH_SIZE)
        source_ids=np.random.randint(len(sx),size=len(ids))
        with (args.directory/'target_sampling.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(update=step+1,source_indices=source_ids.tolist(),target_indices=ids.tolist()))+'\n')
        model._step(tf.convert_to_tensor(sx[source_ids]),tf.convert_to_tensor(tx[ids]),validation=False)
        if (step+1)%10==0 or step+1==cap:
            for begin in range(0,len(tv),cfg.TRAIN.VALID_BATCH_SIZE):
                target_batch=tv[begin:begin+cfg.TRAIN.VALID_BATCH_SIZE]
                source_ids=np.arange(begin,begin+len(target_batch))%len(sv)
                model._step(tf.convert_to_tensor(sv[source_ids]),tf.convert_to_tensor(target_batch),validation=True)
            result={k:float(v.result().numpy()) for k,v in model.all_metrics.items()}
            for metric in model.all_metrics.values():
                metric.reset_states()
            score=result['val_kl']+cfg.TRAIN.NLL.WEIGHT*result['val_nll']
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite neural-only NoMAD validation')
            history.append(dict(result,update=step+1,selection_neural_cost=score))
            if score<best:
                best=score;model.lve_manager.save(checkpoint_number=step+1)
        step_times.append(time.perf_counter()-tick)
    model.mrc_manager.save(checkpoint_number=cap)
    model.is_trained=True
    model.restore_weights(lve=True)
    if not all(np.array_equal(old,v.numpy()) for old,v in zip(before,model.lfads_day0.weights)):
        raise AssertionError('NoMAD changed the frozen source model')
    return model, dict(updates=cap, history=history, labels_used=False,
        mean_step_s_after_two_warmups=float(np.mean(step_times[2:])) if cap>2 else None,
        dispatch='project_eager_dispatch_of_unchanged_author_step',native_train_epoch_compatible=False,
        selection='fixed full-strength KL + 10*NLL on budget-internal neural validation',
        frozen_source_unchanged=True,
        target_optimizer_updates=int(model.lfads_dayk.optimizer.iterations.numpy()),
        target_learning_rate=float(cfg.TRAIN.LR.INIT),
        target_trainable_parameters=int(sum(np.prod(v.shape) for v in model.trainable_vars)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check','train','adapt','predict'])
    parser.add_argument('--vendor', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--arrays', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--aligned', action='store_true')
    args = parser.parse_args()
    np, tf = initialize(args.vendor, args.seed)
    started = time.perf_counter()
    if args.action=='check':
        x = np.random.poisson(.3, (32, 20, 96)).astype('float32')
        y = np.stack((x[:,:,0]-.3, x[:,:,1]-.3), axis=-1)
        model, result = train(args, dict(train_x=x[:24], train_y=y[:24], valid_x=x[24:], valid_y=y[24:]), updates=2)
        first = forward(model, x[24:])
        again = forward(model, x[24:][::-1])[::-1]
        if not np.allclose(first, again, atol=1e-5):
            raise AssertionError('LFADS finite-window reset is not deterministic')
        args.source, args.directory = args.directory, args.directory.with_name(args.directory.name+'_align')
        aligned, adaptation = adapt(args, dict(source_train=x[:24], source_valid=x[24:],
            target_train=x[:24]+np.random.binomial(1,.1,x[:24].shape).astype('float32'), target_valid=x[24:]), epochs=2)
        pred = forward(aligned.lfads_dayk, x[24:])
        if pred.shape != (8,20,2) or not np.isfinite(pred).all():
            raise AssertionError('NoMAD prediction failed')
        from lfads_tf2.subclasses.behavior.models import BehaviorLFADS
        from nomad.models import AlignLFADS
        reloaded_source=BehaviorLFADS(model_dir=str(args.source))
        reloaded_target=AlignLFADS(align_dir=str(args.directory))
        reloaded_source.trainable=False
        reloaded_target.trainable=False
        source_again=forward(reloaded_source,x[24:])
        target_again=forward(reloaded_target.lfads_dayk,x[24:])
        np.testing.assert_allclose(first,source_again,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(pred,target_again,rtol=1e-6,atol=1e-6)
        np.savez_compressed(str(args.output.with_suffix('.fixture.npz')),query_x=x[24:],
                            source_prediction=first[:,-1],target_prediction=pred[:,-1])
        result.update(status='synthetic_author_operator_training_with_project_dispatch_passed', adaptation=adaptation,
            paper_performance_reproduction=False, reset_max_abs=float(np.max(abs(first-again))),
            saved_source_reload_max_abs=float(np.max(abs(first-source_again))),
            saved_target_reload_max_abs=float(np.max(abs(pred-target_again))))
    elif args.action=='train':
        with np.load(str(args.arrays), allow_pickle=False) as values:
            _, result = train(args, values)
    elif args.action=='adapt':
        with np.load(str(args.arrays), allow_pickle=False) as values:
            _, result = adapt(args, values)
    else:
        if args.aligned:
            from nomad.models import AlignLFADS
            owner = AlignLFADS(align_dir=str(args.directory))
            owner.restore_weights(lve=True)
            model = owner.lfads_dayk
        else:
            from lfads_tf2.subclasses.behavior.models import BehaviorLFADS
            model = BehaviorLFADS(model_dir=str(args.directory))
        model.trainable=False
        before=[v.numpy().copy() for v in model.weights]
        with np.load(str(args.arrays), allow_pickle=False) as values:
            x = values['query_x']
            latency=[]
            for repeat in range(12):
                tick=time.perf_counter(); forward(model,x[:1])
                if repeat>=2:
                    latency.append(time.perf_counter()-tick)
            pred = np.concatenate([forward(model, b)[:, -1] for b in np.array_split(x, max(1, int(np.ceil(len(x)/128))))])
        if not all(np.array_equal(old,v.numpy()) for old,v in zip(before,model.weights)):
            raise AssertionError('Frozen query inference changed model weights')
        np.save(str(args.output.with_suffix('.npy')), pred)
        result = dict(predictions=len(pred), finite=bool(np.isfinite(pred).all()),
            batch1_inference_s=float(np.mean(latency)),batch1_repeats=10,batch1_warmup=2,
            includes_io_or_transfer=False,neural_history_bins=int(x.shape[1]),frozen_weights_unchanged=True)
    result.update(tensorflow=tf.__version__, python=sys.version, elapsed_s=time.perf_counter()-started,
                  process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__=='__main__':
    main()
