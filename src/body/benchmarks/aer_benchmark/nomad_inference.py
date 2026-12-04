"""Python3.7 frozen inference; tolerate unused lazy Keras containers in TF2.0."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time
from nomad_runner import initialize


def deterministic_output(model,x):
    import tensorflow as tf
    from lfads_tf2.tuples import LFADSInput
    model.training.assign(False)
    value=LFADSInput(tf.convert_to_tensor(x),tf.zeros(x.shape[:-1]+(0,)),
        tf.fill((len(x),),''),tf.zeros(x.shape[:-1]+(2,)))
    configs=[]
    for cfg in (model.cfg,model.decoder.rnn.cell.cfg_node):
        if all(id(cfg)!=id(other) for other in configs):configs.append(cfg)
    flags=[cfg.MODEL.SAMPLE_POSTERIORS for cfg in configs]
    try:
        for cfg in configs:cfg.defrost();cfg.MODEL.SAMPLE_POSTERIORS=False;cfg.freeze()
        return model(value)
    finally:
        for cfg,flag in zip(configs,flags):cfg.defrost();cfg.MODEL.SAMPLE_POSTERIORS=flag;cfg.freeze()


def behavior_prediction(model,x,source=None):
    output=deterministic_output(model,x)
    if source is None:
        return output.predicted_behavior.numpy()
    # AlignedBehaviorLFADS.call intentionally bypasses BehaviorLFADS.call and
    # returns LFADSOutput.behavior as the INPUT placeholder. The author demo
    # decodes aligned generator states with a frozen Day0 decoder. Our registered
    # no-history current readout is the trained, frozen Day0 map2behavior.
    return source.map2behavior(getattr(output,source.cfg.TRAIN.DECODE.FROM)).numpy()


def built_variables(model):
    # TF2.0 Model.weights raises on an unused Sequential left tracked during
    # subclass construction. Traverse owned variables without building or
    # changing that unused layer. Include recurrent cells and direct state.
    variables=[];seen=set()
    for module in [model]+list(model.submodules):
        for variable in list(getattr(module,'_trainable_weights',[]))+list(getattr(module,'_non_trainable_weights',[])):
            if id(variable) not in seen:
                variables.append(variable);seen.add(id(variable))
    if not variables:
        raise AssertionError('No built model variables found')
    return variables


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['predict'])
    parser.add_argument('--vendor',type=Path,required=True);parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--arrays',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--aligned',action='store_true')
    args=parser.parse_args();np,tf=initialize(args.vendor,args.seed);started=time.perf_counter()
    if args.aligned:
        from nomad.models import AlignLFADS
        owner=AlignLFADS(align_dir=str(args.directory));model=owner.lfads_dayk;source=owner.lfads_day0
    else:
        from lfads_tf2.subclasses.behavior.models import BehaviorLFADS
        model=BehaviorLFADS(model_dir=str(args.directory));source=None
    model.trainable=False
    with np.load(str(args.arrays),allow_pickle=False) as arrays:
        x=arrays['query_x']
        behavior_prediction(model,x[:1],source)
        variables=built_variables(model)+(built_variables(source) if source is not None else [])
        before=[v.numpy().copy() for v in variables]
        latency=[]
        for repeat in range(12):
            tick=time.perf_counter();behavior_prediction(model,x[:1],source)
            if repeat>=2:latency.append(time.perf_counter()-tick)
        pred=np.concatenate([behavior_prediction(model,b,source)[:,-1] for b in np.array_split(x,max(1,int(np.ceil(len(x)/128))))])
    after=built_variables(model)+(built_variables(source) if source is not None else [])
    if len(after)!=len(variables) or any(id(a)!=id(b) for a,b in zip(variables,after)) or not all(np.array_equal(a,b.numpy()) for a,b in zip(before,after)):
        raise AssertionError('Frozen inference changed or added model variables')
    if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite frozen prediction')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.save(str(args.output.with_suffix('.npy')),pred)
    result=dict(predictions=len(pred),finite=True,frozen_weights_unchanged=True,
        batch1_inference_s=float(np.mean(latency)),batch1_repeats=10,batch1_warmup=2,build_forward_before_timing=1,
        includes_io_or_transfer=False,neural_history_bins=int(x.shape[1]),
        built_model_variable_elements=int(sum(np.prod(v.shape) for v in variables)),
        dispatcher='frozen inference bridge;unchanged author forward and checkpoint',
        behavior_readout='frozen source map2behavior on aligned states' if source is not None else 'source BehaviorLFADS current readout',
        tensorflow=tf.__version__,python=sys.version,elapsed_s=time.perf_counter()-started,
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)


if __name__=='__main__':main()
