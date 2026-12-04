import argparse
from .common import load_config


def main():
    p=argparse.ArgumentParser(description='Emotion Video first-10s reproducible baseline suite')
    p.add_argument('command',choices=['prepare','smoke','train','analyze','audit'])
    p.add_argument('--config',default='configs/emotion_video_baselines/first10s.json')
    p.add_argument('--protocols',nargs='+',default=['A','B','C']);p.add_argument('--worker-id',type=int,default=0)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--device',default='cuda:0')
    a=p.parse_args();cfg=load_config(a.config)
    if a.command=='prepare':
        from .data import prepare
        prepare(cfg)
    elif a.command=='smoke':
        from .smoke import smoke
        smoke(cfg)
    elif a.command=='train':
        from .train import run_worker
        run_worker(cfg,a.protocols,a.worker_id,a.workers,a.device)
    elif a.command=='analyze':
        from .analysis import analyze
        analyze(cfg)
    else:
        from .audit import audit
        audit(cfg)

if __name__=='__main__':main()
