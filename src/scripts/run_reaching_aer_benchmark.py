"""Thin benchmark CLI: commands preserve independent phase locks."""
from __future__ import annotations
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['init', 'qc', 'matrix', 'pilot', 'development-pilot', 'audit','finish'])
    parser.add_argument('--root', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--final',action='store_true')
    args = parser.parse_args()
    from src.body.trainers.reaching_aer_benchmark import preflight
    if args.command == 'init':
        preflight.initialize()
        return
    if args.root is None:
        parser.error('--root is required')
    if args.command == 'qc':
        preflight.qc(args.root)
    elif args.command == 'matrix':
        from src.body.trainers.reaching_aer_benchmark.matrix import build_matrix
        build_matrix(args.root)
    elif args.command == 'pilot':
        from src.body.trainers.reaching_aer_benchmark.runtime import pilot
        pilot(args.root, args.device)
    elif args.command == 'development-pilot':
        from src.body.trainers.reaching_aer_benchmark.workflow import development_pilot
        development_pilot(args.root)
    elif args.command == 'audit':
        from src.body.evaluation.reaching_aer_benchmark.audit import audit
        audit(args.root,final=args.final)
    elif args.command == 'finish':
        import os
        if not os.environ.get('TMUX'):
            raise RuntimeError('Formal finish requires tmux')
        from src.body.trainers.reaching_aer_benchmark.finish import run
        run(args.root)


if __name__ == '__main__':
    main()
