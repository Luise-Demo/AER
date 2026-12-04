"""Matched E1 source-family controls using the unchanged C.1 optimizer protocol."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn

from src.body.data.reaching_phasec import digest, read_json, write_json, stable_seed
from src.body.models.reaching_context_adaptation import ContextOE, freeze
from src.body.models.reaching_phasec1_encoder import ContextEncoderAdapter
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_encoder import EncoderExperiment


def e1_arm(source: str, *, frozen: bool = False) -> dict:
    if source not in ('m3', 'm6'):
        raise ValueError('Matched Part A requires the formal M3/M6 families')
    return dict(id=f'{source}_' + ('frozen' if frozen else 'E1_r8_d6_o1'),
        family='frozen' if frozen else 'encoder', base=source, objective='current',
        location='Frozen' if frozen else 'E1', rank=0 if frozen else 8,
        dof=0 if frozen else 6, use_o=not frozen)


class MatchedE1Experiment(EncoderExperiment):
    def __init__(self, config: dict, fold: str, device: torch.device) -> None:
        super().__init__(config, fold, device)
        if self.root != Path(config['outputs']['phaseC2_root']).resolve():
            raise RuntimeError('Phase C.2 must use its own output root')
        self.output = self.root / fold / 'partA'
        self.output.mkdir(parents=True, exist_ok=True)
        provenance = self.root / 'PHASEC2_PROVENANCE_AUDIT.json'
        self.encoder_spec['phaseC2_dependencies'] = {
            str(p.resolve()): digest(p) for p in (Path(__file__), provenance,
                self.root / 'PHASEC2_DESIGN_REVIEW.md')}

    def model(self, arm: dict, seed: int) -> nn.Module:
        # Exclude source family from initialization seed to pair shared E1 tensors.
        base = self.base(seed, arm['base'])
        set_seed(stable_seed('phaseC1_E_initialization', self.fold, seed, 'E1', 8, 6, True))
        if arm['family'] == 'frozen':
            return freeze(ContextOE(base, self.audit['normalization'],
                use_o=False, use_e=False).to(self.device))
        return ContextEncoderAdapter(base, self.audit['normalization'], 'E1', 8, 6, True,
            self.encoder_spec['context_width'], self.encoder_spec['context_head_width']).to(self.device)

    @torch.no_grad()
    def validation(self, model: nn.Module, arm: dict, seed: int, directory: Path):
        # The old dispatcher interprets unknown source families as future models.
        return super().validation(model, {**arm, 'base': 'm6'}, seed, directory)

    @torch.no_grad()
    def predict(self, data, split, origins, model, context, horizons,
                *, parameters=None, identity: bool = False):
        if horizons != [0]:
            raise ValueError('Part A predicts current only; future identity is a separate diagnostic')
        return super().predict(data, split, origins, model, context, horizons,
            parameters=parameters, identity=True)

    def fit(self, model: nn.Module, arm: dict, seed: int) -> Path:
        if arm['family'] != 'frozen':
            return super().fit(model, arm, seed)
        directory = self.output / 'models' / arm['id'] / f'seed{seed}'
        path, marker = directory / 'best_checkpoint.pt', directory / 'completed.json'
        contract = dict(arm=arm, seed=seed, dependencies=self.encoder_spec['phaseC2_dependencies'])
        if marker.exists():
            record = read_json(marker)
            if record['contract'] != contract or record['checkpoint_sha256'] != digest(path):
                raise RuntimeError('Frozen baseline changed')
            restore(path, model, self.device)
        else:
            checkpoint(path, model, contract=contract)
            write_json(marker, dict(status='completed', at=timestamp(), contract=contract,
                checkpoint_sha256=digest(path), offline_training_seconds=0,
                source_frozen=True, trained=False))
        return path
