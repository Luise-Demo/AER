"""Train the selected current-only AER on its own frozen LDF source encoder."""
from __future__ import annotations

from pathlib import Path
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json
from src.body.models.reaching_context_adaptation import freeze
from src.body.trainers.reaching_phasec import restore
from src.body.trainers.reaching_phasec2_aer import AERExperiment
from src.body.trainers.reaching_phasec2_ldf_source import SOURCE_CONFIG, initial_ldf, require_future_selection


def selected_ldf_arm(lock: dict) -> dict:
    template = lock['selected_arms']['m3']
    return dict(template, id='ldf_'+template['id'].split('_', 1)[1], base='ldf')


class LDFAdapterExperiment(AERExperiment):
    def __init__(self, config: dict, fold: str, device: torch.device) -> None:
        _, self.current_selection = require_future_selection(config)
        super().__init__(config, fold, device)
        self.output = self.root / fold / 'partC/ldf_current'
        self.output.mkdir(parents=True, exist_ok=True)
        for path in (Path(__file__).resolve(), Path('src/body/trainers/reaching_phasec2_ldf_source.py').resolve(),
                     Path('src/body/models/reaching_phasec2_future.py').resolve(),
                     self.root / 'AER_SELECTION.json', self.root / 'PART_C_PROTOCOL_LOCK.json'):
            self.aer_dependencies[str(path)] = digest(path)
        for seed in (0, 1, 2):
            checkpoint = self.root / 'ldf_source' / f'seed{seed}/best_checkpoint.pt'
            record = read_json(checkpoint.parent / 'completed.json')
            assert record['status'] == 'completed' and record['checkpoint_sha256'] == digest(checkpoint)
            self.aer_dependencies[str(checkpoint)] = digest(checkpoint)

    def base(self, seed: int, kind: str):
        if kind != 'ldf':
            raise ValueError('This adapter branch must use its own LDF encoder')
        source_config, _ = load_config(SOURCE_CONFIG)
        model, _ = initial_ldf(source_config, seed, self.device)
        checkpoint = self.root / 'ldf_source' / f'seed{seed}/best_checkpoint.pt'
        record = read_json(checkpoint.parent / 'completed.json')
        assert record['checkpoint_sha256'] == digest(checkpoint)
        restore(checkpoint, model, self.device)
        return freeze(model)

    def model(self, arm: dict, seed: int):
        if arm != selected_ldf_arm(self.current_selection):
            raise ValueError('LDF must use the exact common current-selected AER configuration')
        # The parent resets shared initialization after this branch's source load.
        return super().model(arm, seed)
