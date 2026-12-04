"""GRU future controls with the same finite context bank and adaptation objective."""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.models.reaching_context_adaptation import trainable_count, match_gru_budget
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU
from src.body.models.reaching_phasec1_flow import behavior_loss, selection_horizons
from src.body.trainers.reaching import set_seed
from src.body.trainers.reaching_phasec import checkpoint, restore, restore_rng, physical_metrics
from src.body.trainers.reaching_phasec1 import DevelopmentExperiment, timestamp
from src.body.trainers.reaching_phasec1_contextf import FlowAdaptationExperiment, training_context_seed, training_schedule
from src.body.data.reaching_phasec import stable_seed


class MatchedFlowGRUExperiment(DevelopmentExperiment):
    def __init__(self, flow: FlowAdaptationExperiment, budget: str) -> None:
        super().__init__(flow.config, flow.fold, flow.device)
        if budget not in ('11', 'matched'):
            raise ValueError(budget)
        self.flow, self.budget = flow, budget
        self.output = flow.output / 'gru_controls'
        self.output.mkdir(parents=True, exist_ok=True)
        self.arm = dict(id=f'gru_{flow.track}_finite_{budget}', family='gru', base='gru_future',
            path='full', dof=11 if budget == '11' else flow.rank+flow.e_arm['dof'],
            objective='cross_horizon' if flow.track == 'cross' else 'phaseC_matched')

    def make_model(self):
        set_seed(stable_seed('phaseC1_matched_F_GRU', self.fold, self.flow.seed, self.budget))
        base = self.base(self.flow.seed, 'gru_future')
        if self.budget == '11':
            model = RestrictedContextGRU(base, self.audit['normalization'], 11, 'full',
                self.spec['context_width'], self.spec['context_head_width'])
            budget = dict(target_dof=11, shared_parameters=trainable_count(model), matched_to_EF=False)
        else:
            selected = self.flow.model(self.flow.e_arm, self.flow.seed)
            E_count = trainable_count(selected)
            primary = self.flow.fit_flow('context')
            target = E_count + trainable_count(primary) + sum(v.numel() for v in primary.basis.buffers())
            set_seed(stable_seed('phaseC1_matched_F_GRU', self.fold, self.flow.seed, self.budget))
            model, budget = match_gru_budget(base, self.audit['normalization'], self.arm['dof'], target,
                                             self.spec['context_width'])
            budget = dict(**budget, matched_to_EF=True, E_adapter_parameters=E_count,
                          F_context_and_callable_basis_parameters=target-E_count)
            del selected, primary
        return model.to(self.device), budget

    def train_cases(self) -> dict:
        result = {}
        for sid in self.access.sessions('train'):
            data = self.data(sid, 'training')
            for seconds in (30, 60):
                for repeat in range(3):
                    context, origins = self.episode(data, seconds,
                        training_context_seed(self.fold, sid, seconds, repeat), 'random', 'train',
                        self.spec['training_sample_step'], self.output / 'training_indices' /
                            f'{sid}_{seconds}_{repeat}.npz', self.spec['query_batch_size'])
                    x, y = data.query('train', origins, self.device)
                    # Cache only allowed labels; dense heads remain frozen source heads.
                    result[sid, seconds, repeat] = (context, x[:, :100].detach(), y[:, self.flow.horizons].detach())
                    other = self.flow.output / 'adaptation_cases' / 'indices' / f'{sid}_{seconds}_random_{repeat}_train.npz'
                    with np.load(other, allow_pickle=False) as indices:
                        np.testing.assert_array_equal(indices['query_origins'], origins)
                        np.testing.assert_array_equal(indices['context_intervals'], context.intervals)
        return result

    def fit_matched(self) -> nn.Module:
        model, budget = self.make_model()
        directory = self.output / 'models' / self.arm['id'] / f'seed{self.flow.seed}'
        directory.mkdir(parents=True, exist_ok=True)
        path, last, marker = directory / 'best_checkpoint.pt', directory / 'last_checkpoint.pt', directory / 'completed.json'
        contract = dict(flow=self.flow.adaptation_contract, budget=budget, arm=self.arm,
                        trainer_sha256=digest(Path(__file__)))
        if marker.exists():
            old = read_json(marker)
            if old['contract'] != contract or old['checkpoint_sha256'] != digest(path):
                raise RuntimeError('Matched GRU contract changed')
            restore(path, model, self.device)
            return model.eval()
        cases = self.train_cases()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.spec['learning_rate'], weight_decay=self.spec['weight_decay'])
        history, best, stale, start_epoch = [], -float('inf'), 0, 0
        if last.exists():
            saved = restore(last, model, self.device)
            if saved['contract'] != contract:
                raise RuntimeError('Resumed matched GRU contract changed')
            optimizer.load_state_dict(saved['optimizer'])
            history, best, stale, start_epoch = saved['history'], saved['best'], saved['stale'], saved['epoch']+1
            restore_rng(saved, self.device)
        frozen = {k: v.clone() for k, v in model.base.state_dict().items()}
        for epoch in range(start_epoch, self.spec['epochs']):
            started, losses = time.perf_counter(), []
            rng = np.random.default_rng(stable_seed('phaseC1_F_training_order', self.fold, self.flow.seed, epoch))
            for sid in rng.permutation(self.access.sessions('train')):
                for repeat in range(self.spec['episodes_per_session']):
                    seconds, context_repeat = training_schedule(self.fold, self.flow.seed, epoch, str(sid), repeat)
                    context, x, y = cases[str(sid), seconds, context_repeat]
                    model.train(); model.base.eval(); model.base.encoder.gru.train(True)
                    optimizer.zero_grad(set_to_none=True)
                    p = model.infer(self.reference, context)
                    loss = behavior_loss(model(x, p)[:, self.flow.horizons], y, self.flow.track)
                    loss = loss + self.spec['lambda_min'] * (p.alpha_o + p.alpha_e + p.a_e.square().mean())
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite matched GRU loss')
                    loss.backward()
                    if any(p.grad is not None for p in model.base.parameters()):
                        raise AssertionError('Frozen GRU source got gradients')
                    norm = nn.utils.clip_grad_norm_(parameters, self.spec['gradient_clip'])
                    if not torch.isfinite(norm):
                        raise FloatingPointError('Nonfinite matched GRU gradient')
                    optimizer.step(); losses.append(float(loss.detach()))
            score, rows = self.validation(model, self.arm, self.flow.seed, directory)
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite matched GRU validation')
            history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_r2=score,
                                seconds=time.perf_counter()-started))
            if score > best+1e-6:
                best, stale = score, 0
                checkpoint(path, model, contract=contract, arm=self.arm, epoch=epoch,
                           validation_r2=score, at=timestamp())
                write_csv(directory / 'best_validation.csv', rows)
            else:
                stale += 1
            checkpoint(last, model, contract=contract, epoch=epoch, history=history, best=best, stale=stale,
                optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            write_json(directory / 'history.json', history)
            print(f'{self.fold} {self.arm["id"]} seed={self.flow.seed} epoch={epoch} '
                  f'val={score:.5f} best={best:.5f} stale={stale}', flush=True)
            if stale >= self.spec['patience']:
                break
        if not all(torch.equal(v, model.base.state_dict()[k]) for k, v in frozen.items()):
            raise AssertionError('Source GRU changed')
        restore(path, model, self.device)
        write_json(marker, dict(status='completed', contract=contract, checkpoint_sha256=digest(path),
            at=timestamp(), best_validation_r2=best, epochs=len(history), source_frozen=True,
            offline_seconds=sum(r['seconds'] for r in history), budget=budget,
            outer_horizons_ms=[4*h for h in self.flow.horizons],
            selection_horizons_ms=[4*h for h in selection_horizons(self.flow.track)]))
        return model.eval()
