"""Distinguish nominal parameters from structurally unused padded TCN taps."""
from __future__ import annotations
import torch
from src.body.data.reaching_phasec3 import configuration
from src.body.data.reaching_phasec import write_csv,write_json,digest
from src.body.models.reaching_phasec3 import initial_source
from src.body.trainers.reaching_phasec3 import now
from pathlib import Path


def main() -> None:
    _,root=configuration();rows=[]
    for history_ms in (64,128,256,400):
        for encoder in ('GRU','TCN'):
            model=initial_source(encoder,'C',0,history_bins=history_ms//4)
            torch.manual_seed(20260914)
            model.state(torch.randn(2,history_ms//4,96)).square().mean().backward()
            count=sum(p.numel() for p in model.encoder.parameters());dead=0
            if encoder=='TCN':
                for block in model.encoder.blocks:
                    for tap in (0,1,2):
                        lag=(2-tap)*block.dilation
                        if lag>=history_ms//4:
                            assert bool((block.depthwise.weight.grad[:,:,tap]==0).all())
                            dead+=block.depthwise.weight[:,:,tap].numel()
            rows.append(dict(encoder=encoder,history_ms=history_ms,nominal_encoder_parameters=count,
                structurally_inactive_padding_tap_parameters=dead,potentially_active_encoder_parameters=count-dead,
                actual_data_specific_inactivity_counted=False,synthetic_gradient_check=True,
                explicit_observed_bins=history_ms//4,raw_support_ms=history_ms+24))
    path=root/'encoder_padding_parameter_audit.csv';write_csv(path,rows)
    write_json(root/'ENCODER_PADDING_VERIFICATION.json',dict(status='passed',at=now(),formal_data_used=False,
        formal_neural_inference=False,synthetic_CPU_gradients_only=True,
        artifact_hashes={str(path):digest(path),str(Path(__file__).resolve()):digest(Path(__file__))}))


if __name__=='__main__':
    main()
