"""Make the already-authorized GPU command reviewable and hash-locked for launch."""
from pathlib import Path
import hashlib
from src.body.utils import artifact_json as json
import subprocess
import sys
import platform
import datetime

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/reaching/phaseC'
verification = json.loads((OUT / 'cpu_verification.json').read_text())
assert verification['status'] == 'passed' and verification['tests_run'] >= 35
assert json.loads((OUT / 'smoke/verified.json').read_text())['status'] == 'passed'
artifacts = {**verification['tested_source_hashes'], **verification['test_hashes']}
for name, expected in artifacts.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, f'Tests predate source change: {name}'
for name in artifacts:
    if name.endswith('.py'):
        compile(Path(name).read_text(), name, 'exec')
subprocess.run(['bash', '-n', str(ROOT / 'src/scripts/run_reaching_phasec_formal.sh')], check=True)
for path in [OUT / 'cpu_verification.json', OUT / 'resolved_protocol.json', OUT / 'provenance_audit.json',
             OUT / 'phaseC_session_split.csv', OUT / 'phaseC_session_split_time_stratified.csv',
             OUT / 'phaseC_reference_context.npz', ROOT / 'src/scripts/arm_reaching_phasec.py']:
    artifacts[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
amendment = OUT / 'CONSTANT_F_CONTROL_AMENDMENT.json'
if amendment.exists():
    artifacts[str(amendment)] = hashlib.sha256(amendment.read_bytes()).hexdigest()
ready = dict(tests_passed=True, command=['bash', str(ROOT / 'src/scripts/run_reaching_phasec_formal.sh')],
             cwd=str(ROOT), artifact_hashes=artifacts, created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             phases=['GPU smoke', 'chronological C0/C1/C2/C3', 'chronological global F control + locked final + posthoc references',
                     'secondary C0/C1/C2/C3', 'secondary global F control + locked final + posthoc references'],
             primary_model_selection_uses_meta_test=False, gpu_poll_seconds=1800)
(OUT / 'FORMAL_RUN_READY.json').write_text(json.dumps(ready, indent=2))
import torch, numpy, scipy, sklearn, matplotlib
runtime = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
               torch=torch.__version__, cuda_build=torch.version.cuda, numpy=numpy.__version__,
               scipy=scipy.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)
(OUT / 'runtime_environment.json').write_text(json.dumps(runtime, indent=2))
waiter = OUT / 'gpu_waiter_state.json'
running = waiter.exists() and json.loads(waiter.read_text()).get('status') == 'running'
print(json.dumps(dict(status='verified_running_campaign' if running else 'armed_waiting_for_idle_gpu', artifacts=len(artifacts), tests=verification['tests_run'],
                     command=ready['command']), indent=2))
