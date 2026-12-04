"""Arm the verified new-E F construction without querying or allocating a GPU."""
from pathlib import Path
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    proof = root / 'CPU_F_BASIS_VERIFICATION.v2.json'
    checked = read_json(proof)
    if checked['status'] != 'passed' or checked['tests_run'] != 7:
        raise RuntimeError('Passed CPU proof required')
    hashes = dict(checked['artifact_hashes'])
    verify_hashes(hashes)
    for path in (proof, Path(__file__).resolve(), Path('src/scripts/wait_phasec_gpu.py').resolve()):
        hashes[str(path)] = digest(path)
    directory = root / 'queues/partC_basis_v2'
    path = directory / 'FORMAL_RUN_READY.json'
    if path.exists():
        raise FileExistsError('Queue already armed')
    write_json(path, dict(tests_passed=True, at=timestamp(), artifact_hashes=hashes,
        cwd=str(Path.cwd()), command=['bash', str(Path('src/scripts/run_reaching_phasec1_basis.sh').resolve())],
        scope='new_E_main_and_cross_F_oracles_and_K2_K4_K8_bases', poll_seconds=1800))
    print(f'Armed {path}', flush=True)


if __name__ == '__main__':
    main()
