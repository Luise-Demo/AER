"""Arm final GPU transfer only after the reviewed results and final model lock."""
from pathlib import Path
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    proof_path = root / 'FINAL_TRANSFER_CPU_VERIFICATION.v1.json'
    proof = read_json(proof_path)
    if proof['status'] != 'passed' or proof['tests_run'] != 3:
        raise RuntimeError('Final data access contracts must pass')
    verify_hashes(proof['artifact_hashes'])
    lock_path = root / 'RETROSPECTIVE_MODEL_LOCK.json'
    lock = read_json(lock_path)
    if lock['status'] != 'locked' or not lock['artifact_hashes'] or lock['seeds'] != [0, 1, 2]:
        raise RuntimeError('A real complete final model lock is required')
    verify_hashes(lock['artifact_hashes'])
    numerical = root / 'PART_C_NUMERICAL_VERIFICATION.json'
    if read_json(numerical)['status'] != 'passed':
        raise RuntimeError('Independent development prediction audit must pass')
    files = [proof_path, lock_path, numerical, Path(__file__).resolve(),
             Path('src/scripts/wait_phasec_gpu.py').resolve()]
    hashes = {**proof['artifact_hashes'], **lock['artifact_hashes'],
              **{str(p): digest(p) for p in files}}
    path = root / 'queues/final_transfer_v1/FORMAL_RUN_READY.json'
    if path.exists():
        raise FileExistsError('Preserve the existing final-transfer queue')
    write_json(path, dict(tests_passed=True, at=timestamp(), artifact_hashes=hashes,
        cwd=str(Path.cwd()), poll_seconds=1800, scope='single_locked_retrospective_then_reserved_Loco',
        command=['/home/liudemao/miniconda3/envs/mtenv/bin/python', '-m',
                 'src.body.evaluation.run_reaching_phasec1_final_transfer']))
    print(f'Armed {path}', flush=True)


if __name__ == '__main__':
    main()
