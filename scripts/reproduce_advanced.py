"""Reproduce the 23 Dec CPU experiments and freeze selected model.

By default no test prediction is made. --evaluate-test explicitly requests
a historical test re-evaluation after model hash has been recorded.
"""
from pathlib import Path
import argparse,subprocess,sys,os
root=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-test",action="store_true")
    args=parser.parse_args()
    env=os.environ.copy()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):env.setdefault(k,"2")
    names=["train_advanced.py","train_stacked.py","train_variants.py","train_meta_extra.py","select_advanced.py"]
    if args.evaluate_test:names.append("evaluate_advanced.py")
    for name in names:
        print("RUN",name,flush=True)
        subprocess.run([sys.executable,str(root/"scripts"/name)],cwd=root,env=env,check=True)
if __name__=="__main__":main()
