import argparse
import torch
from .common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['export','analyze','tsne','report','verify']);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(2);seed_all(42)
 if a.stage=='export':
  from .export import export,annotate
  export(torch.device(a.device));annotate()
 elif a.stage=='analyze':
  from .analyze import primary,split_halves,mode_controls,paired
  primary();split_halves();mode_controls();paired()
 elif a.stage=='tsne':
  from .analyze import nonlinear
  nonlinear()
 elif a.stage=='report':
  from .report import report
  report()
 elif a.stage=='verify':
  from .verify import verify
  verify()
if __name__=='__main__':main()
