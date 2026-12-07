"""Average compatible local YOLO checkpoints without additional optimizer steps."""
import argparse
import copy
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--late',type=Path,nargs='+',required=True)
    p.add_argument('--ratio',type=float,default=.5)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    import torch
    from ultralytics import YOLO
    if args.out.exists():p.error('Use a new output file')
    if not 0<=args.ratio<=1:p.error('ratio must be between zero and one')
    torch.set_num_threads(2)
    wrapper=YOLO(str(args.baseline));model=wrapper.model.float().cpu()
    state={key:value.detach().clone() for key,value in model.state_dict().items()}
    total={key:torch.zeros_like(value,dtype=torch.float32) for key,value in state.items()}
    for file in args.late:
        candidate=YOLO(str(file)).model.float().cpu().state_dict()
        if candidate.keys()!=state.keys():p.error('Checkpoint architectures differ')
        for key,value in candidate.items():
            if value.shape!=state[key].shape:p.error('Checkpoint shapes differ')
            total[key]+=value.float()/len(args.late)
    averaged={key:(value.float()*(1-args.ratio)+total[key]*args.ratio).to(value.dtype) for key,value in state.items()}
    model.load_state_dict(averaged)
    checkpoint=copy.deepcopy(wrapper.ckpt);checkpoint['model']=model.half();checkpoint['ema']=None;checkpoint['optimizer']=None
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(checkpoint,args.out)
    print('Averaged checkpoint saved:',args.out)

if __name__=='__main__':main()
