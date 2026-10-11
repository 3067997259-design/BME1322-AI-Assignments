"""Isolate CPU, CUDA eager dispatch, transfer and graph replay costs."""
import json,time,statistics
from pathlib import Path
import torch
from assignment1.training.network import GomokuNet

def timed(fn, cuda=False, repeats=60):
    for _ in range(10): fn()
    if cuda: torch.cuda.synchronize()
    times=[]
    for _ in range(repeats):
        t=time.perf_counter();fn()
        if cuda: torch.cuda.synchronize()
        times.append((time.perf_counter()-t)*1000)
    return statistics.median(times)

def main():
    torch.set_num_threads(1);torch.manual_seed(71)
    cpu=GomokuNet().eval();gpu=GomokuNet().cuda().eval();gpu.load_state_dict(cpu.state_dict())
    rows=[]
    with torch.inference_mode():
        for b in [1,4,8,32,64]:
            x=torch.randn(b,5,15,15);x[:,2]=1;y=x.cuda()
            row={'batch':b,'cpu_ms':timed(lambda:cpu(x)), 'cuda_eager_resident_ms':timed(lambda:gpu(y),True)}
            def roundtrip():
                a,v=gpu(x.cuda());a.cpu();v.cpu()
            row['cuda_eager_roundtrip_ms']=timed(roundtrip,True)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3): gpu(y)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): a,v=gpu(y)
            row['cuda_graph_resident_ms']=timed(graph.replay,True)
            def graph_roundtrip():
                y.copy_(x);graph.replay();a.cpu();v.cpu()
            row['cuda_graph_roundtrip_ms']=timed(graph_roundtrip,True)
            ref=gpu(y);row['max_error']=max((a-ref[0]).abs().max().item(),(v-ref[1]).abs().max().item())
            rows.append(row);print(json.dumps(row),flush=True)
    Path('assignment1/experiments/results/preflight-second-review/inference-cost.json').write_text(json.dumps({'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'rows':rows},indent=2))
if __name__=='__main__':main()
