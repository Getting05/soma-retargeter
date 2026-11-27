import os,sys,time,json,pathlib
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from bones_p2_parallel_io import make_pool
def main():
    import numpy as np
    import warp as wp
    from soma_retargeter.io import bvh
    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.io import csv as csv_utils
    from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer
    from bones_p2_parallel_io import save_one
    run=pathlib.Path("local-runs/bones-p2-auto")
    paths=[pathlib.Path(p) for p in json.loads((run/"gpu6.json").read_text())][-32:]
    with wp.ScopedDevice("cpu"):
        sk,_=bvh.BVHImporter().create_skeleton(paths[0])
        t=time.monotonic()
        serial=[bvh.load_bvh(p,sk)[1] for p in paths]
        serial_s=time.monotonic()-t
        t=time.monotonic()
        with make_pool(paths[0],8) as pool:
            parallel=pool.map(__import__("bones_p2_parallel_io").load_one,paths,chunksize=2)
            first_s=time.monotonic()-t
            t=time.monotonic()
            again=pool.map(__import__("bones_p2_parallel_io").load_one,paths,chunksize=2)
            warm_s=time.monotonic()-t
            for a,(n,f,x) in zip(serial,parallel):
                assert a.num_frames==n and a.sample_rate==f and np.array_equal(a.local_transforms,x)
            testdir=run/"parallel-benchmark";testdir.mkdir(exist_ok=True)
            raw=np.zeros((300,36),np.float32); raw[:,6]=1;raw[:,7:]=np.random.default_rng(42).normal(0,.3,(300,29))
            names=["joint"+str(i) for i in range(29)]
            csv_utils.save_csv(testdir/"serial.csv",names,CSVAnimationBuffer.create_from_raw_data(raw,120))
            pool.map(save_one,[(testdir/"parallel.csv",names,raw,120,False)])
            assert (testdir/"serial.csv").read_bytes()==(testdir/"parallel.csv").read_bytes()
        print("BENCH_OK", "clips",len(paths),"serial_s",round(serial_s,2),"parallel_cold_s",round(first_s,2),"parallel_warm_s",round(warm_s,2),"speedup",round(serial_s/warm_s,2),"CSV_BYTE_IDENTICAL",flush=True)
if __name__=="__main__":main()
