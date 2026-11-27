"""CPU-only multiprocessing helpers; preserve official SOMA parse/export semantics."""
import os
import signal
import ctypes
import pathlib
import time
import multiprocessing as mp

_skeleton = None
def init_cpu(reference, parent_pid):
    global _skeleton
    # Do not create CUDA contexts in IO workers. Exit with owning worker.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG")
    if os.getppid() != parent_pid:
        os._exit(1)
    import warp as wp
    from soma_retargeter.io import bvh
    with wp.ScopedDevice("cpu"):
        _skeleton,_ = bvh.BVHImporter().create_skeleton(reference)

def load_one(path):
    import warp as wp
    from soma_retargeter.io import bvh
    with wp.ScopedDevice("cpu"):
        _, anim = bvh.load_bvh(path,_skeleton)
        return anim.num_frames, anim.sample_rate, anim.local_transforms

def save_one(job):
    import numpy as np
    import warp as wp
    from soma_retargeter.io import csv as csv_utils
    from soma_retargeter.robotics.csv_animation_buffer import CSVAnimationBuffer
    dest,names,values,fps,smoke = job
    dest=pathlib.Path(dest)
    assert values.ndim==2 and values.shape[1]==36 and len(values)>0 and np.isfinite(values).all(),f"invalid result {dest}"
    if smoke: assert np.max(np.ptp(values[:,7:],axis=0))>1e-4
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+"."+str(os.getpid())+".tmp")
    with wp.ScopedDevice("cpu"):
        buf=CSVAnimationBuffer.create_from_raw_data(values,fps)
        csv_utils.save_csv(tmp,names,buf)
    os.replace(tmp,dest)
    return str(dest)

def make_pool(reference, processes):
    return mp.get_context("spawn").Pool(processes=processes, initializer=init_cpu, initargs=(str(reference),os.getpid()))
