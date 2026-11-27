#!/usr/bin/env python3
"""Guarded, resumable GPU retarget supervisor. Only owns its own subprocesses."""
import os, sys, json, time, pathlib, subprocess, threading, queue, hashlib, fcntl, math
P=pathlib.Path
ROOT=P(__file__).resolve().parents[1]
os.chdir(ROOT)
RUN=P(os.environ.get('SOMA_RUN_DIR',str(ROOT/'local-runs/bones-p2-auto'))).resolve()
DATA=P(os.environ.get('SOMA_DATA_ROOT','/data/datasets/BONES-SEED')).resolve()
SRC=P(os.environ.get('SOMA_BVH_ROOT',str(DATA/'soma_uniform/bvh'))).resolve()
OUT=P(os.environ.get('SOMA_OUTPUT_ROOT',str(DATA/'retargeted/astro_p2_29dof'))).resolve()
ASSET=ROOT/'assets/robotics/astro/astro_p2_29dof'
PYTHON=sys.executable
SCRIPT=str(P(__file__).resolve())
RESERVE=1024
TRIP=1536
LAUNCH=2048
MAX_BATCH=int(os.environ.get('SOMA_MAX_BATCH','512'))
CPU_FRACTION=float(os.environ.get('SOMA_CPU_FRACTION','0.60'))
IO_PROCESSES=int(os.environ.get('SOMA_IO_PROCESSES','8'))
EXPECTED_COUNT=int(os.environ.get('SOMA_EXPECTED_COUNT','142220'))
REQUIRE_READY=os.environ.get('SOMA_REQUIRE_READY','0')=='1'
assert 0<CPU_FRACTION<=0.60 and IO_PROCESSES>=1 and MAX_BATCH>=1 and EXPECTED_COUNT>=1
stop=threading.Event()
lock=threading.Lock()
failed=[]
def log(*x):
    with lock: print(time.strftime('%F %T'),*x,flush=True)
def cfgcheck():
    r=json.loads((ASSET/'configs/soma_to_astro_p2_29dof_retargeter_config.json').read_text())
    s=json.loads((ASSET/r['human_robot_scaler_config']).read_text())
    m=r.get('ik_match_table',{})
    if not m or 'Hips' not in m: raise ValueError('IK mapping missing, including Hips')
    if not s.get('robot_root'): raise ValueError('scaler robot_root empty')
    if not set(m)<=set(s.get('human_joint_offsets',{})): raise ValueError('mapped joints missing offsets; Create Offset then Save Configs')
    if r.get('enable_post_processing',True):
        p=json.loads((ASSET/r['post_processing']['robot_config']).read_text())
        l=p.get('limb_stabilizer',{})
        if not l.get('effectors') or not l.get('ik_limbs'): raise ValueError('post-processing effectors/ik_limbs empty')
    if r.get('enable_contact_processing',False) and not {'LeftFoot','RightFoot'}<=set(m):
        raise ValueError('contact processing needs both feet mapped')
    h=hashlib.sha256()
    for f in sorted((ASSET/'configs').glob('*.json')): h.update(f.name.encode()+f.read_bytes())
    return h.hexdigest()
def gpuinfo():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12)
    return {u:(int(i),int(m)) for i,u,m in [tuple(x.strip() for x in l.split(',')) for l in text.splitlines()]}
def dst(p,root=OUT):
    return root/P(p).relative_to(SRC).with_suffix('.csv')
def worker(listfile,batch,output,smoke):
    import numpy as np
    import warp as wp
    import newton
    from bones_p2_parallel_io import make_pool, load_one, save_one
    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.robotics import robot_registry
    from soma_retargeter.io import bvh as bvh_utils, csv as csv_utils
    from soma_retargeter.utils import newton_utils
    from soma_retargeter.utils.space_conversion_utils import SpaceConverter,get_facing_direction_type_from_str
    from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
    files=[P(p) for p in json.loads(P(listfile).read_text())]
    output=P(output)
    robot_registry.register_robots_path(str(ROOT/'assets/robotics'))
    with make_pool(files[0], 2 if smoke else IO_PROCESSES) as pool, wp.ScopedDevice('cuda:0'):
        skeleton,_=bvh_utils.BVHImporter().create_skeleton(files[0])
        pipeline=SomaRetargetingPipeline(skeleton,'soma','astro_p2_29dof')
        names=newton_utils.get_filtered_joint_names(pipeline.robot_builder,[newton.JointType.REVOLUTE])
        assert len(names)==29, names
        tx=SpaceConverter(get_facing_direction_type_from_str('Mujoco')).transform(wp.transform_identity())
        for i in range(0,len(files),batch):
            if wp.get_device().free_memory < LAUNCH*1024**2:
                print('MEMORY_PRESSURE before batch',flush=True); return 75
            group=[p for p in files[i:i+batch] if not dst(p,output).exists()]
            if not group: continue
            t0=time.monotonic()
            loaded=pool.map(load_one,group,chunksize=2)
            animations=[AnimationBuffer(skeleton,n,f,x) for n,f,x in loaded]
            del loaded
            t1=time.monotonic()
            pipeline.clear()
            pipeline.add_input_motions(animations,[tx]*len(animations),True)
            results=pipeline.execute()
            t2=time.monotonic()
            assert len(results)==len(group)
            jobs=[]
            for p,b in zip(group,results):
                values=np.ascontiguousarray(b.data)
                assert values.shape==(b.num_frames,36)
                jobs.append((dst(p,output),names,values,b.sample_rate,smoke))
            pool.map(save_one,jobs,chunksize=2)
            t3=time.monotonic()
            print('BATCH_COMPLETE',len(group), 'free_MiB',wp.get_device().free_memory//1024**2,'load_s',round(t1-t0,2),'solve_s',round(t2-t1,2),'save_s',round(t3-t2,2),'io_processes',2 if smoke else IO_PROCESSES,flush=True)
            del results,animations,jobs
    return 0
def run_chunk(u,paths,batch,smoke=False):
    idx,free=gpuinfo()[u]
    if free<LAUNCH: return 'pressure',free
    tag=f'gpu{idx}'; f=RUN/(tag+'.json')
    f.write_text(json.dumps([str(p) for p in paths]))
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=u,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    output=RUN/'smoke' if smoke else OUT
    logfile=RUN/(tag+'.log')
    minfree=free
    with logfile.open('a') as lf:
        lf.write(f'\n=== {time.strftime("%F %T")} batch={batch} clips={len(paths)} free={free} smoke={smoke}\n');lf.flush()
        proc=subprocess.Popen(['nice','-n','10',PYTHON,'-u',SCRIPT,'--worker',str(f),str(batch),str(output),str(int(smoke))],stdout=lf,stderr=subprocess.STDOUT,env=env)
        pressure=False
        while proc.poll() is None:
            try:
                m=gpuinfo()[u][1];minfree=min(minfree,m)
                if m<TRIP:
                    log(tag,'memory guard',m,'MiB; stopping own worker only');pressure=True;proc.terminate();break
            except Exception as e:
                log(tag,'memory query failed; stopping own worker',str(e));pressure=True;proc.terminate();break
            if stop.wait(.8): proc.terminate();break
        try: rc=proc.wait(timeout=8)
        except subprocess.TimeoutExpired: proc.kill();rc=proc.wait()
    if pressure or rc==75: return 'pressure',minfree
    if rc==0 and all(dst(p,output).exists() for p in paths): return 'ok',minfree
    return 'error',minfree
def main():
    allowed=sorted(os.sched_getaffinity(0))
    budget=max(1,int(len(allowed)*CPU_FRACTION))
    os.sched_setaffinity(0,set(allowed[:budget]))
    log('CPU_BUDGET',budget,'of',len(allowed),'logical CPUs; IO processes/GPU',IO_PROCESSES)
    RUN.mkdir(parents=True,exist_ok=True)
    fd=open(RUN/'supervisor.lock','w');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last=''
    while True:
        try:
            sig=cfgcheck()
            if not SRC.is_dir(): raise ValueError('waiting for BVH source directory')
            if REQUIRE_READY and (not (DATA/'migration.log').is_file() or 'DATASET_READY' not in (DATA/'migration.log').read_text()): raise ValueError('waiting for extraction and dataset validation')
            break
        except Exception as e:
            msg=str(e)
            if msg!=last: log('WAIT',msg);last=msg
            time.sleep(20)
    log('MAPPING_AND_DATA_READY',sig)
    files=sorted(SRC.rglob('*.bvh'),key=lambda p:p.stat().st_size)
    assert len(files)==EXPECTED_COUNT,(len(files),EXPECTED_COUNT)
    todo=[p for p in files if not dst(p).exists()]
    log('TOTAL',len(files),'REMAINING',len(todo))
    if not todo: return
    # One actual nontrivial motion at a time before starting the full dataset.
    sample=files[len(files)//2]
    while not stop.is_set():
        devices=sorted(gpuinfo().items(),key=lambda x:x[1][1],reverse=True)
        available=[u for u,(i,m) in devices if m>=LAUNCH]
        if not available: log('WAIT GPU headroom');time.sleep(30);continue
        smoke_path=dst(sample,RUN/'smoke');smoke_path.unlink(missing_ok=True)
        result,lo=run_chunk(available[0],[sample],1,True)
        if result=='ok': log('SMOKE_PASSED',sample,'min_free_MiB',lo);break
        if result=='pressure': time.sleep(30);continue
        log('SMOKE_FAILED: see per-GPU logs; refusing full run');return
    tasks=queue.Queue()
    for p in todo:tasks.put((p,0))
    counts={}
    def gpu_thread(u):
        idx, free_at_start=gpuinfo()[u]
        batch=min(MAX_BATCH,256 if free_at_start>=6144 else 16)
        tag=f'gpu{idx}'
        while not stop.is_set():
            try:
                if cfgcheck()!=sig: log('config changed; stopping run to avoid mixed output');stop.set();break
                free=gpuinfo()[u][1]
                if free<LAUNCH: time.sleep(15);continue
                group=[]
                for _ in range(batch*4):
                    try: group.append(tasks.get_nowait())
                    except queue.Empty:break
                if not group:break
                paths=[p for p,n in group if not dst(p).exists()]
                if not paths: continue
                outcome,lo=run_chunk(u,paths,batch)
                pending=[(p,n) for p,n in group if not dst(p).exists()]
                done=len(paths)-len(pending)
                counts[tag]=counts.get(tag,0)+done
                log(tag,outcome,'done',done,'batch',batch,'min_free_MiB',lo,'total_done',sum(counts.values()))
                if outcome=='ok' and lo>3072:
                    batch=min(MAX_BATCH,batch*2)
                elif outcome!='ok':
                    batch=max(1,batch//2)
                for p,n in pending:
                    if outcome=='pressure': tasks.put((p,n))
                    elif n<3: tasks.put((p,n+1))
                    else:
                        with lock: failed.append(str(p))
                if outcome=='pressure':time.sleep(15)
            except Exception as e:
                log(tag,'supervisor error',repr(e));stop.set();break
    devices=gpuinfo()
    threads=[threading.Thread(target=gpu_thread,args=(u,)) for u in devices]
    for t in threads:t.start()
    for t in threads:t.join()
    (RUN/'failed.json').write_text(json.dumps(failed,indent=2))
    missing=sum(not dst(p).exists() for p in files)
    log('FINISHED_OR_STOPPED', 'missing',missing,'failed',len(failed))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        sys.exit(worker(sys.argv[2],int(sys.argv[3]),sys.argv[4],bool(int(sys.argv[5]))))
    if len(sys.argv)>1 and sys.argv[1]=='--check':
        try: print('CONFIG_OK',cfgcheck())
        except Exception as e: print('CONFIG_WAIT',str(e));sys.exit(2)
    else:main()
