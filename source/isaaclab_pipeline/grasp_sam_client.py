"""Persistent segmentation JSONL bridge, retaining the suction pipeline's lean IPC."""
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]


class SamClient:
    def __init__(self):
        env=os.environ.copy();env['SAM3_OUTPUT_MODE']='lean'
        self.backend = env.get('GRASP_SEGMENTATION_BACKEND', 'sam3')
        if self.backend == 'yoloe26':
            command = [env['YOLOE26_PYTHON'], str(REPO_ROOT / 'yoloe26/worker.py')]
        elif self.backend == 'sam3':
            command = [
                os.environ.get('SAM3_PYTHON','/data1/conda_envs/sam3_trt/bin/python'),
                os.environ.get('SAM3_WORKER_SCRIPT','/data1/Diffusion_Suction/train/tools/aaaa/sam3_trt_worker.py'),
                '--checkpoint',os.environ.get('SAM3_CHECKPOINT','/data1/dataengine/Sam_Model/sam3.pt'),
                '--device','cuda','--confidence-threshold','0.2']
        else:
            raise ValueError(f'Unknown segmentation backend: {self.backend}')
        self.process = subprocess.Popen(command,
            env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        self.messages=queue.Queue()
        def pump():
            for line in self.process.stdout:
                if line.startswith('SAM3_JSON:'):
                    self.messages.put(json.loads(line[len('SAM3_JSON:'):]))
            self.messages.put(None)
        threading.Thread(target=pump,daemon=True).start()
        try:
            self.ready=self.receive(180.)
            if self.ready.get('type')!='ready':
                raise RuntimeError(self.ready)
        except BaseException:
            self.process.terminate();self.process.wait(timeout=5)
            raise

    def receive(self, timeout):
        result=self.messages.get(timeout=timeout)
        if result is None:
            raise RuntimeError(f'{self.backend} worker exited: {self.process.poll()}')
        return result

    def segment(self, request):
        started=time.perf_counter()
        temp_root = '/dev/shm' if self.backend == 'sam3' else None
        with tempfile.TemporaryDirectory(prefix='grasp-seg-', dir=temp_root) as td:
            message=dict(id=request['id'],rgb=str(Path(request['rgb']).resolve()),
                out_dir=td,prompts=request.get('sam_prompts',['package','box','parcel','object']))
            self.process.stdin.write(json.dumps(message)+'\n');self.process.stdin.flush()
            response=self.receive(60.)
            if response.get('id')!=request['id'] or not response.get('ok'):
                raise RuntimeError(response)
            with np.load(response['instances'],allow_pickle=False) as data:
                instances={k:data[k].copy() for k in data.files}
            timing=dict(response.get('timings',{}))
            timing['sam_bridge_wall_s']=time.perf_counter()-started
            return instances,timing

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            self.process.stdin.write(json.dumps({'id':'shutdown','command':'shutdown'})+'\n')
            self.process.stdin.flush();self.process.wait(timeout=5)
        except (OSError,subprocess.TimeoutExpired):
            self.process.terminate();self.process.wait(timeout=5)
