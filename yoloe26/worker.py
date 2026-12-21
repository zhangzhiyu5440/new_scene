"""Persistent YOLOE-26 instance segmentation for the grasp pipeline's JSONL IPC."""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLOE
from ultralytics.utils.torch_utils import select_device

BACKEND = "yoloe26"


def emit(message):
    print("SAM3_JSON:" + json.dumps(message), flush=True)


class Segmenter:
    def __init__(self):
        self.checkpoint = Path(os.environ["YOLOE26_CHECKPOINT"]).expanduser().resolve(strict=True)
        if not self.checkpoint.name.endswith("-seg-pf.pt"):
            raise ValueError("YOLOE26_CHECKPOINT must be a prompt-free *-seg-pf.pt checkpoint")
        self.device = select_device(os.environ.get("YOLOE26_DEVICE", "0"), verbose=False)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        self.imgsz = int(os.environ.get("YOLOE26_IMGSZ", "1280"))
        self.confidence = float(os.environ.get("YOLOE26_CONFIDENCE_THRESHOLD", "0.1"))
        if self.imgsz < 32 or self.imgsz % 32 or not 0 < self.confidence <= 1:
            raise ValueError("Use an image size divisible by 32 and confidence in (0, 1]")
        self.half = self.device.type == "cuda" and os.environ.get("YOLOE26_HALF", "1") == "1"
        self.model = YOLOE(str(self.checkpoint), task="segment")

    def segment(self, request):
        started = time.perf_counter()
        image = cv2.imread(request["rgb"], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read RGB image: {request['rgb']}")
        read_done = time.perf_counter()
        result = self.model.predict(
            image, device=str(self.device), half=self.half, imgsz=self.imgsz,
            conf=self.confidence, retina_masks=True, verbose=False,
        )[0]
        if result.masks is None or not len(result.masks):
            raise ValueError("YOLOE-26 produced no accepted masks")
        masks = result.masks.data.cpu().numpy().astype(bool, copy=False)
        if masks.shape[1:] != image.shape[:2]:
            raise ValueError("YOLOE-26 instance masks must align with the input RGB-D frame")
        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32, copy=False)
        scores = result.boxes.conf.cpu().numpy().astype(np.float32, copy=False)
        labels = np.asarray([result.names[int(i)] for i in result.boxes.cls.cpu().tolist()])
        predict_done = time.perf_counter()
        path = Path(request["out_dir"]) / "sam_instances.npz"
        np.savez(path, masks=masks, boxes_xyxy=boxes, scores=scores, prompts=labels,
                 confidence_threshold=np.float32(self.confidence))
        finished = time.perf_counter()
        return dict(instances=str(path.resolve()), instance_count=len(masks), timings=dict(
            model_inference_s=result.speed["inference"] / 1000,
            model_preprocess_s=result.speed["preprocess"] / 1000,
            model_postprocess_s=result.speed["postprocess"] / 1000,
            read_rgb_s=read_done - started,
            predict_and_copy_wall_s=predict_done - read_done,
            save_outputs_s=finished - predict_done,
            worker_wall_s=finished - started,
        ))


def main():
    segmenter = Segmenter()
    emit(dict(type="ready", pid=os.getpid(), backend=BACKEND, device=str(segmenter.device),
              device_name=torch.cuda.get_device_name(segmenter.device) if segmenter.device.type == "cuda" else "CPU",
              precision="fp16" if segmenter.half else "fp32", imgsz=segmenter.imgsz,
              confidence=segmenter.confidence, checkpoint=str(segmenter.checkpoint)))
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            if request.get("command") == "shutdown":
                emit(dict(type="shutdown", id=request_id, ok=True))
                break
            result = segmenter.segment(request)
            emit(dict(type="result", id=request_id, ok=True, backend=BACKEND, **result))
        except Exception as exc:
            emit(dict(type="result", id=request_id, ok=False, backend=BACKEND,
                      error=f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()
