#!/usr/bin/env python3
# nanoowl_vit_server.py  (single-thread TRT worker)
# ────────────────────────────────────────────────────────────────────────────
import argparse, io, sys, threading, queue
from pathlib import Path
from typing import Any, Dict
from flask import Flask, request, jsonify
from PIL import Image, ImageDraw

from nanoowl.owl_predictor import OwlPredictor


# ╭─────────────────────────  CONFIG  ───────────────────────────╮
parser = argparse.ArgumentParser()
parser.add_argument("--engine", required=True,
                    help="TensorRT engine for OwlViT image encoder")
parser.add_argument("--fixed", type=int, metavar="N",
                    help="Resize every image to N×N before inference "
                         "(use the size you built the engine for). "
                         "Omit for a dynamic-shape engine.")
parser.add_argument("--threshold", type=float, default=0.10)
parser.add_argument("--port", type=int, default=5005)
args = parser.parse_args()
# ╰──────────────────────────────────────────────────────────────╯


# ╭────────────────────────  WORKER  ────────────────────────────╮
class InferenceWorker(threading.Thread):
    """
    Dedicated thread that owns:
        • CUDA context
        • TensorRT execution context
        • OwlPredictor object
    All jobs arrive through an in-queue and results are pushed to
    an out-queue mapped by job ID.
    """
    def __init__(self, engine_path: str):
        super().__init__(daemon=True)
        self.predictor = OwlPredictor(
            "google/owlvit-base-patch32",
            image_encoder_engine=engine_path,
        )
        self.in_q:  "queue.Queue[Dict[str,Any]]" = queue.Queue()
        self._id    = 0

    # helper to send job and wait synchronously
    def run_job(self, prompt: str, image_pil, threshold, fixed):
        job_id = self._id; self._id += 1
        out_q  = queue.Queue(maxsize=1)
        self.in_q.put(
            dict(id=job_id, prompt=prompt, image=image_pil,
                 threshold=threshold, fixed=fixed, out_q=out_q)
        )
        return out_q.get()      # blocks until worker puts result

    # thread main loop
    def run(self):
        txt_cache = {}   # prompt → encodings tensor
        while True:
            job = self.in_q.get()
            prompt  = job["prompt"]
            img_pil = job["image"]
            fixed   = job["fixed"]
            threshold = job["threshold"]
            out_q   = job["out_q"]

            # --- preprocessing (still inside worker/cuda thread) ----------
            if fixed:
                img_in  = img_pil.resize((fixed, fixed))
                from_sz = (fixed, fixed)
            else:
                img_in  = img_pil
                from_sz = img_pil.size

            if prompt not in txt_cache:
                txt_cache[prompt] = self.predictor.encode_text([prompt])

            dets = self.predictor.predict(
                image          = img_in,
                text           = [prompt],
                text_encodings = txt_cache[prompt],
                threshold      = threshold,
                pad_square     = False,
            )

            result = dict(detections=dets, from_sz=from_sz)
            out_q.put(result)
# ╰──────────────────────────────────────────────────────────────╯


# ╭────────────────────────  SERVER  ────────────────────────────╮
app = Flask(__name__)
worker = InferenceWorker(args.engine)
worker.start()                       # CUDA context + TRT are born here


def bbox_to_corners(b):
    x0, y0, x1, y1 = b
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

def rescale(pts, from_sz, to_sz):
    fx, fy = to_sz[0]/from_sz[0], to_sz[1]/from_sz[1]
    return [[x*fx, y*fy] for (x,y) in pts]


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify(success=False, message="No image uploaded"), 400

    prompt = request.form.get("prompt", "football")
    img    = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    w0, h0 = img.size

    # --- hand off to worker thread (blocks until done) --------------------
    res = worker.run_job(prompt, img, args.threshold, args.fixed)

    dets     = res["detections"]
    from_sz  = res["from_sz"]

    if dets.boxes.numel() == 0:
        return jsonify(success=False, message="No detections"), 200

    idx      = dets.scores.argmax().item()
    bbox     = dets.boxes[idx].cpu().tolist()
    corners  = rescale(bbox_to_corners(bbox), from_sz, (w0, h0))

    # draw for debug
    ImageDraw.Draw(img).polygon([tuple(p) for p in corners], outline="red")
    img.save("received_frame_with_bbox.jpg")

    return jsonify(success=True, corners=corners)


# ╭────────────────────────  MAIN  ──────────────────────────────╮
if __name__ == "__main__":
    banner = (f"✓ NanoOwl server (worker-thread) on 0.0.0.0:{args.port}  "
              f"engine={Path(args.engine).name}  fixed={args.fixed or 'dynamic'}")
    print(banner, file=sys.stderr, flush=True)
    app.run(host="0.0.0.0", port=args.port, threaded=True)
