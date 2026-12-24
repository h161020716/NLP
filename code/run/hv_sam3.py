"""Serve SAM 3 on a private Unix socket using its pre-existing environment and local checkpoint."""

import argparse
import json
import os
import time
import traceback
from dataclasses import replace
from functools import lru_cache
from multiprocessing.connection import Listener

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


class Segmenter:
    def __init__(self, processor):
        self.processor = processor

    @lru_cache(maxsize=4)
    def text(self, prompts):
        return self.processor.model.backbone.forward_text(list(prompts), device=self.processor.device)

    @torch.inference_mode()
    def __call__(self, rgb, prompts, guides=(), *, audit=False):
        processor = self.processor
        model = processor.model
        h, w = rgb.shape[:2]
        # Share the image encoder across noun prompts. Match Sam3Processor's scoring and mask resizing.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(rgb))
            features = state["backbone_out"]
            rows, masks, rejected = [], [], []
            for start in range(0, len(prompts), 16):
                names = tuple(prompts[start : start + 16])
                ids = torch.arange(len(names), device=processor.device)
                stage = replace(processor.find_stage, img_ids=torch.zeros_like(ids), text_ids=ids)
                out = model.forward_grounding(
                    backbone_out={**features, **self.text(names)},
                    find_input=stage,
                    find_target=None,
                    geometric_prompt=model._get_dummy_prompt(len(names)),
                )
                scores = out["pred_logits"].sigmoid().squeeze(-1) * out["presence_logit_dec"].sigmoid()
                i, j = torch.where(scores > processor.confidence_threshold)
                if i.numel():
                    selected = out["pred_masks"][i, j].float()
                    resized = torch.nn.functional.interpolate(
                        selected[:, None], (h, w), mode="bilinear", align_corners=False
                    )
                    masks.extend((resized[:, 0] > 0).cpu().numpy())
                    for index, score in zip(i.tolist(), scores[i, j].tolist()):
                        rows.append(dict(label=names[index], score=round(score, 5)))
                if audit:
                    # Reuse the logits. Keep the live selection and interpolation batch unchanged.
                    i, j = torch.where((scores >= .2) & (scores <= processor.confidence_threshold))
                    for a, b in zip(i.split(16), j.split(16)):
                        if not a.numel():
                            continue
                        low = torch.nn.functional.interpolate(out["pred_masks"][a, b].float()[:, None],
                                                              (h, w), mode="bilinear", align_corners=False)
                        for k, score, mask in zip(a.tolist(), scores[a, b].tolist(), (low[:, 0] > 0).cpu().numpy()):
                            rejected.append((names[k], round(score, 5), mask))
                del out
            for guide in guides:
                box = np.asarray(guide["box"], np.float32) if "box" in guide else None
                points = np.asarray(guide["points"], np.float32) if "points" in guide else None
                labels = np.asarray(guide["labels"], np.int32) if points is not None else None
                proposals, quality, _ = model.predict_inst(
                    state,
                    box=box,
                    point_coords=points,
                    point_labels=labels,
                    multimask_output=box is None,
                )
                i = int(np.argmax(quality))
                if quality[i] >= processor.confidence_threshold and proposals[i].any():
                    rows.append(dict(label=guide["label"], score=round(float(quality[i]), 5)))
                    masks.append(proposals[i].astype(bool))
                if audit:
                    for q, proposal in zip(quality, proposals):
                        if .2 <= q < processor.confidence_threshold:
                            rejected.append((guide["label"], round(float(q), 5), proposal.astype(bool)))
        for label, score, mask in rejected:
            rows.append(dict(label=label, score=score, rejected=True))
            masks.append(mask)
        return rows, np.packbits(np.asarray(masks, dtype=bool)).tobytes()


def serve(processor, address):
    segment = Segmenter(processor)
    os.umask(0o077)
    with Listener(address, family="AF_UNIX") as server:
        print("SAM 3 ready", address, torch.cuda.get_device_name(), flush=True)
        while True:
            with server.accept() as conn:
                try:
                    header = json.loads(conn.recv_bytes(65536))
                    h, w = header["size"]
                    prompts = header["prompts"]
                    rgb = np.frombuffer(conn.recv_bytes(3 * h * w), np.uint8).reshape(h, w, 3)
                    t = time.monotonic()
                    audit = header.get("rejected", False)
                    rows, data = segment(rgb, prompts, header["guides"], audit=audit)
                    elapsed = round((time.monotonic() - t) * 1000, 2)
                    response = dict(instances=rows)
                    if audit:
                        response["audit"] = True
                    conn.send_bytes(json.dumps(response).encode())
                    conn.send_bytes(data)
                    print(json.dumps(dict(ms=elapsed, prompts=prompts,
                                          instances=[r for r in rows if not r.get("rejected")])), flush=True)
                except (BrokenPipeError, EOFError, ConnectionResetError):
                    continue
                except Exception as exc:
                    traceback.print_exc()
                    conn.send_bytes(json.dumps(dict(error=str(exc))).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = build_sam3_image_model(checkpoint_path=args.checkpoint, load_from_HF=False, enable_inst_interactivity=True)
    serve(Sam3Processor(model), args.socket)
