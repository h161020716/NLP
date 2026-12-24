"""Local SAM 3 transport for RGB bytes, text and projected visual prompts."""

import json
import warnings
from multiprocessing.connection import Client

import numpy as np


def segment(address, rgb, prompts, guides=(), *, rejected=None):
    image = np.ascontiguousarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("SAM 3 expects an H x W x 3 uint8 image")
    h, w = image.shape[:2]
    with Client(address, family="AF_UNIX") as conn:
        header = dict(size=[h, w], prompts=prompts, guides=guides)
        if rejected is not None:
            header["rejected"] = True
        conn.send_bytes(json.dumps(header).encode())
        conn.send_bytes(image.tobytes())
        if not conn.poll(120):
            raise TimeoutError("SAM 3 did not respond")
        result = json.loads(conn.recv_bytes())
        if "error" in result:
            raise RuntimeError(result["error"])
        rows = result["instances"]
        if rejected is not None and not result.get("audit"):
            warnings.warn("SAM 3 service lacks score audit support. Only small accepted masks can be logged.")
        bits = np.frombuffer(conn.recv_bytes(), np.uint8)
    count = len(rows) * h * w
    if len(bits) != (count + 7) // 8:
        raise ValueError("Invalid SAM 3 mask size")
    masks = np.unpackbits(bits, count=count).reshape(len(rows), h, w).view(bool)
    live = []
    for row, mask in zip(rows, masks):
        item = row["label"], row["score"], mask
        if not row.get("rejected"):
            live.append(item)
        elif rejected is not None:
            rejected.append(item)
    return live
