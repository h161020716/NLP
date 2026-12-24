"""Observation profile of the harness: the official eval resolution, with depth for the planner."""

from omnigibson.eval.utils.eval_utils import EVAL_CAMERA_ROLES
from omnigibson.eval.wrappers import RGBDFullResWrapper
from omnigibson.eval.wrappers.default_wrapper import EVAL_LOW_RES


class RGBD224Wrapper(RGBDFullResWrapper):
    """RGB-D at the official default eval resolution (224x224, DefaultWrapper) from every camera.
    DefaultWrapper renders RGB only; the planner also needs depth to back-project pixels."""

    @classmethod
    def camera_spec(cls) -> dict:
        return {"modalities": ["rgb", "depth_linear"], "resolution": {role: EVAL_LOW_RES for role in EVAL_CAMERA_ROLES}}


class RGBDSeg224Wrapper(RGBD224Wrapper):
    """RGBD224Wrapper plus ground-truth instance-ID segmentation from the HEAD camera only: the stand-in for
    SAM3 that memory layer 2 reads (user 2026-12-13). camera_spec applies to every camera, so the env server
    adds HEAD_MODALITIES to the head sensor after creation, as the official replay does. Policies and the
    planner never see it; the official eval forbids it."""

    HEAD_MODALITIES = ("seg_instance_id",)
