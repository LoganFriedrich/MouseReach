"""Shared paths and helpers of the per-segment steps of the chain (versions v3a, v3b, ...): the steps folder of the call and the record of the video."""
from .. import run_env
import csv
import json
import os
from pathlib import Path

from . import edgeseg_common as EC

INV = None
OUT = run_env.steps_dir()
READER = None


def trusted():
    return EC.load_trusted()


def reader_split():
    return {}


def group_of(video, rec, sp):
    """calib / test / train (the reader's own split) or 'unseen_unsplit' (ground-truthed, not in the split table: never in the reader's data)
    or 'not_read' (the two videos the reader excludes)"""
    if video in sp:
        return sp[video]
    if rec["group"] == "gt_not_in_split":
        return "unsplit"
    return "not_read"


def load_chain(label):
    d = OUT / "_chain" / label
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")}
