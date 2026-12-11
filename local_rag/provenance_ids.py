"""Lightweight stable identifier primitives, independent of models and schemas."""
import hashlib
import json


def identity(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def legacy_source_id(path):
    return identity(['file',str(path)])
