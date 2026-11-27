"""Portable saved configurations: one model template plus exact per-run changes."""
import copy
import hashlib
import json
from thesis3d.io import read_json


def decode(value):
    if isinstance(value,dict):
        if set(value)=={'__tuple__'}:
            return tuple(decode(v) for v in value['__tuple__'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


def load_configuration(repository,relative):
    recipe=decode(read_json(repository/relative))
    data=copy.deepcopy(decode(read_json(repository/recipe['base'])))
    for change in recipe['changes']:
        target=data
        for key in change['path'][:-1]:target=target[key]
        key=change['path'][-1]
        if change.get('delete'):target.pop(key)
        else:target[key]=change['value']
    return data


def configuration_hash(repository,relative):
    def typed(value):
        if isinstance(value,tuple):return {'__tuple__':[typed(v) for v in value]}
        if isinstance(value,list):return [typed(v) for v in value]
        if isinstance(value,dict):return {k:typed(v) for k,v in value.items()}
        return value
    data=typed(load_configuration(repository,relative))
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
