"""Reject malformed launch settings before starting a worker."""
import json


def load_settings(root):
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('config.json must contain an object')
    for field in ('model', 'server'):
        value = config.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'config.json requires a nonblank string for {field}')
    return config
