import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ['CTI_LADE_OUTPUT']).resolve()
SOURCE = Path(os.environ['CTI_LADE_DATA']).resolve()
PROJECT = SOURCE.parent


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as file:
        return json.load(file)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    opener = gzip.open if path.suffix == '.gz' else open
    options = {'compresslevel': 3} if path.suffix == '.gz' else {}
    with opener(temp, 'wt', encoding='utf-8', **options) as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    os.replace(temp, path)


def seed(config, purpose, *parts):
    key = json.dumps([config['seed_roots'][purpose], purpose, *parts], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')


def config_path():
    return Path(__file__).with_name('config.json')
