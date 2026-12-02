import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_author_released_pair_payload_is_unpacked():
    payload = [("mp-1", "data_mp-1\n"), ("oqmd-2", "data_oqmd-2\n")]
    reader = load_module(
        "mat2seq_payload",
        "src/encoder_training/data_preparation/mat2seq_payload.py",
    )
    assert list(reader.iter_records(payload)) == payload
