"""Readers for the author-released Mat2Seq pickle payload formats."""


def iter_records(payload):
    if isinstance(payload, dict):
        yield from payload.items()
        return
    for index, value in enumerate(payload):
        if isinstance(value, (tuple, list)) and len(value) == 2:
            yield str(value[0]), value[1]
        elif isinstance(value, dict):
            yield str(value.get("material_id", value.get("id", index))), value.get("cif", value)
        else:
            yield str(index), value
