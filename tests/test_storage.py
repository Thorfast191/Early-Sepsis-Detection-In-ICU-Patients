import json
import os

import pandas as pd

from data_preprocessing import config, storage, utils


def check_atomic():
    path = os.path.join(config.ERROR_DIR, "_atomic_test.csv")

    def failing(tmp):
        with open(tmp, "w") as f:
            f.write("half")
        raise RuntimeError("crash while writing")
    try:
        storage.atomic_write(path, failing)
    except RuntimeError:
        pass
    assert not os.path.exists(path) and not os.path.exists(path + ".tmp"), "a half-written file was left behind"
    storage.save_csv(pd.DataFrame({"a": [1]}), path, index=False)
    assert pd.read_csv(path)["a"].tolist() == [1]
    os.remove(path)
    print("atomic save OK: a crash leaves no file, a finished save is complete")


def check_manifest_refusal():
    manifest = storage.read_manifest()
    section = storage.section_for(config.LABELS_PARQUET)
    assert section in manifest["hashes"], "the manifest has no entry for the novel checkpoints"
    assert manifest["hashes"][section]["hash"] == storage.section_hash(section)
    utils.is_done(config.LABELS_PARQUET)
    old = config.QUICK_N_PATIENTS
    config.QUICK_N_PATIENTS = old + 1
    try:
        utils.is_done(config.LABELS_PARQUET)
    except storage.StaleCheckpointError as error:
        assert "PREPROCESS_VERSION" in str(error) and "QUICK_N_PATIENTS" in str(error)
    else:
        raise AssertionError("a changed preprocessing setting was not refused")
    finally:
        config.QUICK_N_PATIENTS = old
    unknown = os.path.join(config.NOVEL_DIR, "_unknown_test.parquet")
    pd.DataFrame({"a": [1]}).to_parquet(unknown)
    try:
        utils.is_done(unknown)
    except storage.StaleCheckpointError:
        pass
    else:
        raise AssertionError("a checkpoint missing from the manifest was accepted")
    finally:
        os.remove(unknown)
    with open(config.MANIFEST_JSON) as f:
        info = json.load(f)
    print(f"manifest OK: {len(info['files'])} files listed, stale settings and unknown files are refused")


def run():
    check_atomic()
    check_manifest_refusal()


if __name__ == "__main__":
    run()
