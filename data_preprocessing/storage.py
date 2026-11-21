"""Atomic saves, the preprocessing manifest, resume summaries and the move into the Drive layout.

Every file is written to `<name>.tmp` next to its final place and then renamed, so a file
that is still being written (or still syncing) is never mistaken for a finished checkpoint.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess

from data_preprocessing import config


class StaleCheckpointError(RuntimeError):
    """The preprocessed data was built with other settings than the current config."""


# ---- atomic writes ----

def atomic_write(path, write):
    """Call write(tmp_path), then rename tmp_path to path in one step."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_parquet(df, path, index=True):
    atomic_write(path, lambda tmp: df.to_parquet(tmp, index=index))


def save_csv(df, path, **kwargs):
    atomic_write(path, lambda tmp: df.to_csv(tmp, **kwargs))


def save_json(obj, path, **kwargs):
    def write(tmp):
        with open(tmp, "w") as f:
            json.dump(obj, f, **kwargs)
    atomic_write(path, write)


def save_text(text, path):
    def write(tmp):
        with open(tmp, "w") as f:
            f.write(text)
    atomic_write(path, write)


def save_torch(obj, path):
    import torch
    atomic_write(path, lambda tmp: torch.save(obj, tmp))


def save_figure(fig, path, **kwargs):
    fmt = os.path.splitext(path)[1].lstrip(".") or "png"
    atomic_write(path, lambda tmp: fig.savefig(tmp, format=fmt, **kwargs))


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


# ---- the manifest of preprocessed_data_XX ----

_GIT = None
_MANIFEST = {"mtime": None, "data": None}


def git_commit():
    global _GIT
    if _GIT is None:
        try:
            head = subprocess.run(["git", "-C", config.REPO_DIR, "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "-C", config.REPO_DIR, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True).stdout.strip()
            _GIT = head + ("-dirty" if dirty else "")
        except (OSError, subprocess.CalledProcessError):
            _GIT = "unknown"
    return _GIT


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def section_values(section):
    keys = config.FACULTY_KEYS if section == "faculty" else config.FACULTY_KEYS + config.NOVEL_KEYS
    return {k: getattr(config, k) for k in keys}


def section_hash(section):
    text = json.dumps(section_values(section), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def section_for(path):
    """Which part of the manifest covers this file: faculty, novel_full, novel_quick, or None."""
    path = os.path.abspath(path)
    for section, folder in [("faculty", config.PROCESSED_DIR),
                            ("novel_quick", os.path.join(config.PREPROCESSED_DIR, "novel_quick")),
                            ("novel_full", os.path.join(config.PREPROCESSED_DIR, "novel"))]:
        if path.startswith(os.path.abspath(folder) + os.sep):
            return section
    return None


def read_manifest():
    path = config.MANIFEST_JSON
    if not os.path.exists(path):
        return {"preprocess_version": config.PREPROCESS_VERSION, "created": now(),
                "git_commit_created": git_commit(), "hashes": {}, "files": {}}
    mtime = os.path.getmtime(path)
    if _MANIFEST["mtime"] != mtime:
        with open(path) as f:
            _MANIFEST["data"] = json.load(f)
        _MANIFEST["mtime"] = mtime
    return json.loads(json.dumps(_MANIFEST["data"]))


def write_manifest(manifest):
    manifest["updated"] = now()
    save_json(manifest, config.MANIFEST_JSON, indent=2, default=str)


def relative(path):
    return os.path.relpath(os.path.abspath(path), config.PREPROCESSED_DIR)


def check(path):
    """Refuse to reuse a preprocessed checkpoint built with other settings (or unknown origin)."""
    section = section_for(path)
    if section is None:
        return
    manifest = read_manifest()
    entry = manifest["hashes"].get(section)
    if entry is not None and entry["hash"] != section_hash(section):
        old, new = entry["config"], json.loads(json.dumps(section_values(section), default=str))
        changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise StaleCheckpointError(
            "\n" + "!" * 78 + f"\nSTALE PREPROCESSED DATA in {config.PREPROCESSED_DIR}\n"
            f"The '{section}' checkpoints were built with other settings: {changed}\n"
            f"Refusing to reuse them. Bump PREPROCESS_VERSION in data_preprocessing/config.py "
            f"(now '{config.PREPROCESS_VERSION}') to build a new preprocessed_data_XX folder.\n" + "!" * 78)
    if os.path.exists(path) and relative(path) not in manifest["files"]:
        raise StaleCheckpointError(
            f"{path} exists but is not listed in {config.MANIFEST_JSON}, so its settings are unknown. "
            f"Delete it to rebuild it, or bump PREPROCESS_VERSION.")


def record(path, rows, columns):
    """Add a finished checkpoint to the manifest (after it was renamed into place)."""
    section = section_for(path)
    if section is None:
        return
    manifest = read_manifest()
    manifest["hashes"].setdefault(section, {"hash": section_hash(section), "config": section_values(section),
                                            "recorded": now()})
    manifest["files"][relative(path)] = {"rows": int(rows), "columns": int(columns), "saved": now(),
                                         "git_commit": git_commit()}
    write_manifest(manifest)


# ---- resume summaries ----

def resume_summary(stage, statuses):
    """statuses: {item name: 'done' | 'partial' | 'pending'}. Prints the counts and the partial items."""
    counts = {s: sum(v == s for v in statuses.values()) for s in ["done", "partial", "pending"]}
    print(f"[resume] {stage}: {counts['done']} done, {counts['partial']} partial, {counts['pending']} pending"
          + ("" if config.RESUME else " (RESUME = False: everything is redone)"))
    for name, status in statuses.items():
        if status == "partial":
            print(f"    partial: {name}")
    return counts


# ---- one-time move of the old local data/ folder into the Drive layout ----

def migrate_local(old_data_dir, dry_run=False):
    """Copy the old checkpoints (repo data/ folder) into the new layout and list them in the manifest.

    Only the raw zip and the preprocessing checkpoints are copied; old training results are
    not, because the model code changed (double balancing, OAC, DL scheduler). Files that
    already exist in the new layout are left alone. Nothing is deleted from data/.
    """
    import pyarrow.parquet as pq

    old_processed = os.path.join(old_data_dir, "processed")
    plan = []
    zip_path = os.path.join(old_data_dir, "raw", os.path.basename(config.RAW_ZIP))
    if os.path.exists(zip_path):
        plan.append((zip_path, config.RAW_ZIP))
    for name in sorted(os.listdir(old_processed)):
        src = os.path.join(old_processed, name)
        if name.startswith("sepsis_") and name.endswith(".parquet"):
            plan.append((src, os.path.join(config.PROCESSED_DIR, name)))
    for sub, target in [("", os.path.join(config.PREPROCESSED_DIR, "novel")),
                        ("quick", os.path.join(config.PREPROCESSED_DIR, "novel_quick"))]:
        folder = os.path.join(old_processed, sub)
        for root, _, files in os.walk(folder):
            if sub == "" and os.path.relpath(root, folder).split(os.sep)[0] == "quick":
                continue
            for name in sorted(files):
                at_top = os.path.normpath(root) == os.path.normpath(old_processed)
                if not name.endswith(".parquet") or (at_top and name.startswith("sepsis_")):
                    continue
                src = os.path.join(root, name)
                plan.append((src, os.path.join(target, os.path.relpath(src, folder))))
    copied = []
    for src, dst in plan:
        if os.path.exists(dst):
            continue
        if dry_run:
            print(f"would copy {src} -> {dst}")
            continue
        atomic_write(dst, lambda tmp, s=src: shutil.copy2(s, tmp))
        assert os.path.getsize(dst) == os.path.getsize(src), f"size mismatch after copying {src}"
        copied.append(dst)
    if dry_run:
        return plan
    # the quick and full novel sections are recorded with the hash of their own mode
    manifest = read_manifest()
    for dst in [d for _, d in plan if d.endswith(".parquet")]:
        section = section_for(dst)
        quick = section == "novel_quick"
        values = section_values(section)
        if section != "faculty":
            values["QUICK_MODE"] = quick
            if quick != config.QUICK_MODE:
                values["ML_TRAIN_ROWS_CAP"] = 10_000 if quick else 50_000
        digest = hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]
        manifest["hashes"].setdefault(section, {"hash": digest, "config": values, "recorded": now()})
        meta = pq.read_metadata(dst)
        manifest["files"][relative(dst)] = {"rows": meta.num_rows, "columns": meta.num_columns, "saved": now(),
                                            "git_commit": git_commit(), "source": "migrated from " + old_data_dir}
    write_manifest(manifest)
    print(f"copied {len(copied)} files into {config.STORAGE_DIR} ({len(plan) - len(copied)} were already there)")
    return copied


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "migrate":
        source = sys.argv[2] if len(sys.argv) > 2 else os.path.join(config.REPO_DIR, "data")
        migrate_local(source, dry_run="--dry-run" in sys.argv)
    else:
        print("usage: python -m data_preprocessing.storage migrate [old data folder] [--dry-run]")
