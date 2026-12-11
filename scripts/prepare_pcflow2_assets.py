"""Prepare the pinned Magpie assets and preserve existing validation files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs/train_magpie_large_pcflow_b32.json"
DATASET = "Enderfga/SolarRenderer-Data"
REVISION = "607df0191a6b928694a4abb226e262a279105f3b"
MODEL = "Wan-AI/Wan2.2-TI2V-5B"
TOKENIZER = "google/umt5-xxl/tokenizer.json"
TOKENIZER_SHA256 = "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b"
MODEL_FILES = (
    "Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", TOKENIZER,
    "google/umt5-xxl/tokenizer_config.json", "google/umt5-xxl/special_tokens_map.json",
    "google/umt5-xxl/spiece.model",
)
WEIGHT_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def require(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty asset: {path}")
    return path


def indexed_model_files(model_dir):
    index = json.loads(require(model_dir / WEIGHT_INDEX).read_text(encoding="utf-8"))
    return (*MODEL_FILES, *sorted(set(index["weight_map"].values())))


def check_model(model_dir):
    for name in indexed_model_files(model_dir):
        require(model_dir / name)


def pending_model_files(model_dir):
    try:
        names = indexed_model_files(model_dir)
    except FileNotFoundError:
        names = (WEIGHT_INDEX, "diffusion_pytorch_model-*.safetensors", *MODEL_FILES)
    missing = []
    for name in names:
        try:
            require(model_dir / name)
        except FileNotFoundError:
            missing.append(name)
    return missing


def download_tokenizer_from_mirror(model_dir):
    from huggingface_hub import hf_hub_download

    tokenizer = Path(hf_hub_download(
        MODEL, TOKENIZER, revision="main",
        endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        etag_timeout=30,
    ))
    with tokenizer.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != TOKENIZER_SHA256:
            raise ValueError(f"Unexpected checksum for {tokenizer}")
    destination = model_dir / TOKENIZER
    # Replace only after verification, including when a previous attempt left an empty file.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copyfile(tokenizer, staged)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def prepare_model(model_dir):
    remaining = pending_model_files(model_dir)
    if not remaining:
        return

    from modelscope import snapshot_download
    from modelscope_hub.errors import FileDownloadError

    revision = os.environ.get("WAN_MODEL_REVISION", "master")
    for attempt in range(2):
        try:
            snapshot_download(MODEL, revision=revision, local_dir=str(model_dir),
                              max_workers=4, allow_patterns=remaining)
        except FileDownloadError:
            remaining = pending_model_files(model_dir)
            if not remaining:
                return
            if attempt == 0:
                print("ModelScope download failed. Retrying pending Wan files.", flush=True)
                continue
            if revision != "master" or remaining != [TOKENIZER]:
                raise
            print("ModelScope tokenizer download failed. Trying the Hugging Face mirror.", flush=True)
            download_tokenizer_from_mirror(model_dir)
        check_model(model_dir)
        return


def check_shard(path):
    with tarfile.open(require(path), "r:") as archive:
        if archive.next() is None:
            raise ValueError(f"Empty training shard: {path}")


def download_dataset(filename, directory):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        DATASET, filename, repo_type="dataset", revision=REVISION,
        endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        local_dir=directory, etag_timeout=30,
    ))


def prepare_shards(dataset_dir, shards):
    def fetch(name):
        check_shard(download_dataset(name, dataset_dir))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, _ in enumerate(pool.map(fetch, shards), 1):
            print(f"Magpie shards ready: {index}/{len(shards)}", flush=True)


def publish_new(path, write):
    """Publish a complete asset without replacing a concurrently created file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        write(staged)
        try:
            os.link(staged, path)
        except FileExistsError:
            pass
    finally:
        staged.unlink(missing_ok=True)


def check_validation(cfg):
    from PIL import Image
    import av

    root = ROOT / cfg["validation"]["data_dir"]
    size = (cfg["width"], cfg["height"])
    for case in cfg["validation"]["cases"]:
        folder = root / case
        for filename in ("condition.mp4", "render.mp4"):
            with av.open(str(require(folder / filename))) as container:
                stream = container.streams.video[0]
                if (stream.width, stream.height) != size or abs(float(stream.average_rate) - cfg["fps"]) > .05:
                    raise ValueError(f"Unexpected video size or FPS: {folder / filename}")
        with Image.open(require(folder / "first_frame.png")) as frame:
            if frame.size != size:
                raise ValueError(f"Existing validation reference has an incompatible size: {folder}")
        require(folder / "prompt.txt")


def prepare_validation(cfg):
    import av
    from prompt_rewrite import rewrite_prompt

    root = ROOT / cfg["validation"]["data_dir"]
    cache = ROOT / ".cache/magpie-heldout"
    cases = cfg["validation"]["cases"]
    names = ("condition.mp4", "render.mp4", "first_frame.png", "prompt.txt")
    if all((root / case / name).is_file() for case in cases for name in names):
        check_validation(cfg)
        return
    index = download_dataset("benchmark/heldout/cases.jsonl", cache)
    rows = {}
    with index.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                rows[row["clip_id"]] = row

    for case in cases:
        folder = root / case
        row = rows[case]
        for name in ("condition.mp4", "render.mp4"):
            if not (folder / name).exists():
                media = download_dataset(row["files"][name], cache)
                publish_new(folder / name, lambda path: shutil.copyfile(media, path))
        if not (folder / "first_frame.png").exists():
            # The released PNGs may be 1920x1080. Use the native GT video frame.
            with av.open(str(folder / "render.mp4")) as container:
                frame = next(container.decode(video=0)).to_image().convert("RGB")
            if frame.size != (cfg["width"], cfg["height"]):
                raise ValueError(f"Unexpected native reference size for {case}: {frame.size}")
            publish_new(folder / "first_frame.png", lambda path: frame.save(path, format="PNG"))
        prompt = rewrite_prompt(row["prompt"], row["inputs"])
        publish_new(folder / "prompt.txt", lambda path: path.write_text(prompt + "\n", encoding="utf-8"))
    check_validation(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check local assets")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    model_dir = ROOT / cfg["model_dir"]
    dataset_dir = ROOT / cfg["dataset_dir"]
    shards = json.loads((ROOT / cfg["selected_shards"]).read_text(encoding="utf-8"))
    if args.check:
        check_model(model_dir)
        for shard in shards:
            check_shard(dataset_dir / shard)
        require(ROOT / cfg["prompt_index"])
        if cfg.get("validation"):
            check_validation(cfg)
        print("Training and validation assets verified.")
        return
    prepare_model(model_dir)
    prepare_shards(dataset_dir, shards)
    if cfg.get("validation"):
        prepare_validation(cfg)


if __name__ == "__main__":
    main()
