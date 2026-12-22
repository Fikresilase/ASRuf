"""Install the inference weights in the shared, persistent models volume."""
from pathlib import Path
import os

SE = "MossFormer2_SE_48K"
GAN = "MossFormerGAN_SE_16K"
SR = "MossFormer2_SR_48K"
SS = "MossFormer2_SS_16K"
REVISIONS = {
    SE: "eff8c97925c8bec812af707814b3e5d777fd4503",
    GAN: "dcb1b20e1e44d435090072ab9b223c792ea1f624",
    SR: "39eb1f25ea84f5e0315ade9ac0070fff216fc690",
    SS: "407cb030cd66340918ebb6c8cc63b18f8592cdbe",
}
ROOT = Path(os.environ.get("HF_HOME", "/models")) / "audio"


def download():
    from huggingface_hub import snapshot_download

    for name, revision in REVISIONS.items():
        print("Caching", name, flush=True)
        snapshot_download(
            f"alibabasglab/{name}", revision=revision,
            local_dir=ROOT / "checkpoints" / name,
            allow_patterns=["last_best_checkpoint", "last_best_checkpoint.pt",
                            "last_best_checkpoint_g.pt", "last_best_checkpoint_m.pt"],
        )
    download_wesep()


def download_wesep():
    import hashlib
    import shutil
    import tarfile
    import tempfile
    import urllib.request

    dest = ROOT / "wesep"
    if all((dest / name).is_file() for name in ("config.yaml", "avg_model.pt")):
        return
    dest.mkdir(exist_ok=True, parents=True)
    url = ("https://www.modelscope.cn/api/v1/datasets/wenet/wesep_pretrained_models/"
           "repo?Revision=master&FilePath=bsrnn_ecapa_vox1.tar.gz")
    with tempfile.TemporaryFile() as archive:
        with urllib.request.urlopen(url, timeout=180) as response:
            shutil.copyfileobj(response, archive)
        archive.seek(0)
        if hashlib.file_digest(archive, "sha256").hexdigest() != (
            "a129b8247e47a2a2fe7407768c69a55c0f97433ba1016c943e9afa1ad2414ffb"
        ):
            raise ValueError("Unexpected WeSep weights")
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            for name in ("config.yaml", "avg_model.pt"):
                temp = dest / (name + ".part")
                with tar.extractfile("./" + name) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                temp.replace(dest / name)


if __name__ == "__main__":
    download()
