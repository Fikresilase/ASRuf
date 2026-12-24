"""Install the inference weights in the shared, persistent models volume."""
from pathlib import Path
import os

ROOT = Path(os.environ.get("HF_HOME", "/models")) / "audio"


def download():
    from huggingface_hub import hf_hub_download, snapshot_download
    from fast_dpdfnet import optimize_t1_onnx

    ROOT.mkdir(parents=True, exist_ok=True)
    graph = ROOT / "fast-t1-v1.onnx"
    if not graph.exists():
        base = hf_hub_download("Ceva-IP/DPDFNet", "onnx/baseline.onnx",
                               revision="dd6818d00f50c836fed43a6243ebe49116de5964")
        temp = graph.with_suffix(".tmp.onnx")
        optimize_t1_onnx(base, temp)
        temp.replace(graph)
    snapshot_download("YatharthS/LavaSR", revision="b98dc8be472da45ab7b6346ad7997e1dfeb5911d",
                      allow_patterns=["enhancer_v2/*"], local_dir=ROOT / "lava")
    hf_hub_download("JorisCos/ConvTasNet_Libri2Mix_sepclean_16k", "pytorch_model.bin",
                    revision="e1ef95ab7a037950f3a606b9a56760cf94701d3d", local_dir=ROOT / "tasnet")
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
