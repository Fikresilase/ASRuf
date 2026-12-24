import json
import os
from io import BytesIO

import psycopg
from minio import Minio
from psycopg.rows import dict_row

LANGUAGES = {
    "am": "SaarAI/Amharic-ASR-v3",
    "ar": "CohereLabs/cohere-transcribe-2.0-nano",
    "om": "addisai/addis-scribe-oromo-streaming",
    "ti": "badrex/Ethio-ASR-multilingual-600M",
    "so": "Ogaal-Labs/Ogaal-CTC",
}
BUCKET = "recordings"
WEB = "web"  # Owner of everything uploaded through the website.
FINISHED = ("Ready", "Failed", "Needs language")


def db():
    return psycopg.connect(row_factory=dict_row)


def storage():
    return Minio(
        "minio:9000",
        os.environ["MINIO_ROOT_USER"],
        os.environ["MINIO_ROOT_PASSWORD"],
        secure=False,
    )


def put(key, value):
    data = json.dumps(value, ensure_ascii=False).encode()
    storage().put_object(BUCKET, key, BytesIO(data), len(data), "application/json")


def get(key):
    response = storage().get_object(BUCKET, key)
    try:
        return json.load(response)
    finally:
        response.close()
        response.release_conn()


def available_gib():
    with open("/proc/meminfo") as info:
        return next(int(line.split()[1]) for line in info if line.startswith("MemAvailable:")) / 2**20


def inference(*args):
    """Allow the two services to overlap with enough memory, serialize under pressure."""
    import subprocess
    import sys
    import time

    with db() as conn:
        lock = "pg_advisory_xact_lock_shared" if available_gib() >= 16 else "pg_advisory_xact_lock"
        conn.execute(f"SELECT {lock}(17053)")
        if available_gib() < 6:
            print("Waiting for at least 6 GiB of available memory", flush=True)
            while available_gib() < 6:
                time.sleep(3)
        subprocess.run([sys.executable, "-u", *map(str, args)], check=True)
