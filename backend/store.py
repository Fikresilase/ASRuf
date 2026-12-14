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
