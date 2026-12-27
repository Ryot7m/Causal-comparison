import os
from contextlib import closing
from functools import lru_cache
from uuid import uuid4

import boto3


@lru_cache
def get_s3():
    return boto3.client("s3")


def csv_save(contents: bytes) -> str:
    key = f"uploads/{uuid4().hex}.csv"

    get_s3().put_object(
        Bucket=os.environ["UPLOAD_BUCKET"],
        Key=key,
        Body=contents,
        ContentType="text/csv",
    )
    return key


def csv_read(key: str) -> bytes:
    response = get_s3().get_object(
        Bucket=os.environ["UPLOAD_BUCKET"],
        Key=key,
    )
    with closing(response["Body"]) as body:
        return body.read()


def csv_delete(key: str | None) -> None:
    if key:
        get_s3().delete_object(
            Bucket=os.environ["UPLOAD_BUCKET"],
            Key=key,
        )