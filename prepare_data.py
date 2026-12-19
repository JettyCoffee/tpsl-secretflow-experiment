import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
UCI = "https://archive.ics.uci.edu/static/public"
SOURCES = {
    "bank": (f"{UCI}/222/bank+marketing.zip",
             "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"),
    "credit": (f"{UCI}/350/default+of+credit+card+clients.zip",
               "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"),
}


def archive(name, local_file):
    url, expected_hash = SOURCES[name]
    if local_file is None:
        with urlopen(url, timeout=60) as response:
            content = response.read()
    else:
        content = local_file.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"{name} archive SHA-256 differs from the verified UCI source")
    return ZipFile(BytesIO(content))


def save(frame, path, expected_shape):
    if frame.shape != expected_shape:
        raise ValueError(f"{path.stem}: expected {expected_shape}, got {frame.shape}")
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("wb") as stream:
        frame.to_csv(stream, index=False, compression={"method": "gzip", "mtime": 0})
    temp_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--bank-archive", type=Path)
    parser.add_argument("--credit-archive", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with archive("bank", args.bank_archive) as bank:
        with ZipFile(BytesIO(bank.read("bank-additional.zip"))) as additional:
            with additional.open("bank-additional/bank-additional-full.csv") as source:
                save(pd.read_csv(source, sep=";"), args.output / "bank.csv.gz", (41188, 21))
        with ZipFile(BytesIO(bank.read("bank.zip"))) as standard:
            small = standard.read("bank.csv")
            if hashlib.sha256(small).hexdigest() != "dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde":
                raise ValueError("bank_marketing differs from the SecretFlow course dataset")
            save(pd.read_csv(BytesIO(small), sep=";"), args.output / "bank_marketing.csv.gz", (4521, 17))
    with archive("credit", args.credit_archive) as credit:
        with credit.open("default of credit card clients.xls") as source:
            frame = pd.read_excel(source, header=1, engine="xlrd")
            save(frame, args.output / "credit.csv.gz", (30000, 25))


if __name__ == "__main__":
    main()
