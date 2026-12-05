"""Trains the ReID model named in settings.py on the training photos, and saves it in its run folder.
If it stops, start it again: it continues from the last saved epoch."""
import importlib

import truststore
from settings import MODEL, RUN


def main():
    truststore.inject_into_ssl()                   # the university proxy re-signs web traffic (weights download)
    RUN.mkdir(parents=True, exist_ok=True)
    importlib.import_module(f"models.{MODEL}").train(RUN)


if __name__ == "__main__":     # needed on Windows when training
    main()
