"""Packs the code and the training data into transfer.zip, for training on another computer.
Delete transfer/ and transfer.zip when you're done."""
import shutil

from settings import DATA, ROOT


def main():
    out = ROOT / "transfer" / "vehicle_reid"
    shutil.rmtree(ROOT / "transfer", ignore_errors=True)
    shutil.copytree(ROOT / "detection", out / "detection", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "requirements.txt", out / "requirements.txt")
    shutil.copytree(DATA, out / DATA.relative_to(ROOT), ignore=shutil.ignore_patterns("test"))   # test stays here
    shutil.make_archive(str(ROOT / "transfer"), "zip", root_dir=ROOT / "transfer")
    print("done: transfer.zip")


if __name__ == "__main__":
    main()
