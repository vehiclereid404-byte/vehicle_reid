"""Makes the training data: train and val pictures at half size, every box called "vehicle" (YOLO format)."""
import cv2
from settings import DATA, DATASET, IMAGE_SIZE


def main():
    # val is saved as "valid", the folder name RF-DETR expects; data.yaml tells other detectors where it is
    for split, folder in [("train", "train"), ("val", "valid"), ("test", "test")]:
        (DATA / folder / "images").mkdir(parents=True, exist_ok=True)
        (DATA / folder / "labels").mkdir(parents=True, exist_ok=True)
        for src in sorted((DATASET / "detection" / "images" / split).glob("*.jpg")):
            # picture at half size
            img = cv2.resize(cv2.imread(str(src)), IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(DATA / folder / "images" / src.name), img)
            # labels: every box becomes class 0, "vehicle" (YOLO boxes are fractions, so the resize doesn't change them)
            lines = (DATASET / "detection" / "labels" / split / f"{src.stem}.txt").read_text().splitlines()
            lines = ["0 " + line.split(" ", 1)[1] for line in lines if line.strip()]
            (DATA / folder / "labels" / f"{src.stem}.txt").write_text("\n".join(lines))
    (DATA / "data.yaml").write_text("names: ['vehicle']\nnc: 1\ntrain: train/images\nval: valid/images\n")
    print("done:", DATA)


if __name__ == "__main__":
    main()
