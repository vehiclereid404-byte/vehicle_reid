"""Checks evaluate.py with fake boxes made from the labels.
Expected: perfect -> 1.0 everywhere; 10% missing -> recall 0.9; shifted -> about 0
(a few shifted boxes land on a neighbouring parked car on cam02, so not exactly 0);
moving cars on the road: perfect -> 1.0; boxes only on parked cars -> all left out (0 guesses)."""
from evaluate import evaluate, evaluate_part, load_labels, on_road


def main():
    labels = load_labels("val")

    perfect = labels.assign(score=1.0)
    print("perfect:    ", evaluate(perfect, labels))

    missing = perfect.sample(frac=0.9, random_state=0)
    print("10% missing:", evaluate(missing, labels))

    width = labels.x2 - labels.x1                     # move every box right by half its width: overlap 0.33
    shifted = perfect.assign(x1=labels.x1 + width / 2, x2=labels.x2 + width / 2)
    print("shifted:    ", evaluate(shifted, labels))

    moving_on_road = (labels.state != "parked") & on_road(labels)
    print("moving, perfect:         ", evaluate_part(perfect[on_road(perfect)], labels, moving_on_road))
    parked = perfect[labels.state == "parked"]
    print("moving, only parked boxes:", evaluate_part(parked[on_road(parked)], labels, moving_on_road))


if __name__ == "__main__":
    main()
