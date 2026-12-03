"""Checks evaluate.py with tracks made from the answer key (camera 1, val). Expected:
the answer key itself -> IDF1 1.0, 0 switches; one car gets a new ID halfway -> 1 switch, IDF1 a bit below 1;
every box its own ID -> IDF1 near 0, a switch at almost every box."""
from evaluate import count, load_truth, scores


def main():
    truth = load_truth("cam01", "val")
    perfect = truth.rename(columns={"car": "track_id"})
    print("answer key itself:  ", scores(count(truth, perfect)))

    car = truth.car.iloc[0]                                        # one car gets a new ID halfway through
    halfway = truth[truth.car == car].frame.median()
    broken = perfect.copy()
    broken.loc[(broken.track_id == car) & (broken.frame > halfway), "track_id"] = -1
    print("new ID halfway:     ", scores(count(truth, broken)))

    every_box = perfect.assign(track_id=range(len(perfect)))       # every box its own ID
    print("every box its own ID:", scores(count(truth, every_box)))


if __name__ == "__main__":
    main()
