"""Trains the detector named in settings.py on the training data."""
import importlib

from settings import DATA, DETECTOR, RUN


def main():
    detector = importlib.import_module(f"detectors.{DETECTOR}")
    detector.train(DATA, RUN)


if __name__ == "__main__":     # needed on Windows when training
    main()
