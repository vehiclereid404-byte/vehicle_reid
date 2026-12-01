"""One file per detector. Every file has the same three functions:

    train(data_dir, run_dir)   train on the pictures in data_dir (YOLO format), save everything in run_dir
    load(run_dir)              load the trained model from run_dir
    predict(model, image)      boxes in one PIL image: a list of (x1, y1, x2, y2, score) in that image's pixels

To use another detector: copy rfdetr.py to a new file (for example yolo.py), change the inside of the
three functions, and set DETECTOR in settings.py to the new file's name. Nothing else changes.
"""
