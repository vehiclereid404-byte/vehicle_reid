"""One file per ReID model. Every file has the same functions:

    train(run_dir)                       train on dataset/reid/train, save the model in run_dir
    load(run_dir)                        the model trained in run_dir; the untrained one if run_dir has none
    fingerprints(model, images, cams)    one fingerprint per photo: images are PIL pictures, cams are numbers
                                         0-3 (cam01-cam04); returns a numpy array, one row per photo

To try another model: copy a file, change the inside of the functions, and set MODEL in settings.py."""
