"""One file per tracker. Every file has the same two functions:

    new()                    a fresh tracker, for one camera
    update(tracker, boxes)   give it the boxes of the next frame: an array of rows (x1, y1, x2, y2, score);
                             it returns the cars it follows now: a list of (track_id, x1, y1, x2, y2)

To use another tracker: copy botsort.py to a new file (for example bytetrack.py), change the inside of
the two functions, and set TRACKER in settings.py to the new file's name. Nothing else changes.
"""
