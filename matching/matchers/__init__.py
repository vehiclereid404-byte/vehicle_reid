"""One file per matching method. Every file has the same function:

    match(tracks, fingerprints)    tracks: one row per track (cam, track_id, first, last: its first and last frame);
                                   fingerprints: one row per track, in the same order.
                                   Returns one vehicle ID per track: tracks with the same ID are the same vehicle.

To try another method: copy a file, change the inside of the function, and set MATCHER in settings.py."""
