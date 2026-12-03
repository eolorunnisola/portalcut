# Illinois–Duke bench test (DRAFT key)

Video: `ScreenRecording_11-21-2026 03-14-45_1.MP4` (Illinois at Duke, ESPN, first half, 24 min), cloud job.
Player: **Illinois #44**. On court until ~571 s (game clock 12:51); at the scorer's table at 645 s and 812–818 s;
on the bench with a towel 912–984 s; back on court from ~1068 s.

`key.json`: 36 keyframes every ~3 s, 520–571 s (before) and 1066–1135 s (after). Boxes are the run's tracked boxes.
Labels: `Illinois-44`; `Illinois-other` only where the number was read (or 44 is placed by elimination, see notes);
`Illinois-?` where unsure; non-orange boxes take the run's colour team (`Duke-other`) or referee flag (`ref`).

Status: labelled by Claude from enlarged crops, needs a human pass. #44 is confidently in 10 keyframes (2 before,
8 after); at 1081, 1090, 1099, 1102 s by elimination or a partial number.

    uv run python -m portalcut.follow_eval <job> eval/tracking/illinois_duke_bench/key.json \
        --player Illinois-44 --score-after 1060
