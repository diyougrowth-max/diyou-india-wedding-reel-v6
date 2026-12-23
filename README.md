# diyou-india-wedding-reel-v6

Code that builds the DIYOU Growth wedding Reel drafts. Private-review work: nothing here is approved for release.

| Folder | Contents |
|---|---|
| `diyou_v4` | Early typography tests |
| `diyou_v5` | 10 s proofs and 26 s Reels |
| `diyou_v6`, `diyou_v7` | 12 s proofs |
| `diyou_v8` | 30 s master (`render30.py`, `score.py`, `illo.py`) |

## Not included
Footage, rendered video and audio, images, brand files, fonts, models and face-tracking data are not in this repository.
The scripts will not run without them.

## Running the 30 s master
Needs Python 3, `requirements.txt`, ffmpeg, fluidsynth with `FluidR3_GM.sf2`, the source clip and font/logo files in
`diyou_v5/footage/`, and the model files in `diyou_v8/assets/`. Then, from `diyou_v8/`: `python3 render30.py`.
