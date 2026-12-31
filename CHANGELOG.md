# Changelog

Every version, what changed in it, and what that did to the results. Newest first. Changes that made something worse are listed too, and so are ideas that were tried and dropped.

## Unreleased

### Added
- A larger network (EfficientNet-B3, 512x384 pictures), trained for 20 epochs on a Colab GPU in two sessions. It is not in the repository yet, and the pilot has not driven with it.
- This changelog.

### Results

IoU on the 977 held-out comma10k photos. The same photos were used to pick the best epoch.

| | Starter network | New network |
| --- | --- | --- |
| Lane paint | 0.543 | 0.635 |
| Vehicles, people, animals | 0.757 | 0.860 |
| The same, dark photos only | 0.653 | 0.794 |
| Road | 0.881 | 0.925 |
| Mean of all 5 classes | 0.821 | 0.876 |
| Time per picture, two CPU cores | 22 ms | about 119 ms |

This passes both checks of stage 2 in the roadmap.

## 0.1.0, 31 December 2026

### Added
- The simulator has the flaws of a real drive: the camera nods with the car, and the reading of the car ahead wanders (`sim/flaws.py`). `--clean` switches them off.
- A `junctions` scene, where all lines stop for about 20 m.
- Five more tests, 47 in total.

### Changed
- The pilot aims 1.5 seconds ahead (was 1.1), which steadies the steering on the real road.
- The distance filter compares rows of pixels, not metres, so far readings no longer make it jumpy (`pilot/lead.py`).
- It brakes harder than 3 m/s² only when the gap seems to be closing fast, and then up to 8 (was 5).
- It corrects for the nose of the car dipping under braking. Without that, the car ahead seemed to move away just when it mattered.

### Results

| | 0.0.6 | 0.1.0 |
| --- | --- | --- |
| Stops in time from 60 km/h, rough simulator | 3 of 18 | 18 of 18 |
| Real drive, braking harder than 3 m/s² | 7% of the pictures | 2% |
| Real drive, wheel away from the human's | 2.3° | 1.5° |
| Real drive, braking harder than 2 m/s² | 13% of the pictures | 17% (worse) |
| Real drive, distance error at 20 to 30 m | 6% | 15% (worse) |
| Usual distance from the lane middle, `day` | 8 cm | 12 cm (worse) |

### Tried and dropped
- Holding the course whenever no line is visible. It helped at junctions, but with worn paint the car left its lane.
- Never braking more than 2 m/s² harder than needed. It stopped most false braking, but then the pilot hit cars that brake hard.

## 0.0.0 to 0.0.6, 30 December 2026

First version, uploaded in parts.

- A segmentation network with five classes, trained for an hour on two CPU cores.
- The pilot: lane tracking, distance to the car ahead, steering, pedal, and asking for help.
- A simulator with nine scenes and a scorecard.
- Tools to calibrate a camera, run on recorded video, compare with a human driver, and label new footage.
- A Colab notebook, a roadmap and 42 tests.

## Known problems

- It misses about half the people on foot (starter network).
- It brakes for no reason now and then on the real drive.
- It has never been scored on Indian roads.