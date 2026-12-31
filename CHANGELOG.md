# Changelog

Every version, what changed in it, and what that did to the results. Newest first. Changes that made something worse are listed too, and so are ideas that were tried and dropped.

## 0.2.0, 31 December 2026

### Added
- Results for the larger network, `weights/road-seg-b3.onnx` (EfficientNet-B3, 512x384 pictures), trained for 20 epochs on a Colab GPU in two sessions. Every command takes it with `--model`. The small one stays the default because it is five times as fast.
- The pilot notices hills. A lane keeps its width, so if it seems to get wider or narrower further ahead, the road must start to climb or fall there (`tilt` in `pilot/lanes.py`).
- Simulated hills. They tip the picture as much as on the real drive, but the ground itself stays flat.
- Four more tests, 51 in total.

### Changed
- The unsteady readings in `sim/flaws.py` are smaller. Most of what 0.1.0 took for wandering masks was hills.
- With no lines in sight, the edges of the road are ignored for 20 m. At a junction they bend into the side road and pulled the car along.

### Results

IoU on the 977 held-out comma10k photos. The same photos were used to pick the best epoch.

| | Small network | Large network |
| --- | --- | --- |
| Lane paint | 0.543 | 0.635 |
| Vehicles, people, animals | 0.757 | 0.860 |
| The same, dark photos only | 0.653 | 0.794 |
| Mean of all 5 classes | 0.821 | 0.876 |
| Time per picture, two CPU cores | 23 ms | about 120 ms |

Driving:

| | 0.1.0, small | 0.2.0, small | 0.2.0, large |
| --- | --- | --- | --- |
| Real drive, distance to the car ahead at 30 to 40 m | 14% off | 5% off | 4% off |
| Real drive, wheel away from the human's | 1.5° | 1.4° | 1.4° |
| Real drive, braking harder than 2 m/s² | 17% of the pictures | 8% | 10% |
| Real drive, hardest braking (the human: 2.2) | 5.0 m/s² | 3.0 m/s² | 5.0 m/s² |
| Lane kept in the simulator | not run with hills | 38 of 40 | 12 of 12 |
| Stops in time, 50 to 90 km/h | not run with hills | 62 of 90 | 76 of 90 |

The large network drove four of the ten scenes: `day`, `traffic`, `worn-paint` and `junctions`. The two failures of the small one were on worn paint, where version 0.1.0 also left its lane on one of the same ten roads.

### Learned
- The large network alone did not improve distances or braking on the real drive. Its masks were right, and the flat road in the code was wrong.

## 0.1.1 and 0.1.2, 31 December 2026

### Added
- The larger network, trained on Colab: `weights/road-seg-b3.onnx`. The pilot had not driven with it yet.
- This changelog.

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

- A lane that really gets wider or narrower is taken for a hill, and distances go wrong for a few seconds.
- In a curve where the paint is gone for several seconds, it drifts, and may ask for help too late. All versions do this.
- Both networks miss about half the people on foot.
- It brakes for no reason now and then on the real drive.
- It has never been scored on Indian roads.
