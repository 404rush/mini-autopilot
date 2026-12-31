# Roadmap

The code already covers the whole loop once, in its simplest form: see, measure, decide, steer. Each stage below makes one part better, and each ends with a check that can fail.

| Stage | What gets built | The check |
| --- | --- | --- |
| 1. Rebuild the core by hand | `pixel_to_ground`, `steering_curvature` and `acceleration`, each written again from an empty function | `python -m pytest` is green again |
| 2. Better eyes | A larger network, trained on a GPU with `notebooks/train_on_colab.ipynb` | `python -m train.evaluate` shows lane paint above 0.54, and vehicles in dark photos above 0.65. Done in 0.2.0: 0.63 and 0.79 |
| 3. Indian roads | Two filmed drives, about 30 corrected frames, more once those work | A better score than the starter weights on the drive that was kept out of training |
| 4. Metres that can be trusted | One camera calibrated with a tape measure | `python -m pilot.measure` is within 10% for objects at 10, 20 and 30 m |
| 5. A harder world | `Driver` connected to MetaDrive, with junctions and traffic that reacts | The same scorecard over 10 km |
| 6. Learn the path itself | A second network that goes from the last few pictures straight to a path | It beats the hand-written version on the same scorecard |
| 7. A model car (optional) | An RC car with a Raspberry Pi and a camera | Ten laps of a taped track without touching the line |

## Notes

**Stage 1.** One function at a time: empty it, watch the tests fail, write it again. `tests/test_ground.py` has one case worked out by hand.

**Stage 2.** Finished. `weights/road-seg-b3.onnx` is the result.

**Stage 3.** Filming needs a phone in a rigid mount behind the windscreen, held sideways, with video stabilisation switched off, because stabilisation shifts the picture around and ruins the calibration. A GPS logger app records the speed. Everything is started before the drive and left alone during it. The passenger seat of somebody else's car works just as well. Then:

```bash
python -m train.own_frames pick drive1.mp4 --count 20
python -m train.own_frames pick drive2.mp4 --count 10 --held-out
# correct the files in data/mine/paint in GIMP or Krita, with the pencil tool
python -m train.own_frames finish data/mine

python -m train.train --data data/comma10k --own data/mine --start-from weights/road-seg-s.pt --lr 5e-4 --epochs 0.3 --out runs/own
python -m train.export runs/own/last.pt runs/own/road-seg.onnx
python -m train.evaluate --data data/mine                                 # starter weights
python -m train.evaluate --data data/mine --model runs/own/road-seg.onnx  # after the new frames
```

This improves the small network, and the training step takes about ten minutes on two CPU cores. The large network needs a GPU, its own checkpoint (`best.pt` from the Colab run) and `--encoder efficientnet_b3 --size 512 384`. A mask is easiest to correct as a half transparent layer above its photo from `data/mine/img`. Before saving, the photo has to go and the mask has to be solid again. The held-out frames need the most care. Their masks were drafted by the starter network, so every mistake that is left in them counts in its favour. Lane paint in those is best drawn again from nothing.

Without a camera car, the [India Driving Dataset](https://idd.insaan.iiit.ac.in/) is a start. It is full of scooters and people on foot, and people are what the starter network misses most. It needs a free account and is offered for research, so its terms matter before any weights are released. It also has a trap: there is no class for lane paint, which is labelled as road. Mapped straight across, it would teach the network to stop seeing lane lines. Its road pixels should be set to 255 (ignore) wherever the current network sees paint.

**Stage 4.** The field of view comes first, because every distance depends on it. A tape measure, filmed straight on from a known distance, gives it away: the angle is 2 × atan(visible width / 2 / distance). If 1.30 m of tape fits in the picture from 1 m away, that is 66 degrees. It has to be measured in the same video mode that is used on the road.

Then comes a drive with `pilot.video`, which prints the tilt and height it worked out. With the camera still in the same position, objects go on the ground in an empty car park at measured distances, and `pilot.measure` says where it thinks they are:

```bash
python -m pilot.video drive.mp4 --field-of-view 66 --speed speeds.txt
python -m pilot.measure carpark.mp4 --field-of-view 66 --mount-height 1.31 --tilt 3.2 0.4
```

**Stage 5.** The bundled simulator was written together with the pilot, so both have the same blind spots. [MetaDrive](https://github.com/metadriverse/metadrive) was written by other people. Its pictures look different, so the network needs a round of training on them first. That costs no labelling, because its semantic camera hands out the correct classes along with each picture, lane lines included.

**Stage 6.** Copying a good driver is not enough, because the copy never sees what to do after a mistake. The simulator can push the car off its line on purpose and record the way back. After that, comma2k19 has 33 hours of real driving with the driver's steering. It is about 100 GB in ten parts, and one part is enough to begin with. Tesla's city driving since FSD v12 and openpilot 1.0 both work this way, without a separate segmentation step.

**Stage 7.** The code expects a full-size car. For a model at 1:9, every length and speed in the config is multiplied by 9: camera height, wheelbase, lane width, speed. `dive` has to be measured again, or set to 0. The acceleration that comes out is then divided by 9. The network will also need pictures of the track, since tape on a floor looks nothing like paint on tar. [Donkeycar](https://docs.donkeycar.com/) covers the hardware side: which RC cars work, a parts list, and code for the motor and the steering servo.

## Out of scope

Anything that sends commands to a full-size car on a real road. On real roads this code only watches recordings.
