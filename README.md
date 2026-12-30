# mini-autopilot

One camera picture and the car's speed go in. Steering and pedal come out.

This is a small driver-assist system in Python, written to learn how the real ones work. It finds the lane and everything that moves in a camera picture, turns that into metres, keeps the car in its lane, keeps a gap to whatever is ahead and slows down for bends. When it loses the lane, it asks for a human.

It drives in a simulator that comes with the repository. It can also watch a recorded dashcam video and show what it would have done. Nothing in here talks to a real car, and nothing in here should.

![The pilot on a real recorded drive and in the simulator](docs/demo.gif)

## Run it

Python 3.11 or newer. No GPU needed: two CPU cores get through about 35 pictures a second, and the camera takes 20.

```bash
pip install -r requirements.txt
python -m sim.drive --show                      # watch it drive, q quits
python -m sim.drive --show --scene night-rain   # or traffic, rain, night, fog, tunnel, worn-paint, no-paint
python -m pilot.shadow --out shadow.mp4         # one real minute of driving, downloads 50 MB
```

On a machine without a screen, `--video drive.mp4` in place of `--show` saves what it saw.

## What happens to one frame

![A camera picture, the mask, and the decision](docs/pipeline.jpg)

| Step | File | What it does |
| --- | --- | --- |
| 1 | `pilot/segment.py` | A neural network puts every pixel in one of five classes: road, lane paint, undrivable, movable, own car |
| 2 | `pilot/ground.py` | On a flat road, every pixel below the horizon is one spot on the ground. Pixels become metres |
| 3 | `pilot/lanes.py` | Fits a lane through the paint and carries it from frame to frame, so a gap or a wiper doesn't break it |
| 4 | `pilot/lead.py` | The lowest pixels of a car, a scooter or a person touch the ground, which gives their distance |
| 5 | `pilot/control.py` | Aims about a second ahead, keeps a time gap, and caps how hard it may turn or brake |

`pilot/driver.py` calls these in order, and that is also a good order to read them in. The rest of `pilot/` is tools: calibration, drawing, and running on recorded video.

## How well it works

### Seeing

977 comma10k photos that were kept out of training. The score is IoU: the pixels it got right, divided by those it got right, wrongly claimed or missed.

| Photos | Count | Lane paint | Vehicles, people, animals | Road | Mean of all 5 classes |
| --- | --- | --- | --- | --- | --- |
| All | 977 | 0.54 | 0.76 | 0.88 | 0.82 |
| Bright | 796 | 0.53 | 0.77 | 0.88 | 0.82 |
| Dark | 181 | 0.57 | 0.65 | 0.86 | 0.80 |

Lane paint is the weakest class. In the dark it holds up, and it is vehicles that get lost, partly because they are smaller in those photos. 200 of the photos were also used to choose between training checkpoints. The score on the other 777 is the same.

```bash
python -m train.get_comma10k --out data/comma10k   # 420 MB after shrinking
python -m train.evaluate --data data/comma10k
```

### Driving in the simulator

Three new roads, each driven for a minute in nine conditions. None of them were used while writing the code. A lane only counts as kept if no part of the car ever crossed a line.

| Scene | What is hard about it | Lane kept | Usual distance from the middle | Worst |
| --- | --- | --- | --- | --- |
| `day` | clear, fresh paint | 3 of 3 | 8 cm | 19 cm |
| `traffic` | the car in front brakes to a stop and sets off again | 3 of 3 | 8 cm | 20 cm |
| `rain` | heavy rain, wet road, drops on the glass | 3 of 3 | 8 cm | 21 cm |
| `night` | headlights only | 3 of 3 | 8 cm | 20 cm |
| `night-rain` | both at once | 3 of 3 | 8 cm | 20 cm |
| `fog` | about 60 m of visibility | 3 of 3 | 8 cm | 21 cm |
| `tunnel` | sudden dark, then glare | 3 of 3 | 8 cm | 18 cm |
| `worn-paint` | lane lines mostly rubbed away | 3 of 3 | 10 cm | 32 cm |
| `no-paint` | a single lane with no markings at all | 3 of 3 | 4 cm | 15 cm |

Worn paint is the hardest, so it got ten more roads: lane kept on 10 of 10, 39 cm from the middle at worst.

Stopping in time is harder. This is how often it stopped without touching the other vehicle, on six straight roads by day:

| | 50 km/h | 60 km/h | 70 km/h | 80 km/h | 90 km/h |
| --- | --- | --- | --- | --- | --- |
| Parked car | 6 of 6 | 6 of 6 | 6 of 6 | 6 of 6 | 1 of 6 |
| Parked autorickshaw | 6 of 6 | 6 of 6 | 2 of 6 | 0 of 6 | 0 of 6 |
| Car ahead brakes as hard as it can | 6 of 6 | 5 of 6 | 3 of 6 | 0 of 6 | 0 of 6 |

```bash
python -m sim.drive --all --seeds 3 --first-seed 500   # 20 minutes on two cores
python -m sim.stopping
```

The network was trained on pictures from this same simulator (other roads) as well as on real photos. So this shows that the driving code works. It does not show that it would work on a real road.

### Real roads

**Five drives it had never seen**, one minute each, by day, at dusk and at night. The camera sits differently in each car, and the pilot has to work out its tilt from the lane lines. It was off by 0.15° up or down and 0.25° sideways on average, and by 0.24° and 0.54° at worst. It found lane lines in 94 to 100% of the pictures.

```bash
python -m pilot.tilt_test   # downloads 190 MB
```

**One drive with radar and steering on record** (`python -m pilot.shadow`). This one was also used to find bugs, so it is not a blind test.

| Distance to the car ahead, by radar | Pictures | Typical error of the camera |
| --- | --- | --- |
| 20 to 30 m | 100 | 6% |
| 30 to 40 m | 598 | 13% |
| 40 to 60 m | 297 | 18% |
| 60 to 100 m | 101 | 10% |

It usually reads too short. Nothing closer than 23 m came up in that minute, so shorter distances have only been checked in the simulator.

Its steering was worse than doing nothing. The road is nearly straight and the human barely touched the wheel, staying 0.8° from centre on average. The pilot's wheel was 2.3° away from the human's. More than half of the squared error comes from 8 seconds: two junctions where the lane tracker wobbled, and a stretch in which the human drifted up to 40 cm off centre and the pilot wanted back.

It also brakes more nervously than the human. It asked for more than 2 m/s² in 13% of the pictures, the human in 1%. One row of pixels covers many metres of road far ahead, so the measured distance jumps, and for a moment that can look like a car slamming its brakes. The simulator's pictures are cleaner, so the scores above don't show this.

## What it can't do

- Traffic lights, signs, junctions and right of way mean nothing to it. It doesn't change lanes or go around anything.
- It misses about half the people on foot. In 31 comma10k photos of people walking, with the path drawn straight at them, it found 14 at roughly the right distance. With scooters and motorbikes it was 24 of 28. Most of those photos were part of its training, so on new ones it would do worse.
- It assumes a flat road, so hills and speed breakers throw its distances off.
- Reflections in the windscreen sometimes turn into cars that aren't there.
- It has barely been tested on Indian roads. On six photos of Indian highways, most of them from one drive and judged by eye, it found the lane lines every time. But it only found parts of two parked buses, and it saw a motorbike without its rider.

[ROADMAP.md](ROADMAP.md) has the order in which these get tackled.

## Train the network

The weights in `weights/` come from an hour on two CPU cores. The `.onnx` file is for driving, the `.pt` file is the same network for further training. `notebooks/train_on_colab.ipynb` trains a larger network on a GPU.

Only 0.6% of the pixels in comma10k are lane paint, so the loss counts them more heavily and adds a term for overlap (Dice). Two short runs on 256x192 pictures, the same apart from the loss, show what that does to the IoU of lane paint:

| Training steps | Plain cross entropy | The loss used here |
| --- | --- | --- |
| 444 | 0.00 | 0.41 |
| 888 | 0.38 | 0.43 |

By hand, with settings for a CPU:

```bash
pip install -r requirements-train.txt
python -m train.get_comma10k --out data/comma10k
python -m train.make_sim_data --out data/sim
python -m train.train --data data/comma10k data/sim --out runs/first --epochs 1.7
python -m train.export runs/first/best.pt runs/first/road-seg.onnx
python -m train.evaluate --data data/comma10k --model runs/first/road-seg.onnx
```

## Use another video

```bash
python -m pilot.video drive.mp4 --field-of-view 65 --mount-height 1.3 --speed speeds.txt
```

65 degrees is a guess for the main camera of a phone. Every distance depends on it, and stage 4 in [ROADMAP.md](ROADMAP.md) shows how to measure it. `speeds.txt` has one speed in km/h per line, spread evenly over the video. With it, the pilot also works out how high the camera sits. Without one, `--speed 40` is good enough to see the lane.

## Data and licences

The code is MIT licensed. The network was trained on [comma10k](https://github.com/commaai/comma10k), photos from the cars of comma.ai users, and the drive with radar is from [comma2k19](https://github.com/commaai/comma2k19). Both are published by comma.ai under the MIT licence. The five unseen drives are from comma.ai's [calibration challenge](https://github.com/commaai/calib_challenge), which has no licence, so they are downloaded and not included. The encoder started from the MobileNetV3 weights in [timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0). The caps on sideways acceleration and jerk are the ones in [openpilot](https://github.com/commaai/openpilot). The following distance is the Intelligent Driver Model by Treiber, Hennecke and Helbing (2000).

﹏𓊝﹏
