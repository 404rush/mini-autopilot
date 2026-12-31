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
python -m sim.drive --show --scene night-rain   # or traffic, rain, night, fog, tunnel, worn-paint, no-paint, junctions
python -m pilot.shadow --out shadow.mp4         # one real minute of driving, downloads 50 MB
```

On a machine without a screen, `--video drive.mp4` in place of `--show` saves what it saw.

## What happens to one frame

![A camera picture, the mask, and the decision](docs/pipeline.jpg)

| Step | File | What it does |
| --- | --- | --- |
| 1 | `pilot/segment.py` | A neural network puts every pixel in one of five classes: road, lane paint, undrivable, movable, own car |
| 2 | `pilot/ground.py` | Every pixel below the horizon is one spot on the ground. Pixels become metres |
| 3 | `pilot/lanes.py` | Fits a lane through the paint and carries it from frame to frame, so a gap or a wiper doesn't break it. Also notices where the road starts to climb or fall, because the lane then seems to change its width |
| 4 | `pilot/lead.py` | The lowest pixels of a car, a scooter or a person touch the ground, which gives their distance |
| 5 | `pilot/control.py` | Aims one and a half seconds ahead, keeps a time gap, caps how hard it may turn, and brakes hard only when the car ahead seems to be closing in fast |

`pilot/driver.py` calls these in order, and that is also a good order to read them in. The rest of `pilot/` is tools: calibration, drawing, and running on recorded video.

## How well it works

### Seeing

977 comma10k photos that were kept out of training. The score is IoU: the pixels it got right, divided by those it got right, wrongly claimed or missed.

| Network | Photos | Lane paint | Vehicles, people, animals | Road | Mean of all 5 classes |
| --- | --- | --- | --- | --- | --- |
| small | all | 0.54 | 0.76 | 0.88 | 0.82 |
| small | dark only (181) | 0.57 | 0.65 | 0.86 | 0.80 |
| large | all | 0.63 | 0.86 | 0.93 | 0.88 |
| large | dark only (181) | 0.66 | 0.79 | 0.92 | 0.87 |

`weights/road-seg-s.onnx` is the small network and the default. It takes about 23 ms per picture on two CPU cores. `weights/road-seg-b3.onnx` is the large one, trained on a Colab GPU. It is better at everything, but takes about 120 ms, so it needs a GPU to run live. Every command takes it with `--model weights/road-seg-b3.onnx`. The best checkpoint of the small network was picked on 200 of these photos, that of the large one on all of them.

```bash
python -m train.get_comma10k --out data/comma10k   # 420 MB after shrinking
python -m train.evaluate --data data/comma10k
```

### Driving in the simulator

Three new roads, each driven for a minute in ten conditions. None of them were used while writing the code. The simulator has three flaws, as large as on the real drive below: the camera nods with the car, hills tip the picture, and the network's reading of the car ahead wanders (`sim/flaws.py`). The simulated ground itself stays flat. The table is for the small network. A lane only counts as kept if no part of the car ever crossed a line.

| Scene | What is hard about it | Lane kept | Usual distance from the middle | Worst | Braked harder than 3 m/s² |
| --- | --- | --- | --- | --- | --- |
| `day` | clear, fresh paint | 3 of 3 | 13 cm | 36 cm | 0.0% of the time |
| `traffic` | the car in front brakes to a stop and sets off again | 3 of 3 | 13 cm | 31 cm | 2.6% of the time |
| `rain` | heavy rain, wet road, drops on the glass | 3 of 3 | 13 cm | 36 cm | 0.0% of the time |
| `night` | headlights only | 3 of 3 | 13 cm | 35 cm | 0.0% of the time |
| `night-rain` | both at once | 3 of 3 | 13 cm | 35 cm | 0.0% of the time |
| `fog` | about 60 m of visibility | 3 of 3 | 13 cm | 35 cm | 0.0% of the time |
| `tunnel` | sudden dark, then glare | 3 of 3 | 13 cm | 37 cm | 0.1% of the time |
| `worn-paint` | lane lines mostly rubbed away | 3 of 3 | 13 cm | 37 cm | 0.0% of the time |
| `no-paint` | a single lane with no markings at all | 3 of 3 | 10 cm | 30 cm | 0.0% of the time |
| `junctions` | side roads, where all lines stop for about 20 m | 3 of 3 | 12 cm | 29 cm | 0.0% of the time |

Worn paint is the hardest, so it got ten more roads: lane kept on 8 of 10, 132 cm from the middle at worst. It asked for help 3% of the time. On those roads small things decide: with newer versions of OpenCV and ONNX Runtime, the two it failed went well.

Stopping in time is harder. This is how often it stopped without touching the other vehicle, out of six straight roads by day. The first number is the small network, the second the large one:

| | 50 km/h | 60 km/h | 70 km/h | 80 km/h | 90 km/h |
| --- | --- | --- | --- | --- | --- |
| Parked car | 6 / 6 | 6 / 6 | 6 / 6 | 3 / 5 | 2 / 4 |
| Parked autorickshaw | 6 / 6 | 6 / 6 | 6 / 6 | 3 / 5 | 1 / 4 |
| Car ahead brakes as hard as it can | 6 / 6 | 6 / 6 | 5 / 6 | 0 / 4 | 0 / 0 |

The table covers vehicles that are visible from far away. Somebody who steps into the road close to the car is not in it, and is harder.

```bash
python -m sim.drive --all --seeds 3 --first-seed 1100   # about 40 minutes on two cores
python -m sim.stopping --first-seed 1100
```

The network was trained on pictures from this same simulator (other roads) as well as on real photos. So this shows that the driving code works. It does not show that it would work on a real road.

### Real roads

**Five drives it had never seen**, one minute each, by day, at dusk and at night. The camera sits differently in each car, and the pilot has to work out its tilt from the lane lines. It was off by 0.15° up or down and 0.25° sideways on average, and by 0.24° and 0.54° at worst. It found lane lines in 93 to 100% of the pictures.

```bash
python -m pilot.tilt_test   # downloads 190 MB
```

**One drive with radar and steering on record** (`python -m pilot.shadow`). This one was also used to find bugs, so it is not a blind test.

| | Small network | Large network | Human |
| --- | --- | --- | --- |
| Distance to the car ahead, 20 to 30 m | 6% off | 6% off | |
| 30 to 40 m | 5% off | 4% off | |
| 40 to 60 m | 9% off | 9% off | |
| 60 to 100 m | 11% off | 10% off | |
| Braking harder than 2 m/s² | 8% of the pictures | 10% | 1% |
| Hardest braking | 3.0 m/s² | 5.0 m/s² | 2.2 m/s² |
| Steering wheel, compared with the human's | 1.4° away | 1.4° away | |

Distances are checked against the car's radar. Nothing closer than 23 m came up in that minute. The hill correction matters most here: without it, distances were about 15% off with either network.

The steering is still further from the human's than doing nothing would be (0.8°). The road is nearly straight and the human barely touched the wheel, but drifted up to 40 cm off centre at one point, and the pilot wanted back.

## What it can't do

- Traffic lights, signs and right of way mean nothing to it. At a junction it only holds its course. It doesn't change lanes or go around anything.
- It misses about half the people on foot. The held-out photos show ten people walking. The small network painted at least half of 4 of them, the large one 5. With scooters and bicycles it was 6 and 9 of 11.
- It notices hills only when it sees both lane lines or both edges of the road. Without those it takes the road to be flat, and distances go wrong.
- Where a lane really gets wider or narrower, for example at an exit, it thinks there is a hill. Distances are then wrong for a few seconds, sometimes by more than half.
- In a curve where the paint is gone for several seconds, it guesses and drifts. That is what happened on the two worn-paint roads it failed. On one of them it asked for help only after it had crossed the line.
- Reflections in the windscreen sometimes turn into cars that aren't there.
- It has barely been tested on Indian roads. On six photos of Indian highways, most of them from one drive and judged by eye, both networks found the lane lines every time. The small one found only parts of two parked buses and a motorbike without its rider. The large one got both right.

[ROADMAP.md](ROADMAP.md) has the order in which these get tackled. [CHANGELOG.md](CHANGELOG.md) has what changed so far, with the results before and after.

## Train the network

The small network comes from an hour on two CPU cores. Its `.onnx` file is for driving, the `.pt` file is the same network for further training. The large one comes from `notebooks/train_on_colab.ipynb`, 20 epochs on a free GPU.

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

The code is MIT licensed © Arush Giri. The network was trained on [comma10k](https://github.com/commaai/comma10k), photos from the cars of comma.ai users, and the drive with radar is from [comma2k19](https://github.com/commaai/comma2k19). Both are published by comma.ai under the MIT licence. The five unseen drives are from comma.ai's [calibration challenge](https://github.com/commaai/calib_challenge), which has no licence, so they are downloaded and not included. The encoder started from the MobileNetV3 weights in [timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0). The caps on sideways acceleration and jerk are the ones in [openpilot](https://github.com/commaai/openpilot). The following distance is the Intelligent Driver Model by Treiber, Hennecke and Helbing (2000).

﹏𓊝﹏
