# A drone as a flying lunar-lander testbed

Can a quadrotor on Earth move like a lunar lander, so that landing software can be tested in the air with real sensors? In this simulation the guidance and hazard-avoidance code commands a virtual lander in lunar gravity, and a drone in Earth gravity, wind and drag follows it.

![One landing in 12 m/s wind](figures/landing.gif)

## Results

64 landings per case on different cratered and rocky terrains:

| drone controller | distance to the lander model, calm | at 12 m/s wind | touchdown miss (95 %) at 12 m/s |
|---|---:|---:|---:|
| position and velocity feedback | 4.8 cm | 28.0 cm | 23.8 cm |
| + lander acceleration | 3.6 cm | 26.6 cm | 13.7 cm |
| **+ disturbance observer** | 3.9 cm | **4.3 cm** | **7.0 cm** |
| lander model flying alone | | | 4.5 cm |

- The drone and the lander model choose the same landing site in 84 to 88 % of the landings. The rest are close calls between two sites.
- A lander needs six times the tilt of a drone for the same acceleration, so the sensors must sit on a gimbal. A gimbal with 0.08 s of lag reduces the attitude error from 4.6 to 0.2 deg.

![Fidelity](figures/fidelity.png)

## How it works

![Concept](figures/concept.png)

![One landing with its hazard map](figures/example.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the ray caster
cd src
python run.py       # all wind speeds and controllers; about 5 min
python figures.py   # needs results/traces.pkl, which run.py writes
python explain.py   # concept.png
python animate.py   # landing.gif; needs ffmpeg
```

| file | purpose |
|---|---|
| `src/testbed.py` | virtual lander, 6-DOF quadrotor, emulation controllers, ZEM/ZEV guidance, lidar hazard map |
| `src/lunar.py`, `src/render.c` | procedural lunar terrain and ray casting |
| `src/run.py` | landings, frequency response, gimbal test |

## Limits

This is a simulation of a testbed, not a flown one. Mass and drag are known to the controller, and vibration, link delay and battery sag are missing.
