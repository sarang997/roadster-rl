# Roadster ramp laboratory — research and fidelity ledger

Research date: 11 November 2026. This is an independent reconstruction, not Tesla CAD or a validated vehicle digital twin.

## What was demonstrated

Tesla's official **The Ramp** video is the reference maneuver: an approach onto a curved ramp, an inverted section, departure from the lip, airborne attitude recovery, and touchdown. The October 15 reveal is also recorded in Tesla's Q3 update. The vehicle is a demonstrator; an unveiling does not establish production availability.

Primary references:

- [Tesla — The Ramp, official video](https://www.youtube.com/watch?v=7p5LxFdc-Qg)
- [Tesla — current Roadster product page](https://www.tesla.com/roadster) (the live rendered UK page was inspected as well)
- [Tesla Q3 2026 update](https://assets-ir.tesla.com/tesla-contents/IR/TSLA-Q3-2026-Update.pdf), highlights and Roadster photographs

The current product page distinguishes a Performance vehicle, Thrust augmentation and Rocket augmentation. Rocket is the airborne configuration and is described as single-seat. Tesla describes a fan and sealing system that can maintain stationary inverted adhesion, and perimeter cold-gas thrust for translation and rotation. Its imagery shows a white angular body, gold/copper-tinted glass, concealed front lamps, a full-width rear lamp and active aero. These visible design features informed the original procedural model. The previously announced 2017 vehicle's curved body and range/battery targets were **not** silently carried into this reconstruction.

Supporting reporting, useful for context but not a substitute for engineering specifications:

- [Euronews, October 16](https://www.euronews.com/2026/10/16/well-it-worked-elon-musk-unveils-new-tesla-roadster-that-can-fly): event and maneuver description.
- [Space.com, October 16](https://www.space.com/technology/spacex-thrusters-just-made-a-tesla-roadster-fly-and-elon-musks-car-is-still-out-there-in-space): reports ten thrusters, 600 litres of vessel capacity and approximately 250 kg of compressed air, attributed to the reveal. This implementation uses 250 kg as a **provisional** starting point; it does not claim independently verified tank data.

The ramp and the separate vehicle-lineup jump are different demonstrations. This release implements the ramp task and preparatory drive/landing/recovery lessons. It does not implement the vehicle-lineup jump or claim to reproduce every stunt from the reveal.

## Evidence and uncertainty

| Quantity or mechanism | Evidence | Implementation |
|---|---|---|
| Inverted adhesion and cold-gas flight control | Tesla descriptions and demonstration | Surface-dependent fan, finite propellant, body forces and torques |
| Exterior design language | Current Tesla imagery, visually inspected | Original parametric mesh, not a scanned or licensed manufacturer model |
| Initial gas mass | Reveal reporting, not engineering measurement | 250 kg provisional, adjustable |
| Dry mass, inertia and centre of gravity | Not established by examined primary material | 1,750 kg dry mass; inertia diagonal = mass × [0.23, 0.95, 0.87] m²; CG 0.52 m |
| Length × width × height | Not established | 4.65 × 2.02 × 1.12 m, estimated |
| Wheelbase / track / tire radius | Not established | 2.78 / 1.72 / 0.35 m, estimated |
| Ramp geometry | Visual shape established; no surveyed dimensions | 10 m radius, 180° arc, 8 m width, tangent begins at X=28 m |
| Maximum fan force | No force curve obtained | 42 kN, estimated |
| Lift / rear boost | No nozzle flow, pressure or thrust map obtained | 52 / 24 kN, estimated |
| Attitude control | Perimeter thrusters described; no nozzle map | Abstract ±9.5 kN·m roll/yaw/pitch wrench allocator |
| Gas efficiency | No validated pressure/temperature/nozzle data | 500 m/s equivalent exhaust velocity; 1.2 m torque moment arm |
| Tires and suspension | No measured force/slip or damper curves | μ=1.35 friction circle, four 240 kN/m springs, 13 kN·s/m damping |
| Drive power / drive force | Not calibrated to acceleration footage | 800 kW / 22 kN, capped by traction and power |
| Drag | No wind-tunnel data | CdA=0.68 m², air density 1.225 kg/m³ |

The numerical values above are research assumptions. Achieving a similar-looking maneuver after tuning these values is **not** parameter identification. None of the current test results supplies an accuracy percentage against the real car.

## Physics and its limits

One Python engine advances both replay and learning. Coordinates are X forward, Y up, Z right. Orientations are body-to-world XYZW unit quaternions. The dynamics run at 240 Hz, six substeps per 40 Hz policy action. The browser interpolates saved states; it does not run an independent car simulation.

Forces include gravity, power/force-limited wheel drive, wheel braking, lateral slip damping constrained by a combined friction circle, suspension contact, body-axis fan suction, quadratic air drag, cold-gas thrust and attitude torque. Body angular momentum uses the Euler rigid-body equation including the gyroscopic term. Propellant loss changes translational mass; the inertia tensor remains fixed to the dry-body estimate.

The curved contact surface is an analytic finite half-cylinder, with a floor beneath it. Each hub integrates drive, brake and contact reaction torques. A load-limited slip force propels the chassis. Estimated rotational inertia is 1.55 kg·m² per nominal wheel. Unwrapped wheel angles, steering and equivalent spring compression feed both renderers. Suspension uses four compliant contact patches and a rigid chassis. Fan force decays with skirt gap and surface alignment; it cannot provide arbitrary airborne lift. Wheel speed and rigid-body angular velocity are separate. Hull contacts use the rigid-body velocity at each corner. A hard impact marks a crash, and integration continues during a fall. The assisted controller changes actuators only. It never edits position or orientation.

Propellant consumption uses equivalent thrust divided by equivalent exhaust velocity. Attitude torque is charged against the same budget using a provisional moment arm. The model assumes regulated constant thrust until gas exhaustion; it does **not** solve tank pressure decay, adiabatic cooling, flow choking or nozzle interactions. See [NASA's rocket thrust equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/rocket-thrust-equation/) and [specific impulse explanation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/specific-impulse/) for the underlying force/mass-flow relation.

Other omissions: measured tire slip curves, measured wheel inertia, multi-link suspension kinematics, structural flexibility, active aero deployment dynamics, battery state and heat, fan power/flow maps, crosswinds, thrust delays, actuator bandwidth and an identified ten-nozzle allocation matrix. Rendered support beams, lights and distant terrain are scenery. The ramp has an estimated 14 cm deck with edge and underside contact. High-speed tunnelling outside the intended operating envelope is not ruled out by the present tests.

The exterior is a procedural visual approximation. It has modeled wheel arches, wheels/spokes, a faceted body and greenhouse, lamps, sills, a rear wing/diffuser and illustrative jets. The decorative exhaust meshes are **not** a verified nozzle diagram. A GLB export preserves the visual model, not the physics.

## Training and episode endings

The default lesson starts parked. The target is a rectangle centred 24 m before the ramp, with ±4 m longitudinal and ±3 m lateral tolerance. Approach progress comes from actual wheel contact. The upper release requires the car to reach within five degrees of the configured lip and lose support. A failed climb can still fall, bounce and roll. A departure lasting 0.15 continuous seconds enters flight handling even if it missed the lip. Brief gaps in wheel contact do not accumulate.

The first floor contact fixes the touchdown location. Success requires a release, a forward glide at 2–14 m/s toward the pad, low sideslip, an upright car facing the direction of travel, and a peak contact speed at or below 4.5 m/s over the first quarter second. Both axles can load in sequence. The policy keeps control for at least 2.5 seconds after touchdown. Success also requires 5 m of steady forward travel, at most 2 m of lateral drift, a final heading error within 12 degrees, 0.5 seconds of steady wheel support at the end and no crash. A bounce can extend the rollout. Playback adds two seconds of passive physics.

Ground departures and stalls can end attempts before release. The ground progress timeout is five seconds. The configured course time limit applies on the floor or when nearly stationary on the ramp. The final flight limit is 60 simulated seconds. Episode CSV rows record end reason, entry speed, maximum angle, release, floor contact and impact.

## RL task contract

Schema `roadster-v4-obs42-act9` changes the observations and touchdown rules. Start fresh when moving from earlier versions. The control mode is saved with each checkpoint.

**Assisted PPO** learns normalized targets. On the ground these specify speed, lateral position, speed response and fan power. Feedback controls track the targets and compensate for slope. The fan command is filtered and gas actuation is locked during approach and climb. In flight, the policy sets descent and flare parameters, attitude adjustments, feedback gains and boost. The feedback controller supplies the upright goal, righting direction, damping and vertical speed tracking. After contact it tracks steering, braking and fan commands. This is a hybrid controller. Its results include the engineered controller's contribution.

**Direct PPO** outputs the physical actuator commands below. All nine remain available on the ground. The scripted reference uses fixed targets. The CEM example is a separate learned feedback policy.

| Action index | Control | Range |
|---|---|---|
| 0 | Wheel drive | 0…1 |
| 1 | Front steering | −1…1 |
| 2 | Brake | 0…1 |
| 3 | Fan | 0…1 |
| 4 | Body-up thrust | 0…1 |
| 5, 6, 7 | Body roll, yaw, pitch torque | −1…1 |
| 8 | Forward boost | 0…1 |

42 float32 observations, clipped to ±10: position (3), velocity (3), rotation matrix (9, row-major), angular velocity (3), gas fraction / maximum ramp angle / release flag / time fraction (4), target displacement (3), wheel loads (4), surface distance (1), surface normal (3), drive/steer/fan (3), five phase flags (5), lesson identifier (1). Scaling is explicit in `roadster_sim/env.py`.

Full-ramp rewards combine newly covered distance, centring, adhesion margin, a release bonus, changes in flight quality, touchdown quality and steady rollout. The flight terms include attitude, spin, sink rate, lateral velocity and pad displacement. Speed and drift penalties are bounded. High ground thrust consumes gas and incurs a reward cost.

The landing lesson starts upright beyond the lip. Recovery starts rolled toward inversion while facing the pad. The full sequence always begins at rest. Optional randomization varies dry mass, fan and lift force by ±8% and tire friction by ±10%.

PPO uses 128 × 128 MLPs, 512-step batches of experience, minibatches of 128, five epochs, gamma 0.998, GAE lambda 0.98 and learning rate 0.00015. Saves occur every 2,048 steps and on graceful stop. Every 8,192 steps per worker and at completion, deterministic evaluation checks the nominal setup and two fixed randomized setups. Best checkpoint selection prioritizes nominal success, then the panel success rate, then mean return. The latest checkpoint remains available for resume. The training success rate covers up to 50 recent exploratory episodes.

## Run and train

Run `npm --prefix web run build` and `uv run python -m roadster_sim.server` from the repository root after setup. Open http://127.0.0.1:8000. See the project README for training instructions.
