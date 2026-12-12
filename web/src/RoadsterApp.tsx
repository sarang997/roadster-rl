import {
  Fragment,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ArrowUpRight,
  Play,
  Pause,
  RotateCcw,
  Download,
  SlidersHorizontal,
  Box,
  FlaskConical,
  BookOpen,
  ChevronRight,
  Activity,
  Maximize2,
  Check,
  Square,
  Camera,
  Wind,
  Orbit,
  AlertCircle,
} from "lucide-react";
import * as T from "three";
import { gasFlow, jetLevels } from "./roadsterVapor";
import RoadsterScene from "./RoadsterScene";
import { buildRoadster } from "./roadsterModel";
import type {
  RoadsterConfig,
  RoadsterFrame,
  RoadsterRollout,
  RoadsterTraining,
} from "./roadsterTypes";
import "./roadster.css";

type SavedPolicy = {
  run_id: string;
  checkpoint: "checkpoint" | "best";
  lesson: string;
  control: string;
  steps: number;
  rate: number | null;
  created: number;
};
const policyKey = (p: SavedPolicy) => p.run_id + "/" + p.checkpoint;
const lessonNames: Record<string, string> = {
  drive: "01 · Drive & stop",
  landing: "02 · Fall & land",
  recovery: "03 · Attitude recovery",
  ramp: "04 · Full ramp sequence",
};
const runningDelay = (training: RoadsterTraining) =>
  training.status === "running"
    ? training.algorithm === "cem"
      ? training.realtime
        ? 50
        : 120
      : 60
    : 800;
const idle: RoadsterTraining = {
  status: "idle",
  steps: 0,
  total_steps: 0,
  episodes: 0,
  history: [],
  model_available: false,
};
async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(
    `/api/roadster/${path}`,
    body === undefined
      ? undefined
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) {
    const e = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(
      typeof e.detail === "string" ? e.detail : JSON.stringify(e.detail),
    );
  }
  return r.json();
}
function download(name: string, content: Blob | string) {
  const u = URL.createObjectURL(
    typeof content === "string"
      ? new Blob([content], { type: "application/json" })
      : content,
  );
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 2000);
}
function Metric({
  label,
  value,
  unit,
}: {
  label: string;
  value: string;
  unit?: string;
}) {
  return (
    <div className="rs-metric">
      <span>{label}</span>
      <strong>
        {value}
        <small>{unit}</small>
      </strong>
    </div>
  );
}
function ActuatorDisplay({ frame }: { frame: RoadsterFrame }) {
  const levels = jetLevels(frame),
    flow = gasFlow(frame, levels);
  const rate = (v: number) => (v > 0 && v < 0.05 ? "<0.1" : v.toFixed(1));
  const header = (name: string, v: number) => (
    <header className={v > 0 ? "active" : ""}>
      <span>{name}</span>
      <strong>{rate(v)} kg/s</strong>
    </header>
  );
  return (
    <div
      className="rs-actuators"
      aria-label="Actuator output and gas consumption"
    >
      {header("Gas flow", flow.total)}
      {["Drive", "Brake", "Lift", "Boost", "Roll", "Yaw", "Pitch"].map(
        (label, i) => {
          const value = [
            frame.action[0],
            frame.action[2],
            levels[0],
            levels[4],
            levels[1],
            levels[2],
            levels[3],
          ][i];
          const percent = Math.round(value * 100),
            signed = i >= 4;
          const tiny = value !== 0 && percent === 0;
          return (
            <Fragment key={label}>
              {i === 2 && header("Lift + boost", flow.linear)}
              {i === 4 && header("Attitude", flow.attitude)}
              <div>
                <span>{label}</span>
                <i className={signed ? "signed" : ""}>
                  <b
                    style={{
                      width: Math.abs(percent) / (signed ? 2 : 1) + "%",
                      left: (signed ? 50 + Math.min(0, percent) / 2 : 0) + "%",
                      background:
                        i === 1 ? "#ffb482" : i === 0 ? "#cceaa2" : "#b6e6fc",
                    }}
                  />
                </i>
                <strong>
                  {signed && value > 0 ? "+" : ""}
                  {tiny ? (value < 0 ? "−<1" : "<1") : percent}%
                </strong>
              </div>
            </Fragment>
          );
        },
      )}
    </div>
  );
}
function CurriculumProgress({ training }: { training: RoadsterTraining }) {
  const c = training.curriculum;
  if (!c) return null;
  const pct = (rate: number | null | undefined) =>
    rate == null ? "—" : Math.round(100 * rate) + "%";
  const final = c.stage === "Full sequence";
  const metrics: [string, number | null | undefined][] = [
    ["Clean entry", c.entry_rate],
    ...Object.entries(c.climbs).map(
      ([angle, rate]): [string, number | null] => [angle + "°", rate],
    ),
    ["Release", c.full_count ? training.release_rate : null],
    ["Success", c.full_count ? training.success_rate : null],
  ];
  return (
    <section className="rs-course">
      <div className="rs-eyebrow">
        CURRICULUM · {c.stages.indexOf(c.stage) + 1} / {c.stages.length}
      </div>
      <h3>
        {c.stage}
        {c.stage === "Recovery" && c.recovery_drill
          ? " · " + c.recovery_drill
          : ""}
      </h3>
      <div className="rs-stages">
        {c.stages.map((name, index) => (
          <span
            key={name}
            title={name}
            className={
              name === c.stage
                ? "active"
                : index < c.stages.indexOf(c.stage)
                  ? "passed"
                  : ""
            }
          />
        ))}
      </div>
      <p>
        {final
          ? "70% full runs · 20% recovery · 10% release practice"
          : pct(c.pass_rate) +
            " passing · " +
            c.attempts +
            " scored attempts. Advance at " +
            pct(c.threshold) +
            " over the latest 30–40 attempts."}
      </p>
      {c.stage === "Recovery" && c.recovery_level != null && (
        <>
          <div className="rs-eyebrow">
            DRILL {c.recovery_level} / 5 · {c.recovery_count} RECENT ATTEMPTS
          </div>
          <div className="rs-course-rates">
            <div>
              Mean lift<strong>{pct(c.recovery_lift)}</strong>
            </div>
            <div>
              Upright contact<strong>{pct(c.recovery_upright)}</strong>
            </div>
            <div>
              Mean impact
              <strong>
                {c.recovery_impact == null
                  ? "—"
                  : c.recovery_impact.toFixed(1) + " m/s"}
              </strong>
            </div>
          </div>
          <p>
            {c.recovery_level === 5
              ? "Pass with a controlled landing in the box and a straight rollout."
              : "Level out before contact and land upright without damage. Impact limit " +
                [4.5, 5, 5.5, 6][c.recovery_level - 1] +
                " m/s."}
          </p>
        </>
      )}
      <div className="rs-eyebrow">FROM REST · {c.full_count} FULL RUNS</div>
      <div className="rs-course-rates">
        {metrics.map(([name, value]) => (
          <div key={name}>
            {name}
            <strong>{pct(value)}</strong>
          </div>
        ))}
      </div>
      {c.road_limit != null && (
        <>
          <div className="rs-course-rates">
            <div>
              Road gas · entries
              <strong>
                {c.road_gas == null ? "—" : c.road_gas.toFixed(1) + " kg"}
              </strong>
            </div>
            <div>
              Rollout gas · wins
              <strong>
                {c.rollout_gas == null ? "—" : c.rollout_gas.toFixed(1) + " kg"}
              </strong>
            </div>
          </div>
          {c.stage === "Efficiency" && (
            <p>
              Clean entry and successful rollout required. Use up to{" "}
              {c.road_limit.toFixed(1)} kg on approach and {c.rollout_limit} kg
              on rollout.
            </p>
          )}
        </>
      )}
      <p>
        Recovery practice · {pct(c.recovery_rate)} completed the full landing
        and rollout
      </p>
    </section>
  );
}
const Spark = memo(function Spark({
  values,
  cem,
}: {
  values: number[];
  cem: boolean;
}) {
  if (values.length < 2)
    return (
      <div className="rs-chart-empty">
        Episode rewards appear during training.
      </div>
    );
  // Compute the rolling average once per history update. Preserve local
  // extremes in each pixel column, including brief successes on long runs.
  const window = cem ? 1 : 20,
    stride = Math.max(1, Math.ceil(values.length / 320));
  let sum = 0,
    lo = Infinity,
    hi = -Infinity;
  const points: { i: number; v: number }[] = [];
  for (let start = 0; start < values.length; start += stride) {
    let low = Infinity,
      high = -Infinity,
      l = start,
      h = start;
    for (let i = start; i < Math.min(start + stride, values.length); i++) {
      sum += values[i] - (i >= window ? values[i - window] : 0);
      const v = sum / Math.min(i + 1, window);
      if (v < low) {
        low = v;
        l = i;
      }
      if (v > high) {
        high = v;
        h = i;
      }
      if (i === 0 || i === values.length - 1) points.push({ i, v });
    }
    lo = Math.min(lo, low);
    hi = Math.max(hi, high);
    points.push({ i: l, v: low });
    if (l !== h) points.push({ i: h, v: high });
  }
  points.sort((a, b) => a.i - b.i);
  return (
    <div>
      <div className="rs-eyebrow">
        {cem
          ? "MEDIAN RETURN · EACH GENERATION"
          : "EPISODE REWARD · 20 EPISODE AVERAGE"}
      </div>
      <svg
        className="rs-spark"
        viewBox="0 0 260 65"
        role="img"
        aria-label="Reward over the entire training run"
      >
        <path
          d={points
            .map(
              ({ v, i }, index) =>
                `${index ? "L" : "M"} ${(i / (values.length - 1)) * 260} ${60 - ((v - lo) / Math.max(hi - lo, 1)) * 55}`,
            )
            .join(" ")}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
        />
      </svg>
      <div className="rs-panel-footer">
        <span>{cem ? "GEN" : "EPISODE"} 1</span>
        <span>
          {lo.toFixed(1)}–{hi.toFixed(1)} reward
        </span>
        <span>
          {cem ? "GEN" : "EPISODE"} {values.length}
        </span>
      </div>
    </div>
  );
});
export default function RoadsterApp() {
  const [config, setConfig] = useState<RoadsterConfig | null>(null),
    [tab, setTab] = useState("training"),
    [lesson, setLesson] = useState("ramp"),
    [controller, setController] = useState("example");
  const [rollout, setRollout] = useState<RoadsterRollout | null>(null),
    [playing, setPlaying] = useState(false),
    [time, setTime] = useState(0),
    [speed, setSpeed] = useState(1),
    [smooth, setSmooth] = useState(true),
    [camera, setCamera] = useState("inspect"),
    [trail, setTrail] = useState(true);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [training, setTraining] = useState(idle),
    [watch, setWatch] = useState(false),
    [steps, setSteps] = useState(300000),
    [seed, setSeed] = useState(42),
    [pending, setPending] = useState(false);
  const [control, setControl] = useState("targets"),
    [autoReplay, setAutoReplay] = useState(false);
  const [loaded, setLoaded] = useState(false),
    [advanced, setAdvanced] = useState(false);
  const [workers, setWorkers] = useState(4);
  const [policies, setPolicies] = useState<SavedPolicy[]>([]),
    [source, setSource] = useState("");
  const selected = policies.find((p) => policyKey(p) === source);
  useEffect(() => {
    if (!advanced) return;
    let active = true;
    api<SavedPolicy[]>("policies")
      .then((rows) => {
        if (active) setPolicies(rows);
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [
    training.run_id,
    training.status,
    training.model_available,
    training.best_step,
    tab,
    advanced,
  ]);
  const chooseSource = (key: string) => {
    setSource(key);
    if (!key && controller === "saved") setController("baseline");
    const policy = policies.find((p) => policyKey(p) === key);
    if (policy) {
      setControl(policy.control);
      setLesson(policy.lesson);
      setController("saved");
      setAutoReplay(false);
      setWatch(false);
      setPlaying(false);
      setRollout(null);
      setTime(0);
    }
  };
  const [algorithm, setAlgorithm] = useState("ppo"),
    [realtime, setRealtime] = useState(true),
    [smoothTick, setSmoothTick] = useState(0);
  const [quality, setQuality] = useState(
    () => localStorage.getItem("roadster-render") ?? "auto",
  );
  const [recording, setRecording] = useState(false),
    [clip, setClip] = useState<Blob | null>(null),
    [connected, setConnected] = useState(false);
  const canvas = useRef<HTMLCanvasElement | null>(null),
    recorder = useRef<MediaRecorder | null>(null),
    chunks = useRef<Blob[]>([]),
    clipUrl = useRef(""),
    liveFrame = useRef<RoadsterFrame | null>(null),
    liveLatest = useRef<RoadsterFrame | null>(null),
    liveBlend = useRef<{
      from: RoadsterFrame;
      to: RoadsterFrame;
      at: number;
    } | null>(null),
    recordPaint = useRef(0);
  const requestId = useRef(0),
    lastSample = useRef(0);
  const onCanvas = useCallback((c: HTMLCanvasElement | null) => {
    canvas.current = c;
    if (!c && recorder.current?.state === "recording") recorder.current.stop();
  }, []);
  const polling = useRef({ watch, playing, autoReplay, remaining: 0 });
  polling.current = {
    watch,
    playing,
    autoReplay,
    remaining: ((rollout?.frames.at(-1)?.time ?? 0) - time) / speed,
  };
  const [padDistance, setPadDistance] = useState(24);
  const load = useCallback(() => {
    api<{ config: RoadsterConfig; pad_distance: number }>("config")
      .then((r) => {
        setPadDistance(r.pad_distance);
        setConfig(r.config);
        setConnected(true);
        setError("");
      })
      .catch((e) => {
        setError(e.message);
        setConnected(false);
      });
  }, []);
  useEffect(load, [load]);
  useEffect(() => {
    const original = document.title;
    document.title = "Roadster — Reinforcement Lab";
    return () => {
      document.title = original;
    };
  }, []);
  useEffect(() => {
    let active = true;
    let timeout: ReturnType<typeof setTimeout>;
    let previous: RoadsterTraining | undefined,
      lastHistory = 0;
    const poll = async () => {
      let delay = 1200;
      if (document.hidden) {
        timeout = setTimeout(poll, delay);
        return;
      }
      const view = polling.current;
      try {
        const seen = previous?.sample
          ? previous.run_id + "-" + previous.sample_id
          : "";
        const history =
          !previous ||
          previous.algorithm === "cem" ||
          performance.now() - lastHistory > 1800;
        const replay =
          !previous ||
          previous.status !== "running" ||
          (!view.watch && (!view.playing || view.remaining < 1.5));
        const r = await api<RoadsterTraining>(
          "training?seen=" +
            encodeURIComponent(seen) +
            "&history=" +
            history +
            "&replay=" +
            replay,
        );
        if (history) lastHistory = performance.now();
        else if (previous && r.run_id === previous.run_id) {
          r.history = previous.history;
          r.history_episodes =
            previous.history_episodes == null
              ? undefined
              : previous.history_episodes + r.episodes - previous.episodes;
        } else lastHistory = -Infinity;
        if (
          previous &&
          r.run_id === previous.run_id &&
          !r.sample &&
          (!replay || r.sample_id === previous.sample_id)
        ) {
          r.sample = previous.sample;
          r.sample_id = previous.sample_id;
        }
        if (active && !previous) {
          setLoaded(true);
          if (r.settings) {
            setControl(r.settings.control);
            setWorkers(r.settings.workers);
            setLesson(r.settings.lesson);
            setSeed(r.settings.seed);
            setSteps(r.settings.steps);
            setController("ppo");
          }
          if (r.status === "running") setAutoReplay(true);
        }
        if (
          previous &&
          r.run_id === previous.run_id &&
          r.history.length === previous.history.length &&
          r.episodes === previous.episodes
        )
          r.history = previous.history;
        previous = r;
        delay =
          r.status !== "running"
            ? 1500
            : view.watch
              ? runningDelay(r)
              : view.autoReplay && view.playing && view.remaining < 1.2
                ? 260
                : 850;
        if (active) {
          if (r.frame && r.frame.time !== liveLatest.current?.time) {
            liveBlend.current = {
              from:
                liveLatest.current && liveLatest.current.time < r.frame.time
                  ? liveLatest.current
                  : r.frame,
              to: r.frame,
              at: performance.now(),
            };
            liveLatest.current = r.frame;
          }
          setTraining(r);
          setConnected(true);
        }
      } catch {
        if (active) setConnected(false);
      }
      if (active) timeout = setTimeout(poll, delay);
    };
    void poll();
    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, []);
  useEffect(() => {
    if (!watch || !smooth) return;
    let id = 0;
    const tick = () => {
      setSmoothTick(performance.now());
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [watch, smooth]);
  useEffect(() => {
    // A fast worker can finish many attempts during one replay. Let the
    // current attempt reach the end, then pick up the newest complete one.
    if (
      !autoReplay ||
      playing ||
      watch ||
      !training.sample ||
      training.sample_id === lastSample.current
    )
      return;
    lastSample.current = training.sample_id ?? lastSample.current;
    setRollout(training.sample);
    setTime(0);
    setPlaying(true);
    setWatch(false);
  }, [autoReplay, playing, watch, training.sample, training.sample_id]);
  useEffect(() => {
    if (!playing || !rollout || watch) return;
    let id = 0,
      previous: number | undefined;
    const end = rollout.frames.at(-1)?.time ?? 0;
    const tick = (now: number) => {
      const dt =
        previous === undefined
          ? 0
          : Math.max(0, Math.min(0.1, (now - previous) / 1000)) * speed;
      previous = now;
      setTime((t) => Math.min(end, t + dt));
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, rollout, speed, watch]);
  useEffect(() => {
    if (playing && rollout && time >= (rollout.frames.at(-1)?.time ?? 0))
      setPlaying(false);
  }, [playing, rollout, time]);
  const frame = useMemo<RoadsterFrame | null>(() => {
    if (watch && training.frame) {
      const blend = liveBlend.current;
      if (!smooth || !blend) return training.frame;
      const alpha = Math.max(
        0,
        Math.min(1, (performance.now() - blend.at) / 100),
      );
      const a = blend.from,
        b = blend.to,
        p = new T.Vector3(...a.position).lerp(
          new T.Vector3(...b.position),
          alpha,
        ),
        q = new T.Quaternion(...a.quaternion).slerp(
          new T.Quaternion(...b.quaternion),
          alpha,
        );
      const lerp = (key: "wheel_angle" | "suspension" | "steer") =>
        a[key]?.map((v, i) => v + ((b[key]?.[i] ?? v) - v) * alpha);
      return {
        ...b,
        time: a.time + (b.time - a.time) * alpha,
        position: p.toArray(),
        quaternion: q.toArray(),
        speed: a.speed + (b.speed - a.speed) * alpha,
        wheel_angle: lerp("wheel_angle"),
        suspension: lerp("suspension"),
        steer: lerp("steer"),
      };
    }
    if (!rollout)
      return config
        ? {
            time: 0,
            position: [0, config.cg_height, 0],
            quaternion: [0, 0, 0, 1],
            velocity: [0, 0, 0],
            angular_velocity: [0, 0, 0],
            speed: 0,
            gas: config.gas_mass,
            fan: 0,
            thrust: 0,
            loads: [0, 0, 0, 0],
            action: Array(9).fill(0),
            phase: "ready",
            crashed: false,
            impact: 0,
            ramp_angle: 0,
            released: false,
            config,
          }
        : null;
    const frames = rollout.frames;
    if (!frames.length) return null;
    let low = 0,
      high = frames.length - 1;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (frames[mid].time <= time) low = mid;
      else high = mid - 1;
    }
    const a = frames[low],
      b = frames[Math.min(low + 1, frames.length - 1)];
    const alpha =
      smooth && b.time > a.time
        ? Math.max(0, Math.min(1, (time - a.time) / (b.time - a.time)))
        : 0;
    const p = new T.Vector3(...a.position).lerp(
        new T.Vector3(...b.position),
        alpha,
      ),
      q = new T.Quaternion(...a.quaternion).slerp(
        new T.Quaternion(...b.quaternion),
        alpha,
      );
    const lerpWheels = (key: "wheel_angle" | "suspension" | "steer") =>
      a[key]?.map((v, i) => v + ((b[key]?.[i] ?? v) - v) * alpha);
    return {
      ...a,
      wheel_angle: lerpWheels("wheel_angle"),
      suspension: lerpWheels("suspension"),
      steer: lerpWheels("steer"),
      position: p.toArray(),
      quaternion: q.toArray(),
      time,
      speed: a.speed + (b.speed - a.speed) * alpha,
    };
  }, [config, rollout, time, watch, training.frame, smooth, smoothTick]);
  // Match the training metric: peak contact speed over the first 0.25 s
  // after floor touchdown. Use the replay timeline so seeking is accurate.
  const impactSamples = useMemo(() => {
    if (watch || !rollout) return null;
    const frames = rollout.frames;
    const first = frames.find((f) => f.released && f.floor_contact);
    if (!first) return [];
    return frames.filter(
      (f) => f.time >= first.time && f.time <= first.time + 0.25,
    );
  }, [rollout, watch]);
  const touchdownImpact =
    impactSamples?.length && time >= impactSamples[0].time
      ? impactSamples.reduce(
          (peak, f) => (f.time <= time ? Math.max(peak, f.impact) : peak),
          0,
        )
      : null;
  const impactValue = watch ? (training.last_impact ?? null) : touchdownImpact;
  const impactRef = useRef<number | null>(null),
    impactLiveRef = useRef(false);
  impactRef.current = impactValue;
  impactLiveRef.current = watch;
  liveFrame.current = frame;
  const renderConfig =
    watch && training.frame
      ? training.frame.config
      : (rollout?.config ?? config);
  // Randomized mass, tire friction and forces do not alter scene geometry.
  const configJSON = useMemo(
    () =>
      renderConfig
        ? JSON.stringify({
            ...renderConfig,
            dry_mass: 0,
            friction: 0,
            fan_force: 0,
            lift_force: 0,
          })
        : "null",
    [renderConfig],
  );
  const sceneConfig = useMemo(() => renderConfig, [configJSON]);
  const run = async (policy?: SavedPolicy, active = false) => {
    if (!config) return;
    const id = ++requestId.current;
    setBusy(true);
    setAutoReplay(false);
    setError("");
    setPlaying(false);
    setWatch(false);
    try {
      const r = await api<RoadsterRollout>(
        "rollout",
        active
          ? {
              config: training.settings?.config,
              lesson: training.settings?.lesson,
              controller: "ppo",
              seed: training.settings?.seed,
              run_id: training.run_id,
            }
          : {
              config,
              lesson,
              controller: policy ? "ppo" : controller,
              seed,
              run_id: policy?.run_id,
              checkpoint: policy?.checkpoint,
            },
      );
      if (id === requestId.current) {
        setRollout(r);
        setTime(0);
        setPlaying(true);
        if (camera === "inspect") setCamera("follow");
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const changeConfig = (key: string, value: number | boolean) => {
    setAutoReplay(false);
    setConfig((c) => (c ? { ...c, [key]: value } : c));
    setRollout(null);
    setPlaying(false);
    setTime(0);
    setWatch(false);
  };
  const activePolicy = training.model_available ? training.settings : undefined;
  const [resumeBudget, setResumeBudget] = useState<number | null>(null);
  const resumeSteps = resumeBudget ?? activePolicy?.steps ?? 1000000;
  const remainingSteps = Math.max(0, training.total_steps - training.steps);
  const [resumeGas, setResumeGas] = useState<number | null>(null);
  const rampResume =
    activePolicy?.lesson === "ramp" && activePolicy.control === "direct";
  const gasBudget =
    resumeGas ??
    (activePolicy?.config.gas_mass === 250
      ? 325
      : activePolicy?.config.gas_mass);
  const train = async (custom = false) => {
    if (!config || pending || !loaded) return;
    const saved = custom ? undefined : activePolicy;
    const search = custom && algorithm === "cem";
    const resumeConfig =
      saved && rampResume && gasBudget != null
        ? { ...saved.config, gas_mass: gasBudget }
        : saved?.config;
    const request = saved
      ? {
          ...saved,
          steps: resumeSteps,
          config: resumeConfig,
          resume: true,
          run_id: training.run_id,
          checkpoint: "checkpoint",
        }
      : search
        ? { algorithm, lesson: "ramp", seed, generations: 12, realtime }
        : custom
          ? {
              config,
              lesson,
              seed,
              steps,
              workers,
              resume: !!selected,
              control,
              run_id: selected?.run_id,
              checkpoint: selected?.checkpoint,
            }
          : {
              config,
              lesson: "ramp",
              seed,
              steps: 300000,
              workers: 4,
              control: "targets",
            };
    setPending(true);
    setError("");
    try {
      const result = await api<RoadsterTraining>("train", request);
      setTraining(result);
      setSource("");
      setAdvanced(false);
      setController(search ? "search" : "ppo");
      setLesson(request.lesson);
      setAlgorithm(search ? "cem" : "ppo");
      setResumeBudget(null);
      setResumeGas(null);
      if (saved) {
        setConfig(resumeConfig ?? saved.config);
        setControl(saved.control);
        setWorkers(saved.workers);
        setSeed(saved.seed);
      }
      lastSample.current = 0;
      setTab("training");
      setWatch(search && realtime);
      setAutoReplay(!search || !realtime);
      setRollout(null);
      setTime(0);
      setPlaying(false);
      if (camera === "inspect") setCamera("follow");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(false);
    }
  };
  const exportModel = async () => {
    if (!config) return;
    try {
      const model = buildRoadster(config);
      const { GLTFExporter } =
        await import("three/examples/jsm/exporters/GLTFExporter.js");
      const data = await new GLTFExporter().parseAsync(model, { binary: true });
      download(
        "roadster-reconstruction.glb",
        new Blob([data as ArrayBuffer], { type: "model/gltf-binary" }),
      );
      model.traverse((o) => {
        if (o instanceof T.Mesh) {
          o.geometry.dispose();
          for (const m of Array.isArray(o.material) ? o.material : [o.material])
            m.dispose();
        }
      });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const stop = async () => {
    setPending(true);
    try {
      setTraining(await api("stop", {}));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(false);
    }
  };
  const record = () => {
    if (recording) {
      recorder.current?.stop();
      return;
    }
    if (!canvas.current) return;
    try {
      if (typeof MediaRecorder === "undefined")
        throw new Error("Video recording is unavailable in this browser.");
      const source = canvas.current,
        output = document.createElement("canvas"),
        ctx = output.getContext("2d");
      if (!ctx) throw new Error("Could not prepare the video canvas.");
      output.width = source.width;
      output.height = source.height;
      let painted = -Infinity;
      const paint = () => {
        const now = performance.now();
        if (now - painted < 31) {
          recordPaint.current = requestAnimationFrame(paint);
          return;
        }
        painted = now;
        ctx.drawImage(source, 0, 0, output.width, output.height);
        const f = liveFrame.current,
          w = output.width,
          k = w / 1000;
        ctx.fillStyle = "rgba(12,19,24,.86)";
        ctx.fillRect(0, 0, w, 48 * k);
        ctx.fillStyle = "#d9f5a7";
        ctx.font = "600 " + 12 * k + "px sans-serif";
        ctx.fillText(
          "ROADSTER LAB   /   " + (f?.phase.toUpperCase() ?? "TRAINING"),
          20 * k,
          19 * k,
        );
        ctx.fillStyle = "white";
        ctx.font = "500 " + 19 * k + "px sans-serif";
        ctx.fillText(
          ((f?.speed ?? 0) * 3.6).toFixed(1) + " km/h",
          20 * k,
          41 * k,
        );
        ctx.fillText(
          (impactLiveRef.current ? "LAST IMPACT  " : "TOUCHDOWN IMPACT  ") +
            (impactRef.current == null
              ? "—"
              : impactRef.current.toFixed(2) + " m/s"),
          250 * k,
          41 * k,
        );
        if (f?.rollout_distance != null)
          ctx.fillText(
            "ROLL  " +
              f.rollout_distance.toFixed(1) +
              " m    DRIFT  " +
              f.max_drift?.toFixed(1) +
              " m",
            610 * k,
            41 * k,
          );
        else if (f?.released && f.glide_metres != null)
          ctx.fillText(
            "LOW GLIDE  " + f.glide_metres.toFixed(1) + " m",
            610 * k,
            41 * k,
          );
        recordPaint.current = requestAnimationFrame(paint);
      };
      paint();
      const stream = output.captureStream(30);
      const mime = ["video/webm;codecs=vp9", "video/webm", "video/mp4"].find(
        (t) => MediaRecorder.isTypeSupported(t),
      );
      const rec = new MediaRecorder(
        stream,
        mime ? { mimeType: mime } : undefined,
      );
      chunks.current = [];
      rec.ondataavailable = (e) => {
        if (e.data.size) chunks.current.push(e.data);
      };
      rec.onstop = () => {
        cancelAnimationFrame(recordPaint.current);
        setClip(new Blob(chunks.current, { type: rec.mimeType }));
        setRecording(false);
        stream.getTracks().forEach((t) => t.stop());
      };
      rec.start();
      recorder.current = rec;
      setRecording(true);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  useEffect(
    () => () => {
      recorder.current?.state === "recording" && recorder.current.stop();
      if (clipUrl.current) URL.revokeObjectURL(clipUrl.current);
    },
    [],
  );
  const duration = rollout?.frames.at(-1)?.time ?? 0,
    running = training.status === "running";
  const lifetime = training.lifetime_steps ?? training.steps;
  const targetSteps =
    lifetime + Math.max(0, training.total_steps - training.steps);
  const field = (
    key: string,
    label: string,
    unit: string,
    min: number,
    max: number,
    step = 1,
  ) => (
    <label className="rs-field" key={key}>
      <span>
        {label}
        <small>{unit}</small>
      </span>
      <input
        type="number"
        value={Number(config?.[key] ?? 0)}
        min={min}
        max={max}
        step={step}
        disabled={busy}
        onChange={(e) => {
          const n = e.target.valueAsNumber;
          if (Number.isFinite(n))
            changeConfig(key, Math.max(min, Math.min(max, n)));
        }}
      />
    </label>
  );
  return (
    <div className="rs-app">
      <header className="rs-header">
        <a className="rs-brand" href="/">
          <span className="rs-logo">
            R<span>↗</span>
          </span>
          <div>
            ROADSTER<span>REINFORCEMENT LAB</span>
          </div>
        </a>
        <div className="rs-breadcrumb">
          EXPERIMENTS <ChevronRight size={12} />
          <strong>THE RAMP</strong>
          <span className="rs-version">02</span>
        </div>
        <span className={`rs-connection ${connected ? "online" : ""}`}>
          <i />
          {connected ? "ENGINE ONLINE" : "ENGINE OFFLINE"}
        </span>
      </header>
      <div className="rs-titlebar">
        <div>
          <div className="rs-eyebrow">
            VEHICLE DYNAMICS / OCTOBER 2026 RECONSTRUCTION
          </div>
          <h1>Roadster ramp experiment</h1>
        </div>
        <a
          href="https://www.youtube.com/watch?v=7p5LxFdc-Qg"
          target="_blank"
          rel="noreferrer"
        >
          The original demonstration <ArrowUpRight size={16} />
        </a>
      </div>
      <main className="rs-workspace">
        <section className="rs-stage">
          <div className="rs-view-toolbar">
            <span>
              <span className="rs-status-dot" /> TEST PAD 01{" "}
              <small>MCGREGOR · RECONSTRUCTION</small>
            </span>
            <div>
              {["inspect", "overview", "follow"].map((c) => (
                <button
                  className={camera === c ? "active" : ""}
                  onClick={() => setCamera(c)}
                  key={c}
                >
                  {c === "inspect" ? (
                    <Box size={13} />
                  ) : c === "overview" ? (
                    <Orbit size={13} />
                  ) : (
                    <Camera size={13} />
                  )}{" "}
                  {c === "inspect"
                    ? "Vehicle"
                    : c === "overview"
                      ? "Arena"
                      : "Follow"}
                </button>
              ))}
              <button
                aria-label="Toggle trajectory"
                title="Toggle trajectory"
                className={trail ? "active" : ""}
                onClick={() => setTrail(!trail)}
              >
                <Activity size={14} />
              </button>
              <button
                aria-label="Fullscreen viewport"
                onClick={() => {
                  void document
                    .querySelector(".rs-stage")
                    ?.requestFullscreen()
                    .catch((e) => setError(e.message));
                }}
              >
                <Maximize2 size={14} />
              </button>
            </div>
          </div>
          <div className="rs-viewport">
            {sceneConfig && (
              <RoadsterScene
                quality={quality}
                training={running}
                recording={recording}
                padDistance={
                  frame?.pad_distance ?? (watch || rollout ? 20 : padDistance)
                }
                config={sceneConfig}
                frame={frame}
                camera={camera}
                trail={trail}
                onCanvas={onCanvas}
              />
            )}
            {!config && (
              <div className="rs-loading">
                {error
                  ? "Engine unavailable"
                  : "Connecting to the physics engine…"}
                <button onClick={load}>Reconnect</button>
              </div>
            )}
            <div className="rs-scene-label">
              <span>TESLA ROADSTER</span>
              <h2>Rocket configuration</h2>
              <p>
                {frame?.rollout_distance != null
                  ? "Scored roll " +
                    frame.rollout_distance.toFixed(1) +
                    " m · Drift " +
                    frame.max_drift?.toFixed(1) +
                    " m · Heading error " +
                    frame.heading_error_deg?.toFixed(0) +
                    "°"
                  : frame?.released && frame.glide_metres != null
                    ? "Low glide " + frame.glide_metres.toFixed(1) + " m"
                    : "Original procedural model · estimated dimensions"}
              </p>
            </div>
            <div className="rs-phase">
              <i className={playing ? "pulse" : ""} />
              {watch
                ? "LIVE TRAINING"
                : (frame?.phase.toUpperCase() ?? "READY")}
              <span>
                {frame?.drill ??
                  rollout?.drill ??
                  (watch
                    ? training.lesson
                    : rollout?.controller === "ppo-training"
                      ? rollout.control === "targets"
                        ? "PPO · TARGETS"
                        : "PPO · DIRECT"
                      : controller === "baseline"
                        ? "SCRIPTED REFERENCE"
                        : controller === "cem" || controller === "search"
                          ? "LEARNED CEM"
                          : controller === "saved" ||
                              controller === "ppo" ||
                              controller === "best" ||
                              controller === "example"
                            ? (rollout?.control ??
                                (controller === "example"
                                  ? "targets"
                                  : selected?.control)) === "targets"
                              ? "PPO · TARGETS"
                              : "PPO · DIRECT"
                            : "RANDOM ACTIONS")}
              </span>
            </div>
            {frame && frame.time > 0 && <ActuatorDisplay frame={frame} />}
            <div className="rs-axes">
              <span>Y ↑</span>
              <span>X ↗ &nbsp; Z →</span>
              <small>METRES · SI</small>
            </div>
            <div className="rs-telemetry">
              <Metric
                label="SPEED"
                value={((frame?.speed ?? 0) * 3.6).toFixed(1)}
                unit="km/h"
              />
              <Metric
                label="CG HEIGHT"
                value={(frame?.position[1] ?? 0.52).toFixed(2)}
                unit="m"
              />
              <Metric
                label="GAS REMAINING"
                value={(frame?.gas ?? 250).toFixed(1)}
                unit="kg"
              />
              <Metric
                label={watch ? "LAST ATTEMPT IMPACT" : "TOUCHDOWN IMPACT"}
                value={impactValue == null ? "—" : impactValue.toFixed(2)}
                unit="m/s"
              />
            </div>
          </div>
          <div className="rs-player">
            <button
              className="rs-play"
              aria-label={playing ? "Pause replay" : "Play replay"}
              disabled={!rollout || watch}
              onClick={() => {
                if (time >= duration) setTime(0);
                setAutoReplay(false);
                setPlaying(!playing);
              }}
            >
              {playing ? <Pause size={18} /> : <Play size={18} />}
            </button>
            <button
              aria-label="Reset replay"
              disabled={!rollout}
              onClick={() => {
                setAutoReplay(false);
                setWatch(false);
                setTime(0);
                setPlaying(false);
              }}
            >
              <RotateCcw size={16} />
            </button>
            <span className="rs-time">
              {time.toFixed(1)} <small>/ {duration.toFixed(1)} s</small>
            </span>
            <input
              aria-label="Replay position"
              type="range"
              min="0"
              max={duration || 1}
              step="0.025"
              value={time}
              disabled={!rollout || watch}
              onChange={(e) => {
                setAutoReplay(false);
                setTime(Number(e.target.value));
                setPlaying(false);
              }}
            />
            <select
              aria-label="Playback speed"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
            >
              {[0.25, 0.5, 1, 2, 4].map((v) => (
                <option key={v} value={v}>
                  {v}×
                </option>
              ))}
            </select>
            <button
              className={smooth ? "active" : ""}
              aria-pressed={smooth}
              title="Smooth frame interpolation"
              onClick={() => setSmooth(!smooth)}
            >
              Smooth
            </button>
            <button
              title={recording ? "Finish recording" : "Record viewport"}
              className={recording ? "rs-recording" : ""}
              onClick={record}
            >
              {recording ? <Square size={15} /> : <Camera size={16} />}
            </button>
            {clip && (
              <button
                title="Download recording"
                onClick={() =>
                  download(
                    `roadster.${clip.type.includes("mp4") ? "mp4" : "webm"}`,
                    clip,
                  )
                }
              >
                <Download size={16} />
              </button>
            )}
          </div>
          <div className="rs-sequence">
            {["Approach", "Climb", "Inversion", "Release", "Landing"].map(
              (s, i) => (
                <div
                  key={s}
                  className={
                    (
                      i === 0
                        ? (frame?.position[0] ?? 0) > 1
                        : i === 1
                          ? (frame?.ramp_angle ?? 0) > 5
                          : i === 2
                            ? (frame?.ramp_angle ?? 0) > 135
                            : i === 3
                              ? frame?.released
                              : frame?.released &&
                                (frame?.position[1] ?? 10) < 1 &&
                                frame.loads.filter((x) => x > 100).length >= 3
                    )
                      ? "passed"
                      : ""
                  }
                >
                  <span>0{i + 1}</span>
                  {s}
                  <ChevronRight size={12} />
                </div>
              ),
            )}
          </div>
        </section>
        <aside className="rs-inspector">
          <nav>
            {[
              { id: "mission", icon: FlaskConical, label: "Mission" },
              { id: "model", icon: SlidersHorizontal, label: "Physics" },
              { id: "training", icon: Activity, label: "Train" },
              { id: "research", icon: BookOpen, label: "Evidence" },
            ].map(({ id, icon: Icon, label }) => (
              <button
                key={id}
                className={tab === id ? "active" : ""}
                onClick={() => setTab(id)}
              >
                <Icon size={16} />
                {label}
              </button>
            ))}
          </nav>
          <div className="rs-panel">
            {tab === "mission" && (
              <>
                <div className="rs-eyebrow">EXPERIMENT SETUP</div>
                <h2>The inverted ramp</h2>
                <p>
                  Climb under fan adhesion. Release into free flight. Level out
                  low over the road, touch down in the box and roll straight
                  through the arrows.
                </p>
                <label className="rs-select">
                  Replay lesson
                  <select
                    value={lesson}
                    disabled={busy}
                    onChange={(e) => {
                      setAutoReplay(false);
                      setWatch(false);
                      setLesson(e.target.value);
                      if (
                        (controller === "cem" ||
                          controller === "search" ||
                          controller === "example") &&
                        e.target.value !== "ramp"
                      )
                        setController("baseline");
                      setRollout(null);
                      setPlaying(false);
                      setTime(0);
                    }}
                  >
                    {Object.entries(lessonNames).map(([k, v]) => (
                      <option value={k} key={k}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="rs-select">
                  Controller
                  <select
                    value={controller}
                    disabled={busy}
                    onChange={(e) => {
                      setAutoReplay(false);
                      setController(e.target.value);
                      setRollout(null);
                      setTime(0);
                      setPlaying(false);
                      setWatch(false);
                    }}
                  >
                    <option value="example" disabled={lesson !== "ramp"}>
                      Example PPO · assisted
                    </option>
                    <option value="cem" disabled={lesson !== "ramp"}>
                      Learned ramp policy · CEM
                    </option>
                    <option
                      value="search"
                      disabled={!training.search_available || lesson !== "ramp"}
                    >
                      My latest search policy
                    </option>
                    <option value="baseline">Scripted reference</option>
                    <option value="random">Random agent</option>
                    {selected && (
                      <option value="saved">
                        Saved PPO · {selected.run_id} · {selected.checkpoint}
                      </option>
                    )}
                    <option value="ppo" disabled={!training.model_available}>
                      Latest PPO checkpoint
                    </option>
                    <option value="best" disabled={training.best_step == null}>
                      Best evaluated PPO
                    </option>
                  </select>
                </label>
                <label className="rs-field">
                  <span>Experiment seed</span>
                  <input
                    type="number"
                    min="0"
                    max="4294967295"
                    value={seed}
                    onChange={(e) => {
                      const n = e.target.valueAsNumber;
                      if (Number.isFinite(n))
                        setSeed(
                          Math.max(0, Math.min(4294967295, Math.floor(n))),
                        );
                    }}
                  />
                </label>
                <button
                  className="rs-primary"
                  disabled={!config || busy || !connected}
                  onClick={() =>
                    run(controller === "saved" ? selected : undefined)
                  }
                >
                  {busy ? <span className="rs-spinner" /> : <Play size={15} />}{" "}
                  {busy ? "Simulating physics…" : "Run experiment"}
                  <ArrowUpRight size={16} />
                </button>
                <div className="rs-note">
                  {controller === "cem" || controller === "search"
                    ? "A feedback policy trained by cross-entropy search on complete parked-start attempts. Run it again with varied physics in the Physics tab."
                    : controller === "baseline"
                      ? "A hand-coded controller applies real forces. This is a physics reference, not a trained policy."
                      : controller === "saved" ||
                          controller === "ppo" ||
                          controller === "best" ||
                          controller === "example"
                        ? controller === "example"
                          ? "Replay the assisted PPO example trained from rest. Start your own run in Train."
                          : controller === "saved"
                            ? "Replays the policy selected in Train."
                            : controller === "best"
                              ? "Uses the strongest saved evaluation from this run."
                              : "Uses the latest saved Roadster checkpoint."
                        : "Untrained random inputs use the same nine actuators and contact model."}
                </div>
                <div className="rs-rule" />
                <div className="rs-eyebrow">RUN SUMMARY</div>
                {rollout ? (
                  <>
                    <div
                      className={`rs-result ${rollout.success ? "success" : ""}`}
                    >
                      {rollout.success ? (
                        <Check size={16} />
                      ) : (
                        <AlertCircle size={16} />
                      )}{" "}
                      {rollout.reason}
                    </div>
                    <div className="rs-mini-grid">
                      <Metric
                        label="RETURN"
                        value={rollout.reward.toFixed(1)}
                      />
                      <Metric
                        label="PEAK HEIGHT"
                        value={rollout.max_height.toFixed(1)}
                        unit="m"
                      />
                    </div>
                    <button
                      className="rs-secondary"
                      onClick={() =>
                        download(
                          "roadster-trajectory.json",
                          JSON.stringify(rollout),
                        )
                      }
                    >
                      <Download size={14} /> Export trajectory + configuration
                    </button>
                  </>
                ) : (
                  <div className="rs-empty">
                    <Orbit size={24} />
                    <span>Your first run starts here.</span>
                    <p>
                      Every trajectory is generated by the Python physics
                      engine.
                    </p>
                  </div>
                )}
                <div className="rs-panel-footer">
                  <span>240 Hz physics</span>
                  <span>40 Hz control</span>
                  <span>6 DOF</span>
                </div>
              </>
            )}
            {tab === "model" && (
              <>
                <div className="rs-eyebrow">CONFIGURABLE SURROGATE</div>
                <h2>Physics, made explicit.</h2>
                <p>
                  These values are engineering assumptions. They are editable
                  because Tesla has not published the data needed to calibrate
                  them.
                </p>
                <h3>Exterior dimensions · estimated</h3>
                <p>4.65 × 2.02 × 1.12 m · 2.78 m wheelbase</p>
                <button className="rs-secondary" onClick={exportModel}>
                  <Box size={14} /> Export vehicle model · GLB
                </button>
                <h3>Vehicle & contact</h3>
                {field("dry_mass", "Dry mass", "kg", 500, 3500, 25)}
                {field("gas_mass", "Initial gas", "kg", 1, 500, 10)}
                {field("friction", "Tire friction", "μ", 0.3, 2.5, 0.05)}
                <h3>Actuation</h3>
                {field("fan_force", "Maximum fan force", "N", 0, 100000, 1000)}
                {field(
                  "lift_force",
                  "Maximum lift thrust",
                  "N",
                  0,
                  100000,
                  1000,
                )}
                {field(
                  "control_torque",
                  "Attitude torque",
                  "N·m",
                  100,
                  30000,
                  500,
                )}
                <h3>Ramp geometry</h3>
                {field("ramp_radius", "Radius", "m", 6, 20, 0.5)}
                {field("ramp_angle", "Arc", "°", 100, 185, 1)}
                {field("ramp_width", "Width", "m", 5, 15, 0.5)}
                <label className="rs-check">
                  <input
                    type="checkbox"
                    checked={config?.randomize ?? false}
                    onChange={(e) =>
                      changeConfig("randomize", e.target.checked)
                    }
                  />
                  <span>
                    Domain randomization
                    <small>
                      Mass and thrust ±8%; friction ±10% per episode
                    </small>
                  </span>
                </label>
                <button
                  className="rs-secondary"
                  onClick={() =>
                    config &&
                    download(
                      "roadster-config.json",
                      JSON.stringify(config, null, 2),
                    )
                  }
                >
                  <Download size={14} /> Export all parameters
                </button>
              </>
            )}
            {tab === "training" && (
              <>
                <label className="rs-select">
                  Viewport quality
                  <select
                    value={quality}
                    onChange={(e) => {
                      setQuality(e.target.value);
                      localStorage.setItem("roadster-render", e.target.value);
                    }}
                  >
                    <option value="auto">Auto · lighter during training</option>
                    <option value="performance">Performance</option>
                    <option value="full">Full detail</option>
                  </select>
                </label>
                <div className="rs-eyebrow">
                  {running
                    ? "TRAINING IN PROGRESS"
                    : activePolicy
                      ? "CURRENT POLICY"
                      : "ROADSTER TRAINING"}
                </div>
                <h2>
                  {lessonNames[training.lesson ?? "ramp"]?.slice(5) ??
                    "Full ramp sequence"}
                </h2>
                {activePolicy || running ? (
                  <p>
                    {training.curriculum?.stage &&
                      training.curriculum.stage + " · "}
                    {training.algorithm === "cem"
                      ? "Policy search"
                      : (training.control === "direct"
                          ? "Direct"
                          : "Assisted") +
                        " PPO · " +
                        (training.workers ?? 1) +
                        " simulations"}
                  </p>
                ) : (
                  <p>
                    Train one assisted policy through the full ramp curriculum.
                  </p>
                )}
                {!running && activePolicy && (
                  <label className="rs-select">
                    Additional steps
                    <select
                      disabled={pending}
                      value={resumeSteps}
                      onChange={(e) => setResumeBudget(Number(e.target.value))}
                    >
                      {[
                        ...new Set([
                          50000,
                          100000,
                          300000,
                          500000,
                          1000000,
                          2000000,
                          5000000,
                          10000000,
                          activePolicy.steps,
                          ...(remainingSteps > 0
                            ? [Math.max(256, remainingSteps)]
                            : []),
                        ]),
                      ]
                        .sort((a, b) => a - b)
                        .map((n) => (
                          <option key={n} value={n}>
                            {n.toLocaleString()}
                            {remainingSteps > 0 &&
                            n === Math.max(256, remainingSteps)
                              ? " · remaining"
                              : ""}
                          </option>
                        ))}
                    </select>
                  </label>
                )}
                {!running && rampResume && activePolicy && (
                  <label className="rs-select">
                    Gas on resume
                    <select
                      disabled={pending}
                      value={gasBudget}
                      onChange={(e) => setResumeGas(Number(e.target.value))}
                    >
                      {[
                        ...new Set([
                          activePolicy.config.gas_mass,
                          250,
                          300,
                          325,
                          350,
                          400,
                          500,
                        ]),
                      ]
                        .sort((a, b) => a - b)
                        .map((kg) => (
                          <option key={kg} value={kg}>
                            {kg} kg
                            {kg === activePolicy.config.gas_mass
                              ? " · saved"
                              : ""}
                          </option>
                        ))}
                    </select>
                  </label>
                )}
                {rampResume && (
                  <div className="rs-note">
                    Gas use is penalized on the road and during grounded
                    rollout. Climb and flight are unpenalized.
                  </div>
                )}
                <button
                  className="rs-primary"
                  disabled={
                    pending ||
                    busy ||
                    !loaded ||
                    !connected ||
                    !config ||
                    (!running && training.model_available && !activePolicy)
                  }
                  onClick={() => (running ? stop() : train())}
                >
                  {running ? <Square size={14} /> : <Play size={14} />}
                  {pending
                    ? "Updating…"
                    : running
                      ? "Pause & save"
                      : activePolicy
                        ? "Resume training"
                        : "Start training"}
                  <ArrowUpRight size={16} />
                </button>
                {!running && activePolicy && (
                  <div className="rs-note">
                    Saved at {lifetime.toLocaleString()} steps · Target ≈{" "}
                    {(lifetime + resumeSteps).toLocaleString()} steps. Pause
                    &amp; save anytime.
                  </div>
                )}
                {!running && activePolicy && (
                  <button
                    className="rs-secondary"
                    disabled={pending || busy || !connected || !config}
                    onClick={() => {
                      setController("ppo");
                      setLesson(activePolicy.lesson);
                      void run(undefined, true);
                    }}
                  >
                    <Play size={14} /> Replay current policy
                  </button>
                )}
                {!running && (
                  <details
                    className="rs-advanced"
                    open={advanced}
                    onToggle={(e) => setAdvanced(e.currentTarget.open)}
                  >
                    <summary>Advanced · new training or older policy</summary>
                    {advanced && (
                      <>
                        <label className="rs-select">
                          Training method
                          <select
                            value={algorithm}
                            disabled={running}
                            onChange={(e) => setAlgorithm(e.target.value)}
                          >
                            <option value="cem">
                              Full-episode policy search (CEM)
                            </option>
                            <option value="ppo">Neural policy (PPO)</option>
                          </select>
                        </label>
                        <h2>
                          {algorithm === "cem" || lesson === "ramp"
                            ? "Train the full sequence"
                            : lessonNames[lesson].slice(5)}
                        </h2>
                        {algorithm === "cem" ? (
                          <>
                            <label className="rs-check">
                              <input
                                type="checkbox"
                                checked={realtime}
                                disabled={running}
                                onChange={(e) => setRealtime(e.target.checked)}
                              />
                              <span>
                                Show candidate rollouts in real time
                                <small>
                                  Streams a full training attempt with live
                                  speed. Training takes longer.
                                </small>
                              </span>
                            </label>
                            <p>
                              Start from rest on the default ramp. Up to 12
                              generations of 24 feedback policies compete on
                              climb, recovery and landing. The best weights are
                              saved each generation. Replay with “My latest
                              search policy”.
                            </p>
                          </>
                        ) : (
                          <>
                            <label className="rs-select">
                              Starting policy
                              <select
                                disabled={running || pending}
                                value={source}
                                onChange={(e) => chooseSource(e.target.value)}
                              >
                                <option value="">Fresh weights</option>
                                {policies.map((p) => (
                                  <option
                                    key={policyKey(p)}
                                    value={policyKey(p)}
                                  >
                                    {lessonNames[p.lesson]?.slice(5)} ·{" "}
                                    {p.checkpoint === "best"
                                      ? "Best"
                                      : "Latest"}{" "}
                                    · {p.steps.toLocaleString()} · {p.run_id}
                                  </option>
                                ))}
                              </select>
                            </label>
                            {selected && (
                              <div className="rs-note">
                                {new Date(
                                  selected.created * 1000,
                                ).toLocaleString()}{" "}
                                · {selected.control} ·{" "}
                                {selected.rate == null
                                  ? "No evaluation"
                                  : selected.checkpoint === "best"
                                    ? Math.round(selected.rate * 3) +
                                      "/3 evaluation courses"
                                    : Math.round(selected.rate * 100) +
                                      "% last 50"}
                                <p>
                                  Continue in a new run. Change the lesson below
                                  to transfer this policy.
                                </p>
                                <button
                                  className="rs-secondary"
                                  disabled={busy || !config}
                                  onClick={() => {
                                    setController("saved");
                                    void run(selected);
                                  }}
                                >
                                  <Play size={14} /> Replay on selected lesson
                                </button>
                              </div>
                            )}
                            <label className="rs-select">
                              PPO controls
                              <select
                                disabled={running || !!selected}
                                value={control}
                                onChange={(e) => {
                                  setControl(e.target.value);
                                  setSource("");
                                }}
                              >
                                <option value="targets">
                                  Assisted · learn targets
                                </option>
                                <option value="direct">
                                  Direct · all nine actuators
                                </option>
                              </select>
                            </label>
                            <p>
                              {control === "targets"
                                ? "PPO chooses speed, steering, fan power and flight targets. Feedback controls handle the pedals, righting and flare. Thrusters unlock in flight."
                                : "PPO controls every actuator directly, including thrusters on the ground. This is the harder experiment."}
                            </p>
                            {lesson === "ramp" ? (
                              <div className="rs-note">
                                Automatic curriculum · Learn a centered 6–8 m/s
                                approach, climb in stages and practice recovery.
                                Only complete attempts from rest count toward
                                full success.
                              </div>
                            ) : (
                              lesson !== "drive" && (
                                <div className="rs-note">
                                  Aim for a low glide at 6 m/s into the box{" "}
                                  {padDistance} m from the ramp. Roll straight
                                  for at least 5 m with at most 2 m of drift.
                                  Finish within 12° of the road heading.
                                </div>
                              )
                            )}
                            <label className="rs-select">
                              Lesson
                              <select
                                value={lesson}
                                disabled={running}
                                onChange={(e) => {
                                  setAutoReplay(false);
                                  setWatch(false);
                                  setLesson(e.target.value);
                                  if (
                                    (controller === "cem" ||
                                      controller === "search" ||
                                      controller === "example") &&
                                    e.target.value !== "ramp"
                                  )
                                    setController("baseline");
                                  setRollout(null);
                                  setTime(0);
                                  setPlaying(false);
                                }}
                              >
                                {Object.entries(lessonNames).map(([k, v]) => (
                                  <option key={k} value={k}>
                                    {v}
                                  </option>
                                ))}
                              </select>
                            </label>
                            <label className="rs-field">
                              <span>
                                Additional steps
                                <small>
                                  steps · rounded to 512-step PPO batches
                                </small>
                              </span>
                              <input
                                type="number"
                                value={steps}
                                min="512"
                                max="10000000"
                                step="10000"
                                disabled={running}
                                onChange={(e) => {
                                  const n = e.target.valueAsNumber;
                                  if (Number.isFinite(n))
                                    setSteps(
                                      Math.max(
                                        512,
                                        Math.min(10000000, Math.floor(n)),
                                      ),
                                    );
                                }}
                              />
                            </label>
                            <label className="rs-select">
                              Parallel simulations
                              <select
                                value={
                                  running ? (training.workers ?? 1) : workers
                                }
                                disabled={running || pending}
                                onChange={(e) =>
                                  setWorkers(Number(e.target.value))
                                }
                              >
                                <option value={1}>1 · Single simulation</option>
                                <option value={2}>2 simulations</option>
                                <option value={4}>
                                  4 simulations · Recommended
                                </option>
                                <option value={8}>8 simulations</option>
                              </select>
                            </label>
                            <div className="rs-note">
                              The step budget is shared. Watch one car live
                              while all simulations contribute to the graph.
                            </div>
                          </>
                        )}
                        <button
                          className="rs-secondary"
                          disabled={
                            pending ||
                            busy ||
                            !loaded ||
                            !connected ||
                            !config ||
                            (algorithm === "ppo" && !!source && !selected)
                          }
                          onClick={() => train(true)}
                        >
                          {algorithm === "ppo" && selected
                            ? "Continue selected policy"
                            : "Start fresh training"}
                        </button>
                        <div className="rs-note">
                          This becomes your current training. Previous
                          checkpoints stay available here.
                        </div>
                      </>
                    )}
                  </details>
                )}
                <button
                  className="rs-secondary"
                  disabled={!training.frame && !training.sample}
                  onClick={() => {
                    const complete =
                      watch ||
                      !training.frame ||
                      (!autoReplay && !!training.sample);
                    setWatch(!complete);
                    setAutoReplay(complete);
                    setPlaying(false);
                    if (complete) lastSample.current = 0;
                  }}
                >
                  <Activity size={14} />
                  {watch ||
                  !training.frame ||
                  (!autoReplay && !!training.sample)
                    ? "Show complete attempts"
                    : "Watch live worker"}
                </button>
                <div className="rs-training-status">
                  <span>
                    {training.legacy
                      ? "PREVIOUS VERSION"
                      : training.status.toUpperCase()}{" "}
                    {training.algorithm === "cem"
                      ? "· generation " + (training.generation ?? 0)
                      : ""}
                  </span>
                  <strong>
                    {lifetime.toLocaleString()}{" "}
                    <small>
                      {training.algorithm === "cem"
                        ? "physics steps"
                        : "/ " + targetSteps.toLocaleString()}
                    </small>
                  </strong>
                </div>
                <progress
                  max={
                    training.algorithm === "cem"
                      ? training.generations || 1
                      : targetSteps || 1
                  }
                  value={
                    training.algorithm === "cem"
                      ? training.generation || 0
                      : lifetime
                  }
                />
                <div className="rs-mini-grid">
                  <Metric
                    label="EPISODES"
                    value={(
                      training.history_episodes ?? training.episodes
                    ).toLocaleString()}
                  />
                  <Metric
                    label={
                      training.algorithm === "cem"
                        ? "GENERATION SUCCESS"
                        : training.curriculum
                          ? "FULL SUCCESS"
                          : "SUCCESS · LAST 50"
                    }
                    value={
                      training.curriculum?.full_count === 0
                        ? "—"
                        : ((training.success_rate ?? 0) * 100).toFixed(0)
                    }
                    unit={training.curriculum?.full_count === 0 ? "" : "%"}
                  />
                </div>
                <CurriculumProgress training={training} />
                {!training.curriculum &&
                  training.release_rate != null &&
                  training.lesson === "ramp" && (
                    <div className="rs-mini-grid">
                      <Metric
                        label="RELEASE · LAST 50"
                        value={(training.release_rate * 100).toFixed(0)}
                        unit="%"
                      />
                      <Metric
                        label="LAST IMPACT"
                        value={training.last_impact?.toFixed(2) ?? "—"}
                        unit="m/s"
                      />
                    </div>
                  )}
                {training.steps_per_second != null && (
                  <div className="rs-note">
                    {training.workers ?? 1}{" "}
                    {(training.workers ?? 1) === 1
                      ? "simulation"
                      : "simulations"}{" "}
                    · {Math.round(training.steps_per_second).toLocaleString()}{" "}
                    steps/s{" "}
                    {running && training.steps_per_second > 0
                      ? " · ~" +
                        Math.ceil(
                          Math.max(0, training.total_steps - training.steps) /
                            training.steps_per_second /
                            60,
                        ) +
                        " min left"
                      : ""}
                  </div>
                )}
                {training.last_reason && (
                  <div className="rs-note">
                    Last attempt · {training.last_reason}
                  </div>
                )}
                {training.best_step != null && (
                  <div className="rs-note">
                    Best evaluation ·{" "}
                    {Math.round((training.best_rate ?? 0) * 3)}/3 courses at{" "}
                    {(
                      lifetime -
                      training.steps +
                      training.best_step
                    ).toLocaleString()}{" "}
                    steps
                  </div>
                )}
                {training.curriculum && (
                  <div className="rs-note">
                    Reward includes practice and full attempts. Compare full
                    success across stages.
                  </div>
                )}
                <Spark
                  values={training.history}
                  cem={training.algorithm === "cem"}
                />
                <div className="rs-note">
                  {training.algorithm === "cem"
                    ? "Each generation streams a full candidate attempt. Early lift and excessive approach speed are penalized; reward rises for ramp contact, completing the arc, recovering attitude and making a soft, forward-gliding touchdown."
                    : "Complete attempts play through the landing roll before the next replay starts. Training continues in the background. The graph includes previous sessions of the same lesson resumed from Latest."}
                </div>
                {watch && (
                  <div className="rs-note">
                    Live view samples the worker and can skip frames. Choose
                    complete attempts for smooth recordings.
                  </div>
                )}
                {training.error && (
                  <div className="rs-inline-error">{training.error}</div>
                )}
              </>
            )}
            {tab === "research" && (
              <>
                <div className="rs-eyebrow">SOURCE & UNCERTAINTY LEDGER</div>
                <h2>Evidence before fidelity.</h2>
                <p>
                  The October 15 reveal demonstrates the mechanism. It does not
                  expose enough engineering data for an exact digital twin.
                </p>
                <div className="rs-evidence">
                  <span className="confirmed">PUBLISHED BY TESLA</span>
                  <h3>Fan adhesion + cold gas</h3>
                  <p>
                    Tesla describes stationary inverted adhesion, active aero
                    and perimeter thrusters for the Rocket configuration.
                  </p>
                  <a
                    href="https://www.tesla.com/roadster"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Official vehicle page <ArrowUpRight size={13} />
                  </a>
                </div>
                <div className="rs-evidence">
                  <span className="confirmed">VISUAL REFERENCE</span>
                  <h3>The ramp sequence</h3>
                  <p>
                    Approach, inverted climb, release, airborne rotation and
                    touchdown. The white wedge body and copper glass follow
                    current official imagery.
                  </p>
                  <a
                    href="https://www.youtube.com/watch?v=7p5LxFdc-Qg"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Tesla · The Ramp <ArrowUpRight size={13} />
                  </a>
                </div>
                <div className="rs-evidence">
                  <span>ESTIMATED / UNCALIBRATED</span>
                  <h3>The numerical model</h3>
                  <p>
                    Mass, inertia, dimensions, nozzle layout, force curves, tire
                    coefficients and ramp size are hypotheses. The model uses an
                    abstract thruster force/torque allocator, not a verified
                    ten-nozzle map.
                  </p>
                </div>
                <div className="rs-evidence">
                  <span>MODEL LIMITS</span>
                  <p>
                    Rigid chassis, compliant contact patches, friction-circle
                    tires and constant regulated thrust until gas exhaustion. No
                    CFD, gas thermodynamics, tire deformation or flexible ramp.
                    Success here is not proof of real-car feasibility.
                  </p>
                </div>
                <a
                  className="rs-secondary"
                  href="/docs/roadster-research.md"
                  target="_blank"
                  rel="noreferrer"
                >
                  <BookOpen size={14} /> Full research & calibration notes
                </a>
              </>
            )}
          </div>
        </aside>
      </main>
      {error && (
        <div className="rs-error" role="alert">
          <AlertCircle size={16} />
          {error}
          <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}
      <footer className="rs-footer">
        <span>
          <Wind size={13} /> ONE PHYSICS ENGINE · REPLAY + LEARNING
        </span>
        <span>
          Research reconstruction <i /> Unaffiliated with Tesla / SpaceX
        </span>
        <span>
          READY FOR EXPERIMENTS <ArrowUpRight size={12} />
        </span>
      </footer>
    </div>
  );
}
