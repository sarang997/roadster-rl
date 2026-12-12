import { Fragment, memo } from "react";
import type { RoadsterFrame, RoadsterTraining } from "./types";
import { gasFlow, jetLevels } from "./vapor";

export function Metric({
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
export function ActuatorDisplay({ frame }: { frame: RoadsterFrame }) {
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
export function CurriculumProgress({
  training,
}: {
  training: RoadsterTraining;
}) {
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
export const Spark = memo(function Spark({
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
