import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import RoadsterApp from "./RoadsterApp";
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RoadsterApp />
  </StrictMode>,
);
