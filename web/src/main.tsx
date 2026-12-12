import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import RoadsterApp from "./App";
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RoadsterApp />
  </StrictMode>,
);
