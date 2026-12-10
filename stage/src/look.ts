import type { StageOptions } from "./gl/renderer";

/** The look of the film on the demo and the showcase: a frameless ASCII stage with staged figures. */
export const FILM_LOOK: StageOptions = {
  look: "ascii",
  bloom: 0.75,
  dotPx: 2,
  contrast: 1.3,
  brightness: 0.1,
  line: 0.28,
  color: 1,
  noise: 0,
  depth: 0.35,
  orbit: [0, 0],
  aperture: 3.5,
  veil: 0.1,
  diorama: 0.5,
  floating: 0.76,
  staging: 1,
  crisp: 0,
  vivid: 1,
  clean: 1,
};
