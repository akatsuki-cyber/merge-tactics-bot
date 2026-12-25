import type { Transition } from "motion/react";

/**
 * Apple Fluid Interfaces spring presets (WWDC 2018 -> Motion API).
 * Default UI uses critically damped springs (bounce: 0) so motion is
 * interruptible, velocity-aware, and calm without distracting overshoot.
 * Reserve under-damped bounce (~0.2) strictly for momentum/gesture releases.
 */
export const SPRING_SNAPPY: Transition = {
  type: "spring",
  bounce: 0,
  duration: 0.28,
};

export const SPRING_FLUID: Transition = {
  type: "spring",
  bounce: 0,
  duration: 0.36,
};

export const SPRING_SHEET: Transition = {
  type: "spring",
  bounce: 0.08,
  duration: 0.38,
};

export const SPRING_MOMENTUM: Transition = {
  type: "spring",
  bounce: 0.2,
  duration: 0.4,
};

export const SPRING_PILL: Transition = {
  type: "spring",
  bounce: 0.06,
  duration: 0.32,
};

/**
 * Apple's exact exponential-decay momentum projection (Designing Fluid Interfaces).
 * Projects resting position from pointer release velocity (px/s).
 */
export function projectMomentum(velocityPxPerSec: number, decelerationRate = 0.994): number {
  return ((velocityPxPerSec / 1000) * decelerationRate) / (1 - decelerationRate);
}
