import type { Face } from './geometry';

/** Solved colours: white top, green front, purple right. */
export const COLORS: Readonly<Record<Face, string>> = {
  U: '#f5f5f2', // white
  D: '#ffd21f', // yellow
  F: '#11a94f', // green
  B: '#1557d6', // blue
  R: '#8b3ec2', // purple (the puzzle's sixth colour, sampled from photos)
  L: '#d0142c', // red
};
