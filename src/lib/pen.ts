/** A loose pen circle, fitted to the box it goes round: an SVG path for a
 *  w × h viewBox. Its start overshoots its end a little, as a hand would. */
export const ring = (w: number, h: number): string =>
  `M${w * 0.5} ${h * 0.1} C${w * 0.86} ${h * 0.03} ${w * 0.99} ${h * 0.32} ${w * 0.97} ${h * 0.55} ` +
  `C${w * 0.93} ${h * 0.9} ${w * 0.4} ${h * 0.98} ${w * 0.12} ${h * 0.85} ` +
  `C${w * 0.02} ${h * 0.74} ${w * 0.03} ${h * 0.26} ${w * 0.3} ${h * 0.13} ` +
  `C${w * 0.45} ${h * 0.07} ${w * 0.6} ${h * 0.08} ${w * 0.68} ${h * 0.12}`;

/** Fit the circle round a word (the svg inside it, which the CSS sets 6px
 *  wider and 2px taller than the word on each side) to the word's size now. */
export const fitRing = (word: HTMLElement): void => {
  const svg = word.querySelector('svg');
  const path = svg?.querySelector('path');
  if (!svg || !path) return;
  const w = word.offsetWidth + 12;
  const h = word.offsetHeight + 4;
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  path.setAttribute('d', ring(w, h));
};
