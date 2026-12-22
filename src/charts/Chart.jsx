// Draws a chart from its data at build time. Readers get plain SVG, no JavaScript.
// `sources` holds the data; `datum` marks which value an element shows and is
// only needed by interactive viewers, so here it does nothing.
const datum = () => ({});

export const Chart = ({ sources, children }) => children({ ...sources, datum });
