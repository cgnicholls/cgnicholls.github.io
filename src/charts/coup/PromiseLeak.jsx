import { Chart } from '../Chart.jsx';

const PromiseLeak = () => (
  <Chart
    sources={{
      rows: [
        { hand: 'Duke + Captain', promised: 53.25, best: 54.3 },
        { hand: 'Duke + Ambassador', promised: 54.49, best: 55.39 },
        { hand: 'Assassin + Captain', promised: 36.42, best: 37.26 },
        { hand: 'Assassin + Ambassador', promised: 37.36, best: 38.07 },
        { hand: 'Two Captains', promised: 41.33, best: 41.83 },
        { hand: 'Two Ambassadors', promised: 39.62, best: 39.93 },
        { hand: 'Ambassador + Contessa', promised: 38.16, best: 38.47 },
        { hand: 'Duke + Assassin', promised: 52.22, best: 52.44 },
        { hand: 'Captain + Contessa', promised: 40.5, best: 40.71 },
        { hand: 'Captain + Ambassador', promised: 40.81, best: 41.01 },
        { hand: 'Two Assassins', promised: 34.6, best: 34.69 },
        { hand: 'Two Dukes', promised: 65.73, best: 65.44 },
        { hand: 'Two Contessas', promised: 32.11, best: 31.71 },
        { hand: 'Assassin + Contessa', promised: 37.92, best: 37.26 },
        { hand: 'Duke + Contessa', promised: 56.86, best: 56.14 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const cName = 154,
        cProm = 188,
        zero = 344,
        k = 112,
        rh = 25,
        y0 = 122;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const foot = y0 + rows.length * rh;
      const gap = (r) => r.best - r.promised;
      const fmt = (v) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}`;
      return (
        <svg
          viewBox={`0 0 520 ${foot + 12}`}
          role='img'
          aria-label='Your best reply beats its promise by one point at most'
          fontSize='12.5'
        >
          <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
            Your best reply beats its promise by about one point at most
          </text>
          <rect x='20' y='43' width='20' height='9' fill={accent} />
          <text x='46' y='52' fontSize='12' fill={quiet}>
            more than promised: a small leak
          </text>
          <rect x='258' y='43' width='20' height='9' fill={muted} />
          <text x='284' y='52' fontSize='12' fill={quiet}>
            less than promised
          </text>
          <text x={cProm} y='92' textAnchor='middle' fontWeight='600' fill={ink}>
            Promised
          </text>
          <text x={zero} y='92' textAnchor='middle' fontWeight='600' fill={ink}>
            Best reply to the new plan
          </text>
          <text x={zero} y='108' textAnchor='middle' fontSize='12' fill={quiet}>
            compared with the promise, in points
          </text>
          <line x1={zero} x2={zero} y1={y0 - 4} y2={foot} stroke='var(--c-chart-axis)' />
          {rows.map((r, i) => {
            const y = y0 + i * rh,
              g = gap(r),
              w = Math.abs(g) * k;
            return (
              <g key={r.hand}>
                <text x={cName} y={y + 16} textAnchor='end' fill={ink} {...datum(r, 'hand')}>
                  {r.hand}
                </text>
                <text
                  x={cProm}
                  y={y + 16}
                  textAnchor='middle'
                  fill={quiet}
                  {...datum(r, 'promised')}
                >{`${r.promised.toFixed(1)}%`}</text>
                <rect
                  x={g < 0 ? zero - w : zero}
                  y={y + 4}
                  width={w}
                  height='15'
                  fill={g < 0 ? muted : accent}
                  {...datum(r, 'best')}
                >
                  <title>{`${r.hand}: promised ${r.promised.toFixed(1)}%, best reply ${r.best.toFixed(1)}%`}</title>
                </rect>
                <text
                  x={g < 0 ? zero - w - 5 : zero + w + 5}
                  y={y + 16}
                  textAnchor={g < 0 ? 'end' : 'start'}
                  fontSize='12'
                  fill={ink}
                  {...datum(r, 'best')}
                >
                  {fmt(g)}
                </text>
              </g>
            );
          })}
        </svg>
      );
    }}
  </Chart>
);

export default PromiseLeak;
