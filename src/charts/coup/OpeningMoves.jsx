import { Chart } from '../Chart.jsx';

const OpeningMoves = () => (
  <Chart
    sources={{
      rows: [
        {
          hand: 'Duke + Captain',
          tax: 99,
          exch: 0,
          steal: 1,
          taxTrue: true,
          exchTrue: false,
          stealTrue: true,
          first: 71.7,
          second: 65.2,
        },
        {
          hand: 'Duke + Ambassador',
          tax: 100,
          exch: 0,
          steal: 0,
          taxTrue: true,
          exchTrue: true,
          stealTrue: false,
          first: 70.5,
          second: 64.1,
        },
        {
          hand: 'Two Dukes',
          tax: 99,
          exch: 0,
          steal: 1,
          taxTrue: true,
          exchTrue: false,
          stealTrue: false,
          first: 62.8,
          second: 62.9,
        },
        {
          hand: 'Duke + Contessa',
          tax: 99,
          exch: 0,
          steal: 1,
          taxTrue: true,
          exchTrue: false,
          stealTrue: false,
          first: 61.5,
          second: 57.4,
        },
        {
          hand: 'Duke + Assassin',
          tax: 98,
          exch: 0,
          steal: 1,
          taxTrue: true,
          exchTrue: false,
          stealTrue: false,
          first: 54.5,
          second: 53.9,
        },
        {
          hand: 'Assassin + Ambassador',
          tax: 13,
          exch: 87,
          steal: 0,
          taxTrue: false,
          exchTrue: true,
          stealTrue: false,
          first: 49.2,
          second: 43.4,
        },
        {
          hand: 'Ambassador + Contessa',
          tax: 20,
          exch: 79,
          steal: 1,
          taxTrue: false,
          exchTrue: true,
          stealTrue: false,
          first: 49.1,
          second: 44.0,
        },
        {
          hand: 'Captain + Ambassador',
          tax: 2,
          exch: 96,
          steal: 2,
          taxTrue: false,
          exchTrue: true,
          stealTrue: true,
          first: 47.7,
          second: 45.2,
        },
        {
          hand: 'Two Ambassadors',
          tax: 82,
          exch: 14,
          steal: 4,
          taxTrue: false,
          exchTrue: true,
          stealTrue: false,
          first: 47.7,
          second: 49.1,
        },
        {
          hand: 'Two Captains',
          tax: 35,
          exch: 36,
          steal: 29,
          taxTrue: false,
          exchTrue: false,
          stealTrue: true,
          first: 42.2,
          second: 42.3,
        },
        {
          hand: 'Captain + Contessa',
          tax: 91,
          exch: 2,
          steal: 7,
          taxTrue: false,
          exchTrue: false,
          stealTrue: true,
          first: 41.8,
          second: 41.0,
        },
        {
          hand: 'Assassin + Captain',
          tax: 60,
          exch: 39,
          steal: 1,
          taxTrue: false,
          exchTrue: false,
          stealTrue: true,
          first: 40.9,
          second: 38.8,
        },
        {
          hand: 'Two Contessas',
          tax: 2,
          exch: 98,
          steal: 0,
          taxTrue: false,
          exchTrue: false,
          stealTrue: false,
          first: 39.3,
          second: 32.0,
        },
        {
          hand: 'Assassin + Contessa',
          tax: 41,
          exch: 59,
          steal: 1,
          taxTrue: false,
          exchTrue: false,
          stealTrue: false,
          first: 39.2,
          second: 36.4,
        },
        {
          hand: 'Two Assassins',
          tax: 8,
          exch: 92,
          steal: 0,
          taxTrue: false,
          exchTrue: false,
          stealTrue: false,
          first: 39.1,
          second: 34.2,
        },
      ],
    }}
  >
    {({ rows, datum }) => {
      const cTax = 164,
        cExch = 266,
        cSteal = 365,
        cFirst = 450,
        cSecond = 491,
        k = 0.62,
        rh = 26,
        y0 = 136;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const foot = y0 + rows.length * rh;
      const cell = (r, v, truth, x, y, what) =>
        v > 0 ? (
          <g>
            <rect x={x} y={y + 5} width={v * k} height='15' fill={truth ? muted : accent} {...datum(r)}>
              <title>{`${r.hand}: ${what} ${v}% of the time, ${truth ? 'an honest claim' : 'a bluff'}`}</title>
            </rect>
            <text x={x + v * k + 4} y={y + 17} fontSize='12' fill={ink} {...datum(r)}>{`${v}%`}</text>
          </g>
        ) : null;
      return (
        <svg
          viewBox={`0 0 520 ${foot + 6}`}
          role='img'
          aria-label='With a Duke it always takes Tax; without one it lies 6 times in 10'
          fontSize='12.5'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            With a Duke it always takes Tax;
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            without one it lies 6 times in 10
          </text>
          <rect x='20' y='61' width='20' height='9' fill={muted} />
          <text x='46' y='70' fontSize='12' fill={quiet}>
            honest claim
          </text>
          <rect x='140' y='61' width='20' height='9' fill={accent} />
          <text x='166' y='70' fontSize='12' fill={quiet}>
            bluff
          </text>
          <g>
            <text x='20' y='104' fontWeight='600' fill={ink}>
              First move:
            </text>
            <text x={cTax} y='104' fontWeight='600' fill={ink}>
              Tax
            </text>
            <text x={cTax} y='121' fontSize='12' fill={quiet}>
              as the Duke
            </text>
            <text x={cExch} y='104' fontWeight='600' fill={ink}>
              Exchange
            </text>
            <text x={cExch} y='121' fontSize='12' fill={quiet}>
              as Ambassador
            </text>
            <text x={cSteal} y='104' fontWeight='600' fill={ink}>
              Steal
            </text>
            <text x={cSteal} y='121' fontSize='12' fill={quiet}>
              as Captain
            </text>
            <text x={(cFirst + cSecond) / 2} y='104' textAnchor='middle' fontWeight='600' fill={ink}>
              Wins, going
            </text>
            <text x={cFirst} y='121' textAnchor='middle' fontSize='12' fill={quiet}>
              first
            </text>
            <text x={cSecond} y='121' textAnchor='middle' fontSize='12' fill={quiet}>
              second
            </text>
          </g>
          <line x1='12' x2='510' y1={y0 - 6} y2={y0 - 6} stroke='var(--c-chart-axis)' />
          {rows.map((r, i) => {
            const y = y0 + i * rh;
            return (
              <g key={r.hand}>
                <text x={cTax - 10} y={y + 17} textAnchor='end' fill={ink} {...datum(r, 'hand')}>
                  {r.hand}
                </text>
                {cell(r, r.tax, r.taxTrue, cTax, y, 'Tax')}
                {cell(r, r.exch, r.exchTrue, cExch, y, 'Exchange')}
                {cell(r, r.steal, r.stealTrue, cSteal, y, 'Steal')}
                <text
                  x={cFirst}
                  y={y + 17}
                  textAnchor='middle'
                  fill={ink}
                  {...datum(r, 'first')}
                >{`${Math.round(r.first)}%`}</text>
                <text
                  x={cSecond}
                  y={y + 17}
                  textAnchor='middle'
                  fill={quiet}
                  {...datum(r, 'second')}
                >{`${Math.round(r.second)}%`}</text>
                <line x1='12' x2='510' y1={y + rh - 1} y2={y + rh - 1} stroke='var(--c-chart-grid)' />
              </g>
            );
          })}
        </svg>
      );
    }}
  </Chart>
);

export default OpeningMoves;
