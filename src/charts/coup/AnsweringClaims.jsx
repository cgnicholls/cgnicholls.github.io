import { Chart } from '../Chart.jsx';

const AnsweringClaims = () => (
  <Chart
    sources={{
      rows: [
        { hand: 'Duke + Captain', tax: 2, exch: 0, block: 85, honest: true, steal: 0 },
        { hand: 'Duke + Ambassador', tax: 7, exch: 0, block: 92, honest: true, steal: 0 },
        { hand: 'Two Dukes', tax: 84, exch: 0, block: 48, honest: false, steal: 0 },
        { hand: 'Duke + Contessa', tax: 1, exch: 0, block: 47, honest: false, steal: 1 },
        { hand: 'Duke + Assassin', tax: 6, exch: 0, block: 43, honest: false, steal: 1 },
        { hand: 'Assassin + Ambassador', tax: 75, exch: 1, block: 96, honest: true, steal: 0 },
        { hand: 'Ambassador + Contessa', tax: 25, exch: 1, block: 70, honest: true, steal: 0 },
        { hand: 'Captain + Ambassador', tax: 44, exch: 60, block: 98, honest: true, steal: 0 },
        { hand: 'Two Ambassadors', tax: 55, exch: 100, block: 99, honest: true, steal: 0 },
        { hand: 'Two Captains', tax: 0, exch: 65, block: 8, honest: true, steal: 92 },
        { hand: 'Captain + Contessa', tax: 0, exch: 1, block: 65, honest: true, steal: 2 },
        { hand: 'Assassin + Captain', tax: 37, exch: 0, block: 69, honest: true, steal: 3 },
        { hand: 'Two Contessas', tax: 0, exch: 3, block: 80, honest: false, steal: 2 },
        { hand: 'Assassin + Contessa', tax: 2, exch: 0, block: 50, honest: false, steal: 2 },
        { hand: 'Two Assassins', tax: 13, exch: 0, block: 18, honest: false, steal: 3 },
      ],
    }}
  >
    {({ rows, datum }) => {
      const cTax = 164,
        cExch = 253,
        cBlock = 342,
        cSteal = 431,
        k = 0.46,
        rh = 26,
        y0 = 136;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const foot = y0 + rows.length * rh;
      const cell = (r, v, x, y, blue, what) =>
        v > 0 ? (
          <g>
            <rect x={x} y={y + 5} width={v * k} height='15' fill={blue ? accent : muted} {...datum(r)}>
              <title>{`${r.hand}: ${what} ${v}% of the time`}</title>
            </rect>
            <text x={x + v * k + 4} y={y + 17} fontSize='12' fill={ink} {...datum(r)}>{`${v}%`}</text>
          </g>
        ) : null;
      return (
        <svg
          viewBox={`0 0 520 ${foot + 6}`}
          role='img'
          aria-label='Holding two of a card makes the bot doubt anyone else who claims it'
          fontSize='12.5'
        >
          <text x='20' y='26' fontSize='15' fontWeight='600' fill={ink}>
            Holding two of a card makes the bot
          </text>
          <text x='20' y='46' fontSize='15' fontWeight='600' fill={ink}>
            doubt anyone else who claims it
          </text>
          <rect x='20' y='61' width='20' height='9' fill={muted} />
          <text x='46' y='70' fontSize='12' fill={quiet}>
            challenge, or honest block
          </text>
          <rect x='214' y='61' width='20' height='9' fill={accent} />
          <text x='240' y='70' fontSize='12' fill={quiet}>
            bluffed block
          </text>
          <g>
            <text x='20' y='104' fontWeight='600' fill={ink}>
              Answer to an
            </text>
            <text x='20' y='121' fontWeight='600' fill={ink}>
              opening claim:
            </text>
            <text x={cTax} y='104' fontWeight='600' fill={ink}>
              Challenge
            </text>
            <text x={cTax} y='121' fontSize='12' fill={quiet}>
              a Tax
            </text>
            <text x={cExch} y='104' fontWeight='600' fill={ink}>
              Challenge
            </text>
            <text x={cExch} y='121' fontSize='12' fill={quiet}>
              an Exchange
            </text>
            <text x={cBlock} y='104' fontWeight='600' fill={ink}>
              Block
            </text>
            <text x={cBlock} y='121' fontSize='12' fill={quiet}>
              a Steal
            </text>
            <text x={cSteal} y='104' fontWeight='600' fill={ink}>
              Challenge
            </text>
            <text x={cSteal} y='121' fontSize='12' fill={quiet}>
              a Steal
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
                {cell(r, r.tax, cTax, y, false, 'challenges an opening Tax')}
                {cell(r, r.exch, cExch, y, false, 'challenges an opening Exchange')}
                {cell(
                  r,
                  r.block,
                  cBlock,
                  y,
                  !r.honest,
                  r.honest ? 'honestly blocks an opening Steal' : 'bluffs a block against an opening Steal',
                )}
                {cell(r, r.steal, cSteal, y, false, 'challenges an opening Steal')}
                <line x1='12' x2='510' y1={y + rh - 1} y2={y + rh - 1} stroke='var(--c-chart-grid)' />
              </g>
            );
          })}
        </svg>
      );
    }}
  </Chart>
);

export default AnsweringClaims;
