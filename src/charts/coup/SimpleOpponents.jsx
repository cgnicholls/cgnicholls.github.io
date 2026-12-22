import { Chart } from '../Chart.jsx';

const SimpleOpponents = () => (
  <Chart
    sources={{
      rows: [
        { name: 'Always steals', how: 'claims the Captain every turn', wins: 82, honest: false },
        { name: 'Random', how: 'any legal move, blindly', wins: 82, honest: false },
        {
          name: 'Assassin rush',
          how: 'assassinates at 3 coins, always claims Contessa',
          wins: 82,
          honest: false,
        },
        { name: 'Compulsive liar', how: 'claims whatever helps most', wins: 81, honest: false },
        { name: 'Always claims Duke', how: 'Tax every turn until it can Coup', wins: 69, honest: false },
        {
          name: 'Card counter',
          how: 'bluffs 1 time in 3, challenges unlikely claims',
          wins: 67,
          honest: false,
        },
        { name: 'Honest', how: 'never bluffs, never challenges', wins: 67, honest: true },
        { name: 'Honest and suspicious', how: 'never bluffs, challenges everything', wins: 61, honest: true },
      ],
    }}
  >
    {({ rows, datum }) => {
      const left = 20,
        k = 4.4,
        rh = 48,
        y0 = 84;
      const ink = 'var(--c-text-primary)',
        quiet = 'var(--c-text-secondary)',
        accent = 'var(--c-chart-categorical-1)',
        muted = 'var(--c-chart-muted)';
      const foot = y0 + rows.length * rh;
      return (
        <svg
          viewBox={`0 0 520 ${foot + 4}`}
          role='img'
          aria-label='Reckless players lose the most, honest ones hold up best'
          fontSize='13'
        >
          <text x='20' y='28' fontSize='15' fontWeight='600' fill={ink}>
            Reckless players lose the most, honest ones hold up best
          </text>
          <text x='20' y='49' fontSize='12' fill={quiet}>
            How often our bot wins against each simple strategy.
          </text>
          <text x='20' y='65' fontSize='12' fill={quiet}>
            The dashed line marks an even match.
          </text>
          <g>
            {rows.map((r, i) => (
              <g key={r.name}>
                <text x={left} y={y0 + i * rh + 14} fontWeight='600' fill={ink} {...datum(r, 'name')}>
                  {r.name}
                </text>
                <text x={left + 160} y={y0 + i * rh + 14} fontSize='12' fill={quiet} {...datum(r, 'how')}>
                  {r.how}
                </text>
                <rect
                  x={left}
                  y={y0 + i * rh + 21}
                  width={r.wins * k}
                  height='16'
                  fill={r.honest ? accent : muted}
                  {...datum(r, 'wins')}
                >
                  <title>{`The bot wins ${r.wins}% of games against ${r.name}`}</title>
                </rect>
                <line
                  x1={left + 50 * k}
                  x2={left + 50 * k}
                  y1={y0 + i * rh + 18}
                  y2={y0 + i * rh + 40}
                  stroke='var(--c-text-primary)'
                  strokeDasharray='3 2'
                />
                <text
                  x={left + r.wins * k + 8}
                  y={y0 + i * rh + 34}
                  fontWeight='600'
                  fill={ink}
                  {...datum(r, 'wins')}
                >{`${r.wins}%`}</text>
              </g>
            ))}
          </g>
        </svg>
      );
    }}
  </Chart>
);

export default SimpleOpponents;
